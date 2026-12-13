"""
Embedding wrapper of the CORE runner.

By default this uses a local SentenceTransformers model. For users who do not
want local embedding inference, pass an OpenAI embedding model with either:
  --embedding-provider openai --embedding-model text-embedding-3-large
or:
  --embedding-model openai:text-embedding-3-large
"""

from __future__ import annotations

import os
from typing import Iterable, Literal, Optional


Provider = Literal["auto", "sentence-transformers", "openai"]
OPENAI_MODEL_PREFIXES = ("text-embedding-",)


def _install_text_only_torchcodec_stub() -> None:
    """Install a stub torchcodec module when importing the real one raises RuntimeError; text
    embeddings do not use it."""
    import importlib.machinery
    import sys
    import types

    try:
        import torchcodec.decoders  # noqa: F401

        return
    except (ImportError, OSError):
        return
    except RuntimeError:
        pass

    torchcodec_module = types.ModuleType("torchcodec")
    torchcodec_module.__spec__ = importlib.machinery.ModuleSpec("torchcodec", loader=None)
    decoders_module = types.ModuleType("torchcodec.decoders")
    decoders_module.__spec__ = importlib.machinery.ModuleSpec("torchcodec.decoders", loader=None)

    class _UnavailableDecoder:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("TorchCodec is unavailable in this text-only CORE environment")

    decoders_module.AudioDecoder = _UnavailableDecoder
    decoders_module.VideoDecoder = _UnavailableDecoder
    torchcodec_module.decoders = decoders_module
    sys.modules["torchcodec"] = torchcodec_module
    sys.modules["torchcodec.decoders"] = decoders_module


_POOL_ENCODE_MODEL = None


def _pool_encode_batch(name: str, prefixed_texts: list) -> list:
    """Worker-process encode kernel for the embed process
    pool. Lazily loads one CPU SentenceTransformer per worker; encode args
    mirror Embedder._encode_uncached_batch exactly (normalize_embeddings=True)
    so vectors are byte-identical to the in-process path."""
    global _POOL_ENCODE_MODEL
    if _POOL_ENCODE_MODEL is None:
        # CPU only: GPUs are hidden before torch initializes and the device is passed explicitly.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ.setdefault("OMP_NUM_THREADS", "4")
        os.environ.setdefault("MKL_NUM_THREADS", "4")
        _install_text_only_torchcodec_stub()
        from sentence_transformers import SentenceTransformer

        _POOL_ENCODE_MODEL = SentenceTransformer(name, trust_remote_code=True, device="cpu")
    vecs = _POOL_ENCODE_MODEL.encode(prefixed_texts, normalize_embeddings=True)
    return [vec.tolist() for vec in vecs]


class Embedder:
    def __init__(
        self,
        name: str = "jinaai/jina-embeddings-v2-base-en",
        *,
        provider: Provider = "auto",
        openai_api_key: Optional[str] = None,
        openai_base_url: Optional[str] = None,
        device: Optional[str] = None,
    ):
        self.provider, self.name = self._resolve_provider_and_name(provider, name)
        self.device = device or os.getenv("CORE_EMBEDDING_DEVICE") or None
        try:
            self.embed_process_pool = int(os.getenv("CORE_EMBED_PROCESS_POOL", "0") or 0)
        except ValueError:
            self.embed_process_pool = 0
        self._cache: dict[str, list[float]] = {}
        self._openai_client = None
        self._sentence_transformer = None

        if self.provider == "openai":
            from openai import OpenAI

            api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY is required when using OpenAI embeddings")
            base_url = (
                openai_base_url or os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE")
            )
            kwargs = {"api_key": api_key}
            if base_url:
                kwargs["base_url"] = base_url
            self._openai_client = OpenAI(**kwargs)
        elif self.provider == "sentence-transformers":
            _install_text_only_torchcodec_stub()
            from sentence_transformers import SentenceTransformer

            kwargs = {"trust_remote_code": True}
            if self.device:
                kwargs["device"] = self.device
                # On a GPU, cap this process's CUDA memory at CORE_EMBEDDING_MEM_FRACTION
                # (default 0.08). The embedder raises when the cap is exceeded.
                if str(self.device).startswith("cuda"):
                    import torch

                    frac = float(os.getenv("CORE_EMBEDDING_MEM_FRACTION", "0.08"))
                    torch.cuda.set_per_process_memory_fraction(
                        frac, device=torch.device(self.device)
                    )
            self._sentence_transformer = SentenceTransformer(
                self.name,
                **kwargs,
            )
        else:
            raise ValueError(f"Unsupported embedding provider: {self.provider}")

    @staticmethod
    def _resolve_provider_and_name(provider: Provider, name: str) -> tuple[str, str]:
        normalized_provider = (provider or "auto").strip().lower()
        normalized_name = (name or "").strip()
        if not normalized_name:
            raise ValueError("--embedding-model must be non-empty")

        if normalized_name.startswith("openai:"):
            return "openai", normalized_name.split(":", 1)[1]
        if normalized_name.startswith("openai/"):
            return "openai", normalized_name.split("/", 1)[1]

        if normalized_provider == "auto":
            if normalized_name.startswith(OPENAI_MODEL_PREFIXES):
                return "openai", normalized_name
            return "sentence-transformers", normalized_name

        if normalized_provider in {"sentence-transformers", "openai"}:
            return normalized_provider, normalized_name
        raise ValueError("--embedding-provider must be one of: auto, sentence-transformers, openai")

    @staticmethod
    def _prefix_problem(text: str) -> str:
        return "query: " + text

    @staticmethod
    def _prefix_lesson(text: str) -> str:
        return "passage: " + text

    def _get_encode_pool(self):
        # CORE_EMBED_PROCESS_POOL=N: encode in N worker PROCESSES (spawn) instead of
        # in-process, which avoids the GIL and torch thread-pool serialization of encode
        # threads. Each worker lazily loads its own CPU copy of the model on first use.
        if getattr(self, "_encode_pool", None) is None:
            import atexit
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor

            self._encode_pool = ProcessPoolExecutor(
                max_workers=self.embed_process_pool,
                mp_context=multiprocessing.get_context("spawn"),
            )
            atexit.register(self._encode_pool.shutdown, wait=False)
        return self._encode_pool

    def _encode_uncached_batch(self, prefixed_texts: list[str]) -> list[list[float]]:
        if not prefixed_texts:
            return []
        if self.provider == "openai":
            assert self._openai_client is not None
            response = self._openai_client.embeddings.create(
                model=self.name,
                input=prefixed_texts,
            )
            ordered = sorted(response.data, key=lambda item: item.index)
            return [list(item.embedding) for item in ordered]

        if self.embed_process_pool > 0 and not str(self.device or "").startswith("cuda"):
            pool = self._get_encode_pool()
            # Fan multi-text batches across the workers instead of handing the whole batch to one
            # worker. Order is preserved by sub-batch concatenation; values identical.
            if len(prefixed_texts) == 1:
                return pool.submit(_pool_encode_batch, self.name, prefixed_texts).result()
            workers = max(1, self.embed_process_pool)
            sub = max(1, -(-len(prefixed_texts) // workers))
            futures = [
                pool.submit(_pool_encode_batch, self.name, prefixed_texts[i : i + sub])
                for i in range(0, len(prefixed_texts), sub)
            ]
            out: list[list[float]] = []
            for fut in futures:
                out.extend(fut.result())
            return out

        assert self._sentence_transformer is not None
        # CORE_EMBED_ENCODE_BATCH=N: GPU encodes run in chunks of N texts. Unset/0 = one encode
        # call.
        chunk = int(os.environ.get("CORE_EMBED_ENCODE_BATCH", "0") or 0)
        if chunk > 0 and str(self.device or "").startswith("cuda") and len(prefixed_texts) > chunk:
            out: list[list[float]] = []
            for i in range(0, len(prefixed_texts), chunk):
                vecs = self._sentence_transformer.encode(
                    prefixed_texts[i : i + chunk], normalize_embeddings=True
                )
                out.extend(vec.tolist() for vec in vecs)
            return out
        vecs = self._sentence_transformer.encode(
            prefixed_texts,
            normalize_embeddings=True,
        )
        return [vec.tolist() for vec in vecs]

    def _encode_cached(self, prefixed_text: str) -> list[float]:
        cached = self._cache.get(prefixed_text)
        if cached is not None:
            return list(cached)
        vec = self._encode_uncached_batch([prefixed_text])[0]
        self._cache[prefixed_text] = list(vec)
        return list(vec)

    def _encode_cached_batch(self, prefixed_texts: Iterable[str]) -> list[list[float]]:
        prefixed = list(prefixed_texts)
        missing = [text for text in prefixed if text not in self._cache]
        if missing:
            encoded = self._encode_uncached_batch(missing)
            for text, vec in zip(missing, encoded):
                self._cache[text] = list(vec)
        return [list(self._cache[text]) for text in prefixed]

    def encode_problem(self, text: str) -> list[float]:
        return self._encode_cached(self._prefix_problem(text))

    def encode_lesson(self, text: str) -> list[float]:
        return self._encode_cached(self._prefix_lesson(text))

    def encode_batch_lessons(self, texts: Iterable[str]) -> list[list[float]]:
        return self._encode_cached_batch(self._prefix_lesson(text) for text in texts)
