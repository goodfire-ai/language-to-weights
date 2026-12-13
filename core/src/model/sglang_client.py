from __future__ import annotations

import os
from typing import Any, Callable, Optional

from .openai_compatible_client import (
    _DEFAULT_REASONING_EFFORT,
    OpenAICompatibleClient,
    OpenAICompatibleGeneration,
)


DEFAULT_SGLANG_MODEL = "openai/gpt-oss-120b"
DEFAULT_SGLANG_BASE_URL = "http://127.0.0.1:30000/v1"
DEFAULT_SGLANG_API_KEY = "EMPTY"


class SGLangClient(OpenAICompatibleClient):
    def __init__(
        self,
        *,
        model: str = DEFAULT_SGLANG_MODEL,
        base_url: str = DEFAULT_SGLANG_BASE_URL,
        api_key: Optional[str] = None,
        api_key_env: str = "SGLANG_API_KEY",
        client_factory: Optional[Callable[[], Any]] = None,
    ):
        resolved_api_key = api_key or os.getenv(api_key_env) or DEFAULT_SGLANG_API_KEY
        default_extra_body = {"separate_reasoning": True}
        # The OpenAI API has no top_k field and run_core only sets top_p, so a default top_k
        # for every request is read from SGLANG_DEFAULT_TOP_K.
        top_k_env = os.getenv("SGLANG_DEFAULT_TOP_K")
        if top_k_env:
            try:
                default_extra_body["top_k"] = int(top_k_env)
            except ValueError:
                raise ValueError(f"SGLANG_DEFAULT_TOP_K={top_k_env!r} is not an integer") from None
        # Qwen3.8's reasoning effort (xhigh default / medium / low) rides the CHAT
        # TEMPLATE, not the OpenAI reasoning_effort field (that path is the gpt-oss one). The
        # template injects an effort system line (medium injects nothing but still differs
        # from the xhigh default). Read from SGLANG_CHAT_TEMPLATE_REASONING_EFFORT.
        ct_eff_env = os.getenv("SGLANG_CHAT_TEMPLATE_REASONING_EFFORT")
        if ct_eff_env:
            default_extra_body.setdefault("chat_template_kwargs", {})["reasoning_effort"] = (
                ct_eff_env
            )
        # Route every request through a named LoRA adapter on a server started with LoRA enabled.
        # Read from SGLANG_LORA_PATH; unset = no adapter.
        lora_env = os.getenv("SGLANG_LORA_PATH")
        if lora_env:
            default_extra_body["lora_path"] = lora_env
        super().__init__(
            model=model,
            base_url=base_url,
            api_key=resolved_api_key,
            default_extra_body=default_extra_body,
            client_factory=client_factory,
        )
        # A reasoning effort must be set by one of the two variables.
        if not ct_eff_env and not self._request_effort():
            raise RuntimeError(
                f"no reasoning effort would be sent to {model!r}: set "
                "SGLANG_CHAT_TEMPLATE_REASONING_EFFORT (Qwen3.8-27B, a chat-template argument) or "
                "SGLANG_REASONING_EFFORT (gpt-oss-120b, a request field)"
            )

    def _request_effort(self) -> Optional[str]:
        """Reasoning effort sent in the request's `reasoning_effort` field (the gpt-oss path):
        SGLANG_REASONING_EFFORT if set, otherwise "high" when the served model name contains
        gpt-oss-120b, otherwise none."""
        return os.environ.get("SGLANG_REASONING_EFFORT") or (
            "high" if "gpt-oss-120b" in self.model else None
        )

    def request_settings(self) -> dict[str, Any]:
        """What this client adds to every request; written to the run's records."""
        return {
            "top_k": self.default_extra_body.get("top_k"),
            "chat_template_reasoning_effort": (
                self.default_extra_body.get("chat_template_kwargs") or {}
            ).get("reasoning_effort"),
            "reasoning_effort": self._request_effort(),
        }

    def generate_structured(
        self,
        prompt: Optional[str] = None,
        max_new_tokens: int = 1024,
        temperature: float = 0.6,
        stream: bool = True,
        seed: Optional[int] = None,
        top_p: Optional[float] = None,
        system_prompt: Optional[str] = None,
        reasoning_effort=_DEFAULT_REASONING_EFFORT,
        messages: Optional[list[dict[str, Any]]] = None,
        extra_body: Optional[dict[str, Any]] = None,
    ) -> OpenAICompatibleGeneration:
        # SGLang defaults gpt-oss to "medium" reasoning effort; the paper's runs use "high".
        # SGLANG_REASONING_EFFORT, when set, is sent with every request; otherwise "high" is
        # sent for gpt-oss-120b unless the caller asks for something else.
        request_reasoning_effort = reasoning_effort
        effort = self._request_effort()
        if effort and (
            os.environ.get("SGLANG_REASONING_EFFORT")
            or reasoning_effort is _DEFAULT_REASONING_EFFORT
        ):
            request_reasoning_effort = effort

        return super().generate_structured(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            stream=stream,
            seed=seed,
            top_p=top_p,
            system_prompt=system_prompt,
            reasoning_effort=request_reasoning_effort,
            messages=messages,
            extra_body=extra_body,
        )
