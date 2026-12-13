from __future__ import annotations

import os

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional


_DEFAULT_REASONING_EFFORT = object()


@dataclass
class OpenAICompatibleGeneration:
    raw_text: str
    reasoning_text: str
    final_text: str
    finish_reason: Optional[str]
    usage: Optional[Dict[str, Any]]


class OpenAICompatibleClient:
    """Minimal OpenAI-compatible chat client for CORE generation calls."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str,
        default_extra_body: Optional[dict[str, Any]] = None,
        client_factory: Optional[Callable[[], Any]] = None,
    ):
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.default_extra_body = dict(default_extra_body or {})
        self._client_factory = client_factory
        # SGLANG_STREAM_INCLUDE_USAGE=1 requests per-call token usage on streamed
        # responses (OpenAI stream_options); without it streamed calls report
        # usage=None.
        self.stream_include_usage = os.getenv("SGLANG_STREAM_INCLUDE_USAGE") == "1"
        # CORE_DISABLE_STREAMING=1: stream=False on every request. The read timeout of such
        # requests is CORE_NONSTREAM_TIMEOUT_S (default 1800 s).
        self.disable_streaming = os.getenv("CORE_DISABLE_STREAMING") == "1"
        try:
            self.nonstream_timeout_s = float(os.getenv("CORE_NONSTREAM_TIMEOUT_S", "1800"))
        except ValueError:
            self.nonstream_timeout_s = 1800.0

    def _make_client(self) -> Any:
        # One SDK client per request: concurrent requests share no connection state.
        if self._client_factory is not None:
            return self._client_factory()
        from openai import OpenAI

        return OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
        )

    @staticmethod
    def _safe_text(value: Any) -> str:
        return "" if value is None else str(value)

    @staticmethod
    def _serialize_usage(usage: Any) -> Optional[Dict[str, Any]]:
        if usage is None:
            return None
        if hasattr(usage, "model_dump"):
            return usage.model_dump()
        if isinstance(usage, dict):
            return usage
        if hasattr(usage, "__dict__"):
            return dict(usage.__dict__)
        return {"value": str(usage)}

    @staticmethod
    def _merge_extra_body(
        default_extra_body: dict[str, Any],
        extra_body: Optional[dict[str, Any]],
    ) -> dict[str, Any]:
        merged = dict(default_extra_body)
        if not extra_body:
            return merged
        for key, value in extra_body.items():
            if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
                nested = dict(merged[key])
                nested.update(value)
                merged[key] = nested
            else:
                merged[key] = value
        return merged

    def _build_messages(
        self,
        *,
        prompt: Optional[str],
        system_prompt: Optional[str],
        messages: Optional[list[dict[str, Any]]],
    ) -> list[dict[str, Any]]:
        if messages is not None:
            return list(messages)
        if prompt is None:
            raise ValueError("Either prompt or messages must be provided")
        built_messages: list[dict[str, Any]] = []
        if system_prompt is not None:
            built_messages.append({"role": "system", "content": system_prompt})
        built_messages.append({"role": "user", "content": prompt})
        return built_messages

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
        if self.disable_streaming:
            stream = False
        params: dict[str, Any] = {
            "model": self.model,
            "messages": self._build_messages(
                prompt=prompt,
                system_prompt=system_prompt,
                messages=messages,
            ),
            "temperature": temperature,
            "max_tokens": max_new_tokens,
            "stream": stream,
        }
        request_extra_body = self._merge_extra_body(self.default_extra_body, extra_body)

        if top_p is not None:
            params["top_p"] = top_p
        if seed is not None:
            params["seed"] = seed
        if reasoning_effort is not _DEFAULT_REASONING_EFFORT and reasoning_effort is not None:
            params["reasoning_effort"] = reasoning_effort
        if request_extra_body:
            params["extra_body"] = request_extra_body
        if stream and self.stream_include_usage:
            params["stream_options"] = {"include_usage": True}

        client = self._make_client()
        if not stream:
            # Non-streaming requests use the CORE_NONSTREAM_TIMEOUT_S read timeout.
            client = client.with_options(timeout=self.nonstream_timeout_s)

        response = client.chat.completions.create(**params)

        if stream:
            reasoning_parts = []
            final_parts = []
            finish_reason = None
            usage_payload = None
            for chunk in response:
                chunk_usage = getattr(chunk, "usage", None)
                if chunk_usage is not None:
                    usage_payload = chunk_usage
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                chunk_finish_reason = getattr(choice, "finish_reason", None)
                if chunk_finish_reason is not None:
                    finish_reason = str(chunk_finish_reason)
                delta = getattr(choice, "delta", None)
                if delta is None:
                    continue
                reasoning = getattr(delta, "reasoning_content", None)
                if reasoning:
                    reasoning_parts.append(self._safe_text(reasoning))
                content = getattr(delta, "content", None)
                if content:
                    final_parts.append(self._safe_text(content))
            reasoning_text = "".join(reasoning_parts)
            final_text = "".join(final_parts)
        else:
            choice = response.choices[0]
            message = choice.message
            reasoning_text = self._safe_text(getattr(message, "reasoning_content", None))
            final_text = self._safe_text(getattr(message, "content", None))
            finish_reason = getattr(choice, "finish_reason", None)
            if finish_reason is not None:
                finish_reason = str(finish_reason)
            usage_payload = getattr(response, "usage", None)

        parts = [part for part in (reasoning_text, final_text) if part]
        raw_text = "".join(parts)
        return OpenAICompatibleGeneration(
            raw_text=raw_text,
            reasoning_text=reasoning_text,
            final_text=final_text,
            finish_reason=finish_reason,
            usage=self._serialize_usage(usage_payload),
        )

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 1024,
        temperature: float = 0.6,
        stream: bool = True,
        seed: Optional[int] = None,
        top_p: Optional[float] = None,
        system_prompt: Optional[str] = None,
        reasoning_effort=_DEFAULT_REASONING_EFFORT,
        # pass-through to generate_structured; None (default) = the client's default extra body.
        extra_body: Optional[dict[str, Any]] = None,
    ) -> str:
        return self.generate_structured(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            stream=stream,
            seed=seed,
            top_p=top_p,
            system_prompt=system_prompt,
            reasoning_effort=reasoning_effort,
            extra_body=extra_body,
        ).raw_text
