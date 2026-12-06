from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Optional

import httpx


@dataclass
class StreamChunk:
    """Normalized chunk emitted from Ollama /api/chat or /api/generate streams."""

    thinking_delta: str = ""
    content_delta: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    done: bool = False
    done_reason: Optional[str] = None
    prompt_eval_count: int = 0
    eval_count: int = 0
    load_duration_ns: int = 0
    eval_duration_ns: int = 0
    total_duration_ns: int = 0


class OllamaClient:
    """Async streaming client for a local Ollama instance."""

    def __init__(self, base_url: str = "http://127.0.0.1:11434") -> None:
        self.base_url = base_url.rstrip("/")
        # Generous read timeout (10 minutes) for CPU/iGPU model loading & deep thinking
        self._timeout = httpx.Timeout(connect=10.0, read=600.0, write=30.0, pool=10.0)

    async def list_models(self) -> list[dict[str, Any]]:
        async with httpx.AsyncClient(base_url=self.base_url, timeout=15.0) as client:
            resp = await client.get("/api/tags")
            resp.raise_for_status()
            data = resp.json()
            return data.get("models", [])

    async def get_running_models(self) -> list[dict[str, Any]]:
        async with httpx.AsyncClient(base_url=self.base_url, timeout=10.0) as client:
            resp = await client.get("/api/ps")
            resp.raise_for_status()
            data = resp.json()
            return data.get("models", [])

    async def chat_stream(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        options: dict[str, Any] | None = None,
        think: Optional[bool] = None,
        tools: list[dict[str, Any]] | None = None,
        keep_alive: str | int = "15m",
    ) -> AsyncIterator[StreamChunk]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "keep_alive": keep_alive,
        }
        if options:
            payload["options"] = options
        if think is not None:
            payload["think"] = think
        if tools:
            payload["tools"] = tools

        async with httpx.AsyncClient(base_url=self.base_url, timeout=self._timeout) as client:
            async with client.stream("POST", "/api/chat", json=payload) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    if "error" in data:
                        raise RuntimeError(f"Ollama error ({model}): {data['error']}")

                    msg = data.get("message") or {}
                    yield StreamChunk(
                        thinking_delta=msg.get("thinking") or "",
                        content_delta=msg.get("content") or "",
                        tool_calls=msg.get("tool_calls") or [],
                        done=bool(data.get("done", False)),
                        done_reason=data.get("done_reason"),
                        prompt_eval_count=int(data.get("prompt_eval_count") or 0),
                        eval_count=int(data.get("eval_count") or 0),
                        load_duration_ns=int(data.get("load_duration") or 0),
                        eval_duration_ns=int(data.get("eval_duration") or 0),
                        total_duration_ns=int(data.get("total_duration") or 0),
                    )

    async def generate_raw_stream(
        self,
        *,
        model: str,
        prompt: str = "",
        options: dict[str, Any] | None = None,
        keep_alive: str | int = "15m",
    ) -> AsyncIterator[StreamChunk]:
        """Raw unconditioned token generation for optional Turn-0 kickoff."""
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "raw": True,
            "stream": True,
            "keep_alive": keep_alive,
        }
        if options:
            payload["options"] = options

        async with httpx.AsyncClient(base_url=self.base_url, timeout=self._timeout) as client:
            async with client.stream("POST", "/api/generate", json=payload) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    if "error" in data:
                        raise RuntimeError(f"Ollama error ({model}): {data['error']}")

                    yield StreamChunk(
                        thinking_delta=data.get("thinking") or "",
                        content_delta=data.get("response") or "",
                        done=bool(data.get("done", False)),
                        done_reason=data.get("done_reason"),
                        prompt_eval_count=int(data.get("prompt_eval_count") or 0),
                        eval_count=int(data.get("eval_count") or 0),
                        load_duration_ns=int(data.get("load_duration") or 0),
                        eval_duration_ns=int(data.get("eval_duration") or 0),
                        total_duration_ns=int(data.get("total_duration") or 0),
                    )
