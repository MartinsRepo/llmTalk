from __future__ import annotations

import json
from typing import Any

from llm_talk.config import (
    LANGUAGE_SYSTEM_DIRECTIVES,
    AgentConfig,
    OutputLanguage,
    PeerAwareness,
    build_peer_awareness_directive,
)


class AutonomousAgent:
    """
    Represents a single autonomous model with its own private perspective history.

    Guarantees:
    - Self utterances are stored as role="assistant".
    - Other agents' utterances are stored as role="user".
    - Private `thinking` traces from any agent are NEVER shared across agents.
    - When `override_system=True` (with `output_language="free"` and `peer_awareness="blind"`),
      sends an explicit empty system message ("") so baked-in Modelfile prompts (like
      ornith:9b's coding assistant prompt) are neutralized without injecting any user instructions.
    - When `output_language` is `"en"` or `"de"`, or `peer_awareness` is enabled, sends only
      minimal factual/language system notes without any topic, persona, or behavioral steering.
    """

    def __init__(
        self,
        config: AgentConfig,
        output_language: OutputLanguage = "free",
        peer_awareness: PeerAwareness = "blind",
        peers: list[AgentConfig] | None = None,
    ) -> None:
        self.config = config
        self.output_language: OutputLanguage = output_language
        self.peer_awareness: PeerAwareness = peer_awareness
        self.peers: list[AgentConfig] = list(peers or [])
        self._history: list[dict[str, Any]] = []
        self._private_notes: list[str] = []

    @property
    def id(self) -> str:
        return self.config.id

    @property
    def name(self) -> str:
        return self.config.name

    @property
    def model(self) -> str:
        return self.config.model

    @property
    def private_notes(self) -> list[str]:
        return list(self._private_notes)

    def reset(self) -> None:
        self._history.clear()
        self._private_notes.clear()

    def receive_utterance(self, content: str) -> None:
        """Record a public spoken message from another agent as a `user` turn."""
        if not content:
            return
        if self._history and self._history[-1].get("role") == "user":
            # Merge consecutive user turns cleanly (e.g. if self stayed silent earlier)
            prev = self._history[-1]["content"]
            self._history[-1]["content"] = f"{prev}\n\n{content}" if prev else content
        else:
            self._history.append({"role": "user", "content": content})

    def record_self_turn(
        self,
        content: str,
        tool_calls: list[dict[str, Any]] | None = None,
        tool_results: list[tuple[str, str]] | None = None,
    ) -> None:
        """Record this agent's own turn (and any private tool executions)."""
        msg: dict[str, Any] = {"role": "assistant", "content": content}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        self._history.append(msg)

        if tool_results:
            for tool_name, result_text in tool_results:
                self._history.append(
                    {
                        "role": "tool",
                        "name": tool_name,
                        "content": result_text,
                    }
                )

    def add_private_note(self, note: str) -> None:
        if note:
            self._private_notes.append(note)

    def build_options(self) -> dict[str, Any]:
        """Build Ollama `options` preserving each model's native sampling defaults."""
        opts: dict[str, Any] = {
            "num_ctx": self.config.num_ctx,
            "num_predict": self.config.num_predict,
        }
        if self.config.temperature is not None:
            opts["temperature"] = self.config.temperature
        if self.config.top_p is not None:
            opts["top_p"] = self.config.top_p
        if self.config.top_k is not None:
            opts["top_k"] = self.config.top_k
        return opts

    def _estimate_tokens(self, messages: list[dict[str, Any]]) -> int:
        # Conservative ~3 chars/token estimate to stay safely inside num_ctx
        return sum(max(4, len(json.dumps(m, ensure_ascii=False)) // 3) for m in messages)

    def _trim_history(self) -> list[dict[str, Any]]:
        """FIFO sliding window trim — never uses an LLM summarizer to avoid bias."""
        budget = int(self.config.num_ctx * 0.78)
        trimmed = list(self._history)

        while len(trimmed) > 2 and self._estimate_tokens(trimmed) > budget:
            trimmed.pop(0)
            # Avoid stranding an orphan tool message at index 0
            while len(trimmed) > 1 and trimmed[0].get("role") == "tool":
                trimmed.pop(0)

        return trimmed

    def build_wire_messages(
        self,
        *,
        kickoff_trigger: str | None = None,
        allow_tool_continuation: bool = False,
    ) -> list[dict[str, Any]]:
        """
        Construct the exact `messages` list sent to Ollama `/api/chat`.
        Contains zero hidden instructions or personas.
        """
        messages: list[dict[str, Any]] = []
        system_parts: list[str] = []
        awareness_note = build_peer_awareness_directive(
            self.peer_awareness,
            self.config,
            self.peers,
            output_language=self.output_language,
        )
        if awareness_note:
            system_parts.append(awareness_note)
        if self.output_language in LANGUAGE_SYSTEM_DIRECTIVES:
            system_parts.append(LANGUAGE_SYSTEM_DIRECTIVES[self.output_language])

        if system_parts:
            messages.append(
                {
                    "role": "system",
                    "content": " ".join(system_parts),
                }
            )
        elif self.config.override_system:
            messages.append({"role": "system", "content": ""})

        history = self._trim_history()
        messages.extend(history)

        if not history:
            # Turn-0 pure unseeded kickoff: empty string (or minimal fallback)
            messages.append(
                {
                    "role": "user",
                    "content": kickoff_trigger if kickoff_trigger is not None else "",
                }
            )
        else:
            last_role = messages[-1].get("role")
            if last_role == "assistant":
                # E.g., the other agent stayed silent; trigger next turn with empty user message
                messages.append({"role": "user", "content": ""})
            elif last_role == "tool" and not allow_tool_continuation:
                messages.append({"role": "user", "content": ""})

        return messages
