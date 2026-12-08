from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from llm_talk.config import SessionConfig
from llm_talk.events import (
    BaseEvent,
    SessionEndedEvent,
    SessionStartedEvent,
    TurnCompletedEvent,
    TurnRecord,
)


class TranscriptStore:
    """
    Persists every autonomous session to disk:
    - meta.json: session config, agents, status, timestamps, turn count
    - events.jsonl: append-only full event log (including exact wire messages)
    - transcript.md: clean readable Markdown with collapsible private thinking
    """

    def __init__(self, base_dir: str | Path, session_id: str, config: SessionConfig) -> None:
        self.base_dir = Path(base_dir)
        self.session_id = session_id
        self.config = config
        self.session_dir = self.base_dir / session_id
        self.session_dir.mkdir(parents=True, exist_ok=True)

        self.meta_path = self.session_dir / "meta.json"
        self.events_path = self.session_dir / "events.jsonl"
        self.markdown_path = self.session_dir / "transcript.md"

        self._meta: dict[str, Any] = {
            "session_id": session_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "ended_at": None,
            "status": "running",
            "end_reason": None,
            "starter_agent_id": None,
            "total_turns": 0,
            "config": config.model_dump(mode="json"),
        }
        self._write_meta()
        self._init_markdown()

    def _write_meta(self) -> None:
        self.meta_path.write_text(
            json.dumps(self._meta, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def _init_markdown(self) -> None:
        agents_str = " vs ".join(f"`{a.model}` ({a.name})" for a in self.config.agents)
        lang_labels = {
            "free": "Free (no language constraint)",
            "en": "English",
            "de": "Deutsch (German)",
        }
        awareness_labels = {
            "blind": "Blind (no peer disclosure)",
            "ai_peer": "Knows peer is another AI model",
            "named_peer": "Knows peer name & model",
        }
        seed_line = (
            f"- **Opening Seed (Turn 0 only):** {self.config.initial_seed.strip()}\n"
            if (self.config.initial_seed or "").strip()
            else "- **User Instructions:** None (zero-instruction mode)\n"
        )
        header = (
            f"# llmTalk Autonomous Session `{self.session_id}`\n\n"
            f"- **Started (UTC):** {self._meta['created_at']}\n"
            f"- **Agents:** {agents_str}\n"
            f"- **Output Language:** {lang_labels.get(self.config.output_language, self.config.output_language)}\n"
            f"- **Peer Awareness:** {awareness_labels.get(self.config.peer_awareness, self.config.peer_awareness)}\n"
            f"- **Kickoff Mode:** `{self.config.kickoff_mode}`\n"
            f"- **Agency Mode:** `{self.config.agency_mode}`\n"
            f"- **Internet Access:** {'Enabled (`web_search`, `fetch_webpage`)' if self.config.web_access else 'Disabled (offline)'}\n"
            f"- **Memory Mode:** `{self.config.memory_mode}`\n"
            f"{seed_line}\n"
            f"---\n\n"
        )
        self.markdown_path.write_text(header, encoding="utf-8")

    def record_event(self, event: BaseEvent) -> None:
        # Skip raw token deltas in JSONL to keep logs compact; full text is in TurnCompletedEvent
        if event.type in ("thinking_delta", "content_delta"):
            return

        with self.events_path.open("a", encoding="utf-8") as f:
            f.write(event.model_dump_json() + "\n")

        if isinstance(event, SessionStartedEvent):
            self._meta["starter_agent_id"] = event.starter_agent_id
            self._write_meta()

        elif isinstance(event, TurnCompletedEvent):
            self._meta["total_turns"] = event.turn.turn_index + 1
            self._write_meta()
            self._append_turn_markdown(event.turn)

        elif isinstance(event, SessionEndedEvent):
            self._meta["status"] = "stopped"
            self._meta["ended_at"] = event.timestamp
            self._meta["end_reason"] = event.reason
            self._meta["total_turns"] = event.total_turns
            self._write_meta()
            with self.markdown_path.open("a", encoding="utf-8") as f:
                f.write(f"\n---\n\n*Session ended: {event.reason} ({event.total_turns} turns)*\n")

    def _append_turn_markdown(self, turn: TurnRecord) -> None:
        lines: list[str] = [
            f"### Turn {turn.turn_index + 1} — {turn.agent_name} (`{turn.model}`)\n",
            f"*{turn.timestamp} · {turn.eval_tokens} tokens · {turn.tokens_per_sec:.1f} tok/s · load {turn.load_ms:.0f} ms*\n\n",
        ]

        if turn.thinking.strip():
            lines.append("<details>\n<summary>Private thinking (not shared with other agent)</summary>\n\n")
            lines.append(turn.thinking.strip() + "\n\n")
            lines.append("</details>\n\n")

        if turn.tool_actions:
            for action in turn.tool_actions:
                if action.tool_name == "web_search":
                    q = action.arguments.get("query", "")
                    lines.append(f"> **Web search:** `{q}`\n\n")
                    if action.result.strip():
                        lines.append("<details>\n<summary>Search results (visible only to calling agent)</summary>\n\n")
                        lines.append(action.result.strip() + "\n\n")
                        lines.append("</details>\n\n")
                elif action.tool_name == "fetch_webpage":
                    u = action.arguments.get("url", "")
                    lines.append(f"> **Fetched webpage:** `{u}`\n\n")
                    if action.result.strip():
                        lines.append("<details>\n<summary>Fetched page text (visible only to calling agent)</summary>\n\n")
                        lines.append(action.result.strip() + "\n\n")
                        lines.append("</details>\n\n")
                else:
                    tag = "Private agency action" if action.private else "Agency action"
                    args_str = json.dumps(action.arguments, ensure_ascii=False)
                    lines.append(f"> **{tag}:** `{action.tool_name}({args_str})`\n\n")

        if turn.stayed_silent and not turn.content.strip():
            lines.append("*[Agent chose to stay silent on this turn]*\n\n")
        elif turn.ended_conversation and not turn.content.strip():
            reason = f": {turn.end_reason}" if turn.end_reason else ""
            lines.append(f"*[Agent chose to end the conversation{reason}]*\n\n")
        elif turn.content.strip():
            lines.append(turn.content.strip() + "\n\n")
        else:
            lines.append("*[Empty spoken output]*\n\n")

        with self.markdown_path.open("a", encoding="utf-8") as f:
            f.write("".join(lines))


class SessionReader:
    """Reads persisted sessions from disk for replay and inspection in the Web UI."""

    def __init__(self, base_dir: str | Path) -> None:
        self.base_dir = Path(base_dir)

    def list_sessions(self) -> list[dict[str, Any]]:
        if not self.base_dir.exists():
            return []
        sessions: list[dict[str, Any]] = []
        for entry in sorted(self.base_dir.iterdir(), reverse=True):
            if not entry.is_dir():
                continue
            meta_file = entry / "meta.json"
            if not meta_file.exists():
                continue
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                sessions.append(meta)
            except Exception:
                continue
        return sessions

    def load_session(self, session_id: str) -> Optional[dict[str, Any]]:
        # Prevent path traversal
        safe_id = Path(session_id).name
        session_dir = self.base_dir / safe_id
        meta_file = session_dir / "meta.json"
        if not meta_file.exists():
            return None

        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        turns: list[dict[str, Any]] = []
        warnings: list[dict[str, Any]] = []

        events_file = session_dir / "events.jsonl"
        if events_file.exists():
            for line in events_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                if ev.get("type") == "turn_completed" and "turn" in ev:
                    turns.append(ev["turn"])
                elif ev.get("type") == "loop_warning":
                    warnings.append(ev)

        return {
            "meta": meta,
            "turns": turns,
            "warnings": warnings,
        }

    def get_markdown_path(self, session_id: str) -> Optional[Path]:
        safe_id = Path(session_id).name
        md_file = self.base_dir / safe_id / "transcript.md"
        return md_file if md_file.exists() else None
