from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


SessionStatus = Literal["idle", "running", "paused", "stopped"]
AgentPhase = Literal["idle", "loading", "thinking", "searching", "speaking"]


class ToolAction(BaseModel):
    """A voluntary agency tool invocation performed by an agent."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: str = ""
    private: bool = False


class TurnRecord(BaseModel):
    """Complete record of one autonomous turn."""

    turn_index: int
    agent_id: str
    agent_name: str
    model: str
    color: str
    content: str
    thinking: str = ""
    tool_actions: list[ToolAction] = Field(default_factory=list)
    stayed_silent: bool = False
    ended_conversation: bool = False
    end_reason: Optional[str] = None
    kickoff_fallback_used: bool = False
    done_reason: Optional[str] = None
    prompt_tokens: int = 0
    eval_tokens: int = 0
    load_ms: float = 0.0
    eval_ms: float = 0.0
    total_ms: float = 0.0
    tokens_per_sec: float = 0.0
    # Exact outbound messages sent to Ollama (for 100% wire transparency)
    wire_messages: list[dict[str, Any]] = Field(default_factory=list)
    timestamp: str = Field(default_factory=utc_now_iso)


class BaseEvent(BaseModel):
    type: str
    session_id: str
    timestamp: str = Field(default_factory=utc_now_iso)


class SessionStartedEvent(BaseEvent):
    type: Literal["session_started"] = "session_started"
    config: dict[str, Any]
    starter_agent_id: str


class SessionStateChangedEvent(BaseEvent):
    type: Literal["session_state_changed"] = "session_state_changed"
    status: SessionStatus
    detail: Optional[str] = None


class TurnStartedEvent(BaseEvent):
    type: Literal["turn_started"] = "turn_started"
    turn_index: int
    agent_id: str
    agent_name: str
    model: str
    color: str


class PhaseChangedEvent(BaseEvent):
    type: Literal["phase_changed"] = "phase_changed"
    turn_index: int
    agent_id: str
    agent_name: str
    phase: AgentPhase


class ThinkingDeltaEvent(BaseEvent):
    type: Literal["thinking_delta"] = "thinking_delta"
    turn_index: int
    agent_id: str
    delta: str


class ContentDeltaEvent(BaseEvent):
    type: Literal["content_delta"] = "content_delta"
    turn_index: int
    agent_id: str
    delta: str


class ToolActionEvent(BaseEvent):
    type: Literal["tool_action"] = "tool_action"
    turn_index: int
    agent_id: str
    action: ToolAction


class TurnCompletedEvent(BaseEvent):
    type: Literal["turn_completed"] = "turn_completed"
    turn: TurnRecord


class LoopWarningEvent(BaseEvent):
    type: Literal["loop_warning"] = "loop_warning"
    turn_index: int
    similarity: float
    paused: bool
    message: str


class ErrorEvent(BaseEvent):
    type: Literal["error"] = "error"
    turn_index: Optional[int] = None
    agent_id: Optional[str] = None
    message: str


class SessionEndedEvent(BaseEvent):
    type: Literal["session_ended"] = "session_ended"
    reason: str
    total_turns: int
