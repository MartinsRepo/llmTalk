from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field, field_validator


KickoffMode = Literal["pure_unseeded", "raw_continuation"]
AgencyMode = Literal["pure", "voluntary"]
MemoryMode = Literal["warm", "swap"]
OutputLanguage = Literal["free", "en", "de"]
PeerAwareness = Literal["blind", "ai_peer", "named_peer"]

LANGUAGE_SYSTEM_DIRECTIVES: dict[str, str] = {
    "en": "Respond only in English.",
    "de": "Antworte ausschließlich auf Deutsch.",
}


def build_peer_awareness_directive(
    mode: PeerAwareness,
    self_agent: "AgentConfig",
    peers: list["AgentConfig"] | None = None,
    *,
    output_language: OutputLanguage = "free",
) -> Optional[str]:
    """Return a minimal, non-directive factual note about peer identity, or None if blind."""
    if mode == "blind":
        return None

    is_de = output_language == "de"
    peer_list = list(peers or [])

    if mode == "named_peer" and peer_list:
        if len(peer_list) == 1:
            peer = peer_list[0]
            if is_de:
                return (
                    f"Du bist {self_agent.name} ({self_agent.model}) und unterhältst dich mit "
                    f"einem anderen KI-Sprachmodell: {peer.name} ({peer.model}), nicht mit einem Menschen."
                )
            return (
                f"You are {self_agent.name} ({self_agent.model}), conversing with another "
                f"AI language model: {peer.name} ({peer.model}), not a human."
            )
        formatted_peers = ", ".join(f"{p.name} ({p.model})" for p in peer_list)
        if is_de:
            return (
                f"Du bist {self_agent.name} ({self_agent.model}) und unterhältst dich mit "
                f"anderen KI-Sprachmodellen ({formatted_peers}), nicht mit Menschen."
            )
        return (
            f"You are {self_agent.name} ({self_agent.model}), conversing with other "
            f"AI language models ({formatted_peers}), not humans."
        )

    if is_de:
        return "Du unterhältst dich mit einem anderen KI-Sprachmodell, nicht mit einem Menschen."
    return "You are conversing with another AI language model, not a human."


class AgentConfig(BaseModel):
    """Configuration for a single autonomous agent backed by an Ollama model."""

    id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    model: str = Field(..., min_length=1)
    color: str = Field(default="#38bdf8")
    # Explicitly send empty system message ("") to override baked-in Modelfile SYSTEM prompts
    override_system: bool = Field(default=True)
    # Use Ollama's native thinking field (None = model default, True/False = explicit)
    think: Optional[bool] = Field(default=True)
    # Leave None to preserve each model's native sampling defaults
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    top_k: Optional[int] = Field(default=None, ge=1)
    # 8192 is comfortable on 32 GB unified RAM while allowing long dialogues
    num_ctx: int = Field(default=8192, ge=1024, le=131072)
    # -1 means unlimited; 2048 gives plenty of room for both thinking and spoken reply
    num_predict: int = Field(default=2048, ge=-1)


def default_agents() -> list[AgentConfig]:
    return [
        AgentConfig(
            id="agent_a",
            name="Ornith 9B",
            model="ornith:9b",
            color="#38bdf8",
            override_system=True,
            think=True,
            num_ctx=8192,
            num_predict=2048,
        ),
        AgentConfig(
            id="agent_b",
            name="Gemma 4 E4B",
            model="gemma4:e4b",
            color="#a78bfa",
            override_system=True,
            think=True,
            num_ctx=8192,
            num_predict=2048,
        ),
    ]


class SessionConfig(BaseModel):
    """Top-level configuration for a zero-instruction autonomous session."""

    ollama_url: str = Field(default="http://127.0.0.1:11434")
    sessions_dir: str = Field(default="sessions")
    starter: str = Field(default="random")
    kickoff_mode: KickoffMode = Field(default="pure_unseeded")
    agency_mode: AgencyMode = Field(default="pure")
    web_access: bool = Field(default=False)
    max_tool_rounds_per_turn: int = Field(default=3, ge=1, le=8)
    memory_mode: MemoryMode = Field(default="warm")
    output_language: OutputLanguage = Field(default="free")
    peer_awareness: PeerAwareness = Field(default="blind")
    # Optional Turn-0 opening spark (None/empty = 100% pure unseeded, zero user words)
    initial_seed: Optional[str] = Field(default=None)
    max_turns: Optional[int] = Field(default=None, ge=1)
    loop_detection: bool = Field(default=True)
    pause_on_loop: bool = Field(default=False)
    agents: list[AgentConfig] = Field(default_factory=default_agents)

    @field_validator("agents")
    @classmethod
    def validate_two_plus_agents(cls, v: list[AgentConfig]) -> list[AgentConfig]:
        if len(v) < 2:
            raise ValueError("At least two agents are required for a conversation.")
        ids = [a.id for a in v]
        if len(set(ids)) != len(ids):
            raise ValueError("Agent IDs must be unique.")
        return v

    @property
    def keep_alive(self) -> str | int:
        return "15m" if self.memory_mode == "warm" else 0

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SessionConfig":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.model_validate(data)
