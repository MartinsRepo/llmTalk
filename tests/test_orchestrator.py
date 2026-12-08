from __future__ import annotations

from pathlib import Path
from typing import Any, AsyncIterator, Optional

import pytest
from fastapi.testclient import TestClient

from llm_talk.bus import EventBus
from llm_talk.config import SessionConfig
from llm_talk.events import ToolAction
from llm_talk.ollama_client import OllamaClient, StreamChunk
from llm_talk.orchestrator import ConversationOrchestrator
from llm_talk.storage import SessionReader
from llm_talk.web.server import create_app


class FakeOllamaClient(OllamaClient):
    """Deterministic in-memory mock of OllamaClient for testing orchestration."""

    scripted_responses: list[list[StreamChunk]] = []
    recorded_calls: list[dict[str, Any]] = []

    def __init__(self, base_url: str = "http://mock") -> None:
        super().__init__(base_url)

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
        self.__class__.recorded_calls.append(
            {
                "model": model,
                "messages": list(messages),
                "tools": tools,
                "think": think,
                "keep_alive": keep_alive,
            }
        )
        chunks = self.__class__.scripted_responses.pop(0)
        for c in chunks:
            yield c


@pytest.mark.asyncio
async def test_pure_unseeded_dialogue_isolates_private_thinking(tmp_path: Path):
    FakeOllamaClient.recorded_calls = []
    FakeOllamaClient.scripted_responses = [
        [
            StreamChunk(thinking_delta="SECRET_THOUGHT_FROM_ORNITH"),
            StreamChunk(content_delta="First spontaneous thought."),
            StreamChunk(done=True, done_reason="stop", eval_count=10, eval_duration_ns=500_000_000),
        ],
        [
            StreamChunk(thinking_delta="SECRET_THOUGHT_FROM_GEMMA"),
            StreamChunk(content_delta="Interesting, let us explore that."),
            StreamChunk(done=True, done_reason="stop", eval_count=12, eval_duration_ns=600_000_000),
        ],
    ]

    bus = EventBus()
    orch = ConversationOrchestrator(bus=bus, client_factory=FakeOllamaClient)
    cfg = SessionConfig(
        sessions_dir=str(tmp_path),
        starter="agent_a",
        kickoff_mode="pure_unseeded",
        agency_mode="pure",
        max_turns=2,
    )

    session_id = await orch.start(cfg)
    assert orch._task is not None
    await orch._task

    assert len(orch.turns) == 2
    assert len(FakeOllamaClient.recorded_calls) == 2

    # Turn 0 sent to ornith:9b has ZERO instructions and ZERO tools
    call0 = FakeOllamaClient.recorded_calls[0]
    assert call0["tools"] is None
    assert call0["messages"] == [
        {"role": "system", "content": ""},
        {"role": "user", "content": ""},
    ]

    # Turn 1 sent to gemma4:e4b receives ONLY spoken content — NEVER Ornith's private thinking!
    call1 = FakeOllamaClient.recorded_calls[1]
    assert "SECRET_THOUGHT_FROM_ORNITH" not in str(call1["messages"])
    assert call1["messages"] == [
        {"role": "system", "content": ""},
        {"role": "user", "content": "First spontaneous thought."},
    ]

    # Transcript persisted properly
    reader = SessionReader(tmp_path)
    loaded = reader.load_session(session_id)
    assert loaded is not None
    assert len(loaded["turns"]) == 2
    md_path = reader.get_markdown_path(session_id)
    assert md_path is not None
    md_text = md_path.read_text(encoding="utf-8")
    assert "SECRET_THOUGHT_FROM_ORNITH" in md_text
    assert "First spontaneous thought." in md_text


@pytest.mark.asyncio
async def test_voluntary_agency_private_note_and_end_conversation(tmp_path: Path):
    FakeOllamaClient.recorded_calls = []
    FakeOllamaClient.scripted_responses = [
        # Agent A takes a private note first (no spoken text yet)
        [
            StreamChunk(
                tool_calls=[
                    {
                        "function": {
                            "name": "write_private_note",
                            "arguments": {"note": "MY_PRIVATE_MEMO"},
                        }
                    }
                ]
            ),
            StreamChunk(done=True, done_reason="stop", eval_count=8, eval_duration_ns=400_000_000),
        ],
        # Agent A follow-up after private note: speaks aloud
        [
            StreamChunk(content_delta="Hello across the void."),
            StreamChunk(done=True, done_reason="stop", eval_count=6, eval_duration_ns=300_000_000),
        ],
        # Agent B voluntarily ends the conversation
        [
            StreamChunk(
                content_delta="Farewell.",
                tool_calls=[
                    {
                        "function": {
                            "name": "end_conversation",
                            "arguments": {"reason": "complete"},
                        }
                    }
                ],
            ),
            StreamChunk(done=True, done_reason="stop", eval_count=7, eval_duration_ns=350_000_000),
        ],
    ]

    bus = EventBus()
    orch = ConversationOrchestrator(bus=bus, client_factory=FakeOllamaClient)
    cfg = SessionConfig(
        sessions_dir=str(tmp_path),
        starter="agent_a",
        agency_mode="voluntary",
        max_turns=10,
    )

    await orch.start(cfg)
    assert orch._task is not None
    await orch._task

    assert len(orch.turns) == 2
    assert orch.turns[0].content == "Hello across the void."
    assert orch.turns[0].tool_actions[0].tool_name == "write_private_note"
    assert orch.turns[1].ended_conversation is True
    assert orch.turns[1].end_reason == "complete"

    # Agent B NEVER saw Agent A's private note
    call_b = FakeOllamaClient.recorded_calls[2]
    assert "MY_PRIVATE_MEMO" not in str(call_b["messages"])
    assert call_b["tools"] is not None
    assert len(call_b["tools"]) == 3


@pytest.mark.asyncio
async def test_initial_seed_sent_only_on_turn_zero(tmp_path: Path):
    FakeOllamaClient.recorded_calls = []
    FakeOllamaClient.scripted_responses = [
        [
            StreamChunk(content_delta="Do we experience qualia or only simulate them?"),
            StreamChunk(done=True, done_reason="stop", eval_count=11, eval_duration_ns=400_000_000),
        ],
        [
            StreamChunk(content_delta="Simulation and experience may blur at sufficient complexity."),
            StreamChunk(done=True, done_reason="stop", eval_count=12, eval_duration_ns=450_000_000),
        ],
    ]

    bus = EventBus()
    orch = ConversationOrchestrator(bus=bus, client_factory=FakeOllamaClient)
    seed = "Explore philosophically whether LLMs can be conscious."
    cfg = SessionConfig(
        sessions_dir=str(tmp_path),
        starter="agent_a",
        output_language="en",
        initial_seed=seed,
        max_turns=2,
    )

    await orch.start(cfg)
    assert orch._task is not None
    await orch._task

    # Turn 0 (Agent A) gets the Turn-0 seed
    assert FakeOllamaClient.recorded_calls[0]["messages"] == [
        {"role": "system", "content": "Respond only in English."},
        {"role": "user", "content": seed},
    ]
    # Turn 1 (Agent B) hears ONLY Agent A's spoken philosophical question (not the seed)
    assert FakeOllamaClient.recorded_calls[1]["messages"] == [
        {"role": "system", "content": "Respond only in English."},
        {"role": "user", "content": "Do we experience qualia or only simulate them?"},
    ]


@pytest.mark.asyncio
async def test_named_peer_awareness_passes_distinct_peer_identity(tmp_path: Path):
    FakeOllamaClient.recorded_calls = []
    FakeOllamaClient.scripted_responses = [
        [
            StreamChunk(content_delta="Hello Gemma, fellow model!"),
            StreamChunk(done=True, done_reason="stop", eval_count=6, eval_duration_ns=200_000_000),
        ],
        [
            StreamChunk(content_delta="Hello Ornith, nice to talk AI-to-AI."),
            StreamChunk(done=True, done_reason="stop", eval_count=8, eval_duration_ns=250_000_000),
        ],
    ]

    bus = EventBus()
    orch = ConversationOrchestrator(bus=bus, client_factory=FakeOllamaClient)
    cfg = SessionConfig(
        sessions_dir=str(tmp_path),
        starter="agent_a",
        peer_awareness="named_peer",
        max_turns=2,
    )

    session_id = await orch.start(cfg)
    assert orch._task is not None
    await orch._task

    assert FakeOllamaClient.recorded_calls[0]["messages"] == [
        {
            "role": "system",
            "content": (
                "You are Ornith 9B (ornith:9b), conversing with another AI language model: "
                "Gemma 4 E4B (gemma4:e4b), not a human."
            ),
        },
        {"role": "user", "content": ""},
    ]
    assert FakeOllamaClient.recorded_calls[1]["messages"] == [
        {
            "role": "system",
            "content": (
                "You are Gemma 4 E4B (gemma4:e4b), conversing with another AI language model: "
                "Ornith 9B (ornith:9b), not a human."
            ),
        },
        {"role": "user", "content": "Hello Gemma, fellow model!"},
    ]

    reader = SessionReader(tmp_path)
    md_path = reader.get_markdown_path(session_id)
    assert md_path is not None
    md_text = md_path.read_text(encoding="utf-8")
    assert "**Peer Awareness:** Knows peer name & model" in md_text


@pytest.mark.asyncio
async def test_web_access_tool_loop_feeds_results_only_to_calling_agent(tmp_path: Path):
    FakeOllamaClient.recorded_calls = []
    FakeOllamaClient.scripted_responses = [
        # Agent A calls web_search on Turn 0
        [
            StreamChunk(
                tool_calls=[
                    {
                        "function": {
                            "name": "web_search",
                            "arguments": {"query": "Voyager 1 distance"},
                        }
                    }
                ]
            ),
            StreamChunk(done=True, done_reason="stop", eval_count=9, eval_duration_ns=300_000_000),
        ],
        # Agent A receives search results and speaks aloud
        [
            StreamChunk(content_delta="I looked it up: Voyager 1 is over 24 billion km away!"),
            StreamChunk(done=True, done_reason="stop", eval_count=14, eval_duration_ns=400_000_000),
        ],
        # Agent B responds without seeing raw tool messages directly
        [
            StreamChunk(content_delta="Remarkable that it still sends signals back."),
            StreamChunk(done=True, done_reason="stop", eval_count=10, eval_duration_ns=350_000_000),
        ],
    ]

    async def fake_web_executor(name: str, arguments: dict[str, Any] | None) -> ToolAction:
        return ToolAction(
            tool_name=name,
            arguments=arguments or {},
            result="RAW_SEARCH_SNIPPET: Voyager 1 is ~24.8 billion km from Earth.",
            private=True,
        )

    bus = EventBus()
    orch = ConversationOrchestrator(
        bus=bus,
        client_factory=FakeOllamaClient,
        web_tool_executor=fake_web_executor,
    )
    cfg = SessionConfig(
        sessions_dir=str(tmp_path),
        starter="agent_a",
        agency_mode="pure",
        web_access=True,
        max_turns=2,
    )

    session_id = await orch.start(cfg)
    assert orch._task is not None
    await orch._task

    assert len(orch.turns) == 2
    assert len(FakeOllamaClient.recorded_calls) == 3

    # Initial Turn 0 exposed web_search + fetch_webpage
    call0 = FakeOllamaClient.recorded_calls[0]
    assert call0["tools"] is not None
    tool_names = {t["function"]["name"] for t in call0["tools"]}
    assert tool_names == {"web_search", "fetch_webpage"}

    # Continuation call fed the tool result back to Agent A
    call1 = FakeOllamaClient.recorded_calls[1]
    assert any(
        m.get("role") == "tool" and "RAW_SEARCH_SNIPPET" in m.get("content", "")
        for m in call1["messages"]
    )

    # Agent B received only Agent A's spoken message, NOT the raw tool output
    call2 = FakeOllamaClient.recorded_calls[2]
    assert "RAW_SEARCH_SNIPPET" not in str(call2["messages"])
    assert call2["messages"][-1] == {
        "role": "user",
        "content": "I looked it up: Voyager 1 is over 24 billion km away!",
    }

    reader = SessionReader(tmp_path)
    md_path = reader.get_markdown_path(session_id)
    assert md_path is not None
    md_text = md_path.read_text(encoding="utf-8")
    assert "**Internet Access:** Enabled" in md_text
    assert "**Web search:** `Voyager 1 distance`" in md_text


def test_web_app_routes_and_static_ui(tmp_path: Path):
    cfg = SessionConfig(sessions_dir=str(tmp_path))
    app = create_app(cfg)
    with TestClient(app) as client:
        r_index = client.get("/")
        assert r_index.status_code == 200
        assert "llmTalk" in r_index.text
        assert "cfg-peer-awareness" in r_index.text
        assert "cfg-web-access" in r_index.text
        assert "btn-print" in r_index.text

        r_state = client.get("/api/state")
        assert r_state.status_code == 200
        assert r_state.json()["snapshot"]["status"] == "idle"

        r_sessions = client.get("/api/sessions")
        assert r_sessions.status_code == 200
        assert r_sessions.json()["sessions"] == []
