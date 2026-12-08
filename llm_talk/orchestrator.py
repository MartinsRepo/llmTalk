from __future__ import annotations

import asyncio
import random
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Optional

from llm_talk.agent import AutonomousAgent
from llm_talk.bus import EventBus
from llm_talk.config import SessionConfig
from llm_talk.events import (
    AgentPhase,
    BaseEvent,
    ContentDeltaEvent,
    ErrorEvent,
    LoopWarningEvent,
    PhaseChangedEvent,
    SessionEndedEvent,
    SessionStartedEvent,
    SessionStateChangedEvent,
    SessionStatus,
    ThinkingDeltaEvent,
    ToolAction,
    ToolActionEvent,
    TurnCompletedEvent,
    TurnRecord,
    TurnStartedEvent,
)
from llm_talk.ollama_client import OllamaClient
from llm_talk.storage import TranscriptStore
from llm_talk.tools import VOLUNTARY_AGENCY_TOOLS, execute_agency_tool
from llm_talk.web_tools import WEB_ACCESS_TOOLS, WEB_TOOL_NAMES, execute_web_tool


def _trigram_jaccard(text_a: str, text_b: str) -> float:
    """Compute word trigram Jaccard similarity for non-intrusive loop detection."""
    words_a = re.findall(r"\w+", text_a.lower())
    words_b = re.findall(r"\w+", text_b.lower())
    if len(words_a) < 6 or len(words_b) < 6:
        return 0.0
    grams_a = {tuple(words_a[i : i + 3]) for i in range(len(words_a) - 2)}
    grams_b = {tuple(words_b[i : i + 3]) for i in range(len(words_b) - 2)}
    union = grams_a | grams_b
    if not union:
        return 0.0
    return len(grams_a & grams_b) / len(union)


class ConversationOrchestrator:
    """
    Autonomous multi-agent conversation orchestrator.

    Drives unguided conversations between local Ollama agents while emitting
    structured live events for observer UIs and persistent transcripts.
    """

    def __init__(
        self,
        bus: EventBus,
        client_factory: type[OllamaClient] = OllamaClient,
        web_tool_executor: Callable[[str, dict[str, Any] | None], Awaitable[ToolAction]] = execute_web_tool,
    ) -> None:
        self.bus = bus
        self._client_factory = client_factory
        self._web_tool_executor = web_tool_executor

        self.status: SessionStatus = "idle"
        self.session_id: Optional[str] = None
        self.config: Optional[SessionConfig] = None
        self.agents: list[AutonomousAgent] = []
        self.turns: list[TurnRecord] = []
        self.warnings: list[dict[str, Any]] = []

        self._store: Optional[TranscriptStore] = None
        self._task: Optional[asyncio.Task[None]] = None
        self._resume_event = asyncio.Event()
        self._resume_event.set()
        self._step_budget: Optional[int] = None
        self._stop_requested = False

        # Live in-flight turn snapshot so newly connected UIs see streaming progress
        self._active_turn: Optional[dict[str, Any]] = None
        self._active_phase: AgentPhase = "idle"
        self._starter_agent_id: Optional[str] = None

    async def _emit(self, event: BaseEvent) -> None:
        if self._store is not None:
            self._store.record_event(event)
        await self.bus.publish(event)

    def get_snapshot(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "session_id": self.session_id,
            "starter_agent_id": self._starter_agent_id,
            "config": self.config.model_dump(mode="json") if self.config else None,
            "turns": [t.model_dump(mode="json") for t in self.turns],
            "warnings": list(self.warnings),
            "active_turn": dict(self._active_turn) if self._active_turn else None,
            "active_phase": self._active_phase,
        }

    async def start(self, config: SessionConfig) -> str:
        """Start a brand-new autonomous conversation session."""
        if self._task and not self._task.done():
            await self.stop(reason="restarted_by_observer")

        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.session_id = f"{ts}_{uuid.uuid4().hex[:6]}"
        self.config = config
        self.agents = [
            AutonomousAgent(
                a,
                output_language=config.output_language,
                peer_awareness=config.peer_awareness,
                peers=[other for other in config.agents if other.id != a.id],
            )
            for a in config.agents
        ]
        self.turns = []
        self.warnings = []
        self._active_turn = None
        self._active_phase = "idle"
        self._stop_requested = False
        self._step_budget = None
        self._resume_event.set()

        self._store = TranscriptStore(config.sessions_dir, self.session_id, config)
        self.status = "running"

        self._task = asyncio.create_task(self._run_loop(), name=f"llmtalk-{self.session_id}")
        return self.session_id

    async def pause(self) -> None:
        if self.status == "running":
            self.status = "paused"
            self._step_budget = None
            self._resume_event.clear()
            if self.session_id:
                await self._emit(
                    SessionStateChangedEvent(
                        session_id=self.session_id,
                        status="paused",
                        detail="Paused by observer",
                    )
                )

    async def resume(self) -> None:
        if self.status == "paused":
            self.status = "running"
            self._step_budget = None
            self._resume_event.set()
            if self.session_id:
                await self._emit(
                    SessionStateChangedEvent(
                        session_id=self.session_id,
                        status="running",
                        detail="Resumed by observer",
                    )
                )

    async def step_once(self) -> None:
        """Execute exactly one next turn, then pause again."""
        if self.status == "paused":
            self.status = "running"
            self._step_budget = 1
            self._resume_event.set()
            if self.session_id:
                await self._emit(
                    SessionStateChangedEvent(
                        session_id=self.session_id,
                        status="running",
                        detail="Stepping 1 turn",
                    )
                )

    async def stop(self, reason: str = "stopped_by_observer") -> None:
        self._stop_requested = True
        self._resume_event.set()
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        if self.status != "stopped" and self.session_id:
            self.status = "stopped"
            self._active_turn = None
            self._active_phase = "idle"
            await self._emit(
                SessionStateChangedEvent(
                    session_id=self.session_id,
                    status="stopped",
                    detail=reason,
                )
            )
            await self._emit(
                SessionEndedEvent(
                    session_id=self.session_id,
                    reason=reason,
                    total_turns=len(self.turns),
                )
            )

    def _choose_starter_index(self, config: SessionConfig) -> int:
        if config.starter == "random":
            return random.randrange(len(self.agents))
        for idx, agent in enumerate(self.agents):
            if agent.id == config.starter:
                return idx
        return 0

    async def _run_loop(self) -> None:
        assert self.config is not None
        assert self.session_id is not None

        config = self.config
        client = self._client_factory(config.ollama_url)
        speaker_idx = self._choose_starter_index(config)
        self._starter_agent_id = self.agents[speaker_idx].id

        await self._emit(
            SessionStartedEvent(
                session_id=self.session_id,
                config=config.model_dump(mode="json"),
                starter_agent_id=self._starter_agent_id,
            )
        )
        await self._emit(
            SessionStateChangedEvent(
                session_id=self.session_id,
                status="running",
                detail="Session started",
            )
        )

        end_reason = "completed"
        consecutive_silences = 0

        try:
            turn_index = 0
            while not self._stop_requested:
                # Honor pause gate before starting the next turn
                await self._resume_event.wait()
                if self._stop_requested:
                    end_reason = "stopped_by_observer"
                    break

                if config.max_turns is not None and turn_index >= config.max_turns:
                    end_reason = f"max_turns_reached ({config.max_turns})"
                    break

                agent = self.agents[speaker_idx]
                record = await self._execute_turn(
                    client=client,
                    agent=agent,
                    turn_index=turn_index,
                    is_kickoff=(turn_index == 0),
                )
                self.turns.append(record)
                self._active_turn = None
                self._active_phase = "idle"
                await self._emit(TurnCompletedEvent(session_id=self.session_id, turn=record))

                # Broadcast spoken utterance to all other agents (thinking stays strictly private!)
                if record.content.strip():
                    consecutive_silences = 0
                    for other in self.agents:
                        if other.id != agent.id:
                            other.receive_utterance(record.content)
                else:
                    consecutive_silences += 1

                # Voluntary conversation termination by the agent itself
                if record.ended_conversation:
                    reason_detail = f" ({record.end_reason})" if record.end_reason else ""
                    end_reason = f"ended_voluntarily_by_{agent.id}{reason_detail}"
                    break

                # If every agent stays silent consecutively for a full cycle, pause/stop gently
                if consecutive_silences >= len(self.agents) * 2:
                    end_reason = "mutual_silence"
                    break

                # Non-intrusive loop detection (observer alert only; never modifies prompts)
                if config.loop_detection and record.content.strip():
                    await self._check_loop(turn_index, record)

                turn_index += 1
                speaker_idx = (speaker_idx + 1) % len(self.agents)

                # Step-once mode: automatically pause after completing 1 turn
                if self._step_budget is not None:
                    self._step_budget -= 1
                    if self._step_budget <= 0:
                        self._step_budget = None
                        self.status = "paused"
                        self._resume_event.clear()
                        await self._emit(
                            SessionStateChangedEvent(
                                session_id=self.session_id,
                                status="paused",
                                detail="Completed stepped turn",
                            )
                        )

        except asyncio.CancelledError:
            end_reason = "stopped_by_observer"
            raise
        except Exception as exc:
            end_reason = f"error: {exc}"
            await self._emit(
                ErrorEvent(
                    session_id=self.session_id,
                    turn_index=len(self.turns),
                    agent_id=self.agents[speaker_idx].id if self.agents else None,
                    message=str(exc),
                )
            )
        finally:
            self._active_turn = None
            self._active_phase = "idle"
            if self.status != "stopped":
                self.status = "stopped"
                await self._emit(
                    SessionStateChangedEvent(
                        session_id=self.session_id,
                        status="stopped",
                        detail=end_reason,
                    )
                )
                await self._emit(
                    SessionEndedEvent(
                        session_id=self.session_id,
                        reason=end_reason,
                        total_turns=len(self.turns),
                    )
                )

    async def _set_phase(self, turn_index: int, agent: AutonomousAgent, phase: AgentPhase) -> None:
        if self._active_phase == phase or self.session_id is None:
            return
        self._active_phase = phase
        if self._active_turn is not None:
            self._active_turn["phase"] = phase
        await self._emit(
            PhaseChangedEvent(
                session_id=self.session_id,
                turn_index=turn_index,
                agent_id=agent.id,
                agent_name=agent.name,
                phase=phase,
            )
        )

    async def _execute_turn(
        self,
        *,
        client: OllamaClient,
        agent: AutonomousAgent,
        turn_index: int,
        is_kickoff: bool,
    ) -> TurnRecord:
        assert self.config is not None
        assert self.session_id is not None

        config = self.config
        tool_defs: list[dict[str, Any]] = []
        if config.agency_mode == "voluntary":
            tool_defs.extend(VOLUNTARY_AGENCY_TOOLS)
        if config.web_access:
            tool_defs.extend(WEB_ACCESS_TOOLS)
        tools = tool_defs or None

        self._active_turn = {
            "turn_index": turn_index,
            "agent_id": agent.id,
            "agent_name": agent.name,
            "model": agent.model,
            "color": agent.config.color,
            "thinking": "",
            "content": "",
            "tool_actions": [],
            "phase": "loading",
            "started_at": time.monotonic(),
        }
        await self._emit(
            TurnStartedEvent(
                session_id=self.session_id,
                turn_index=turn_index,
                agent_id=agent.id,
                agent_name=agent.name,
                model=agent.model,
                color=agent.config.color,
            )
        )
        await self._set_phase(turn_index, agent, "loading")

        # Turn 0: optional raw unconditioned continuation mode
        seed_text = (config.initial_seed or "").strip()
        if is_kickoff and config.kickoff_mode == "raw_continuation":
            return await self._execute_raw_kickoff(client, agent, turn_index, seed_text=seed_text)

        # Standard chat turn (Turn 0 uses optional initial_seed if provided, else empty trigger "")
        kickoff_trigger = seed_text if (is_kickoff and seed_text) else ""
        wire_messages = agent.build_wire_messages(kickoff_trigger=kickoff_trigger)
        result = await self._stream_chat_once(
            client=client,
            agent=agent,
            turn_index=turn_index,
            wire_messages=wire_messages,
            tools=tools,
            keep_alive=config.keep_alive,
        )

        # Automatic minimal fallback ONLY if pure_unseeded Turn 0 produced empty text & no tools
        fallback_used = False
        if (
            is_kickoff
            and not seed_text
            and not result["content"].strip()
            and not result["raw_tool_calls"]
        ):
            fallback_used = True
            wire_messages = agent.build_wire_messages(kickoff_trigger="...")
            result = await self._stream_chat_once(
                client=client,
                agent=agent,
                turn_index=turn_index,
                wire_messages=wire_messages,
                tools=tools,
                keep_alive=config.keep_alive,
                reset_active_buffers=True,
            )

        # Process any voluntary agency or web access tool calls in a bounded multi-round loop
        tool_actions: list[ToolAction] = []
        stayed_silent = False
        ended_conversation = False
        end_reason: Optional[str] = None

        all_thinking_parts: list[str] = [result["thinking"]] if result["thinking"] else []
        all_content_parts: list[str] = [result["content"]] if result["content"] else []
        prompt_tokens = result["prompt_tokens"]
        eval_tokens = result["eval_tokens"]
        load_ms = result["load_ms"]
        eval_ms = result["eval_ms"]
        total_ms = result["total_ms"]
        done_reason = result["done_reason"]

        # Record Turn-0 seed (if used) once before recording this agent's turn(s)
        if is_kickoff and seed_text:
            agent.receive_utterance(seed_text)

        current = result
        max_rounds = config.max_tool_rounds_per_turn

        for round_idx in range(max_rounds + 1):
            raw_calls = current["raw_tool_calls"]
            if not raw_calls:
                agent.record_self_turn(content=current["content"])
                break

            round_results: list[tuple[str, str]] = []
            only_private_notes = True
            has_web_call = False

            for tc in raw_calls:
                fn = tc.get("function") or {}
                t_name = str(fn.get("name") or "")
                t_args = fn.get("arguments")
                if isinstance(t_args, str):
                    try:
                        import json

                        t_args = json.loads(t_args)
                    except Exception:
                        t_args = {"raw": t_args}

                if t_name in WEB_TOOL_NAMES and config.web_access:
                    await self._set_phase(turn_index, agent, "searching")
                    action = await self._web_tool_executor(t_name, t_args)
                    has_web_call = True
                    only_private_notes = False
                else:
                    action = execute_agency_tool(t_name, t_args)
                    if action.tool_name == "write_private_note":
                        agent.add_private_note(str(action.arguments.get("note", "")))
                    elif action.tool_name == "stay_silent":
                        stayed_silent = True
                        only_private_notes = False
                    elif action.tool_name == "end_conversation":
                        ended_conversation = True
                        end_reason = str(action.arguments.get("reason", "")).strip() or None
                        only_private_notes = False
                    else:
                        only_private_notes = False

                tool_actions.append(action)
                round_results.append((action.tool_name, action.result))

                if self._active_turn is not None:
                    self._active_turn["tool_actions"].append(action.model_dump(mode="json"))
                await self._emit(
                    ToolActionEvent(
                        session_id=self.session_id,
                        turn_index=turn_index,
                        agent_id=agent.id,
                        action=action,
                    )
                )

            agent.record_self_turn(
                content=current["content"],
                tool_calls=raw_calls,
                tool_results=round_results,
            )

            should_continue = (
                not stayed_silent
                and not ended_conversation
                and round_idx < max_rounds
                and (has_web_call or (only_private_notes and not current["content"].strip()))
            )
            if not should_continue:
                break

            # On the final continuation round, disable tools so the agent produces a spoken reply
            next_tools = tools if (round_idx + 1) < max_rounds else None
            followup_messages = agent.build_wire_messages(allow_tool_continuation=True)
            wire_messages = followup_messages

            if all_content_parts and self._active_turn is not None:
                self._active_turn["content"] += "\n\n"
                await self._emit(
                    ContentDeltaEvent(
                        session_id=self.session_id,
                        turn_index=turn_index,
                        agent_id=agent.id,
                        delta="\n\n",
                    )
                )

            current = await self._stream_chat_once(
                client=client,
                agent=agent,
                turn_index=turn_index,
                wire_messages=followup_messages,
                tools=next_tools,
                keep_alive=config.keep_alive,
            )
            if current["thinking"]:
                all_thinking_parts.append(current["thinking"])
            if current["content"]:
                all_content_parts.append(current["content"])
            prompt_tokens = current["prompt_tokens"] or prompt_tokens
            eval_tokens += current["eval_tokens"]
            load_ms += current["load_ms"]
            eval_ms += current["eval_ms"]
            total_ms += current["total_ms"]
            done_reason = current["done_reason"]

        final_content = "\n\n".join(p for p in all_content_parts if p)
        final_thinking = "\n\n".join(p for p in all_thinking_parts if p)
        eval_sec = eval_ms / 1000.0 if eval_ms > 0 else 0.0
        tok_per_sec = (eval_tokens / eval_sec) if eval_sec > 0 else 0.0

        return TurnRecord(
            turn_index=turn_index,
            agent_id=agent.id,
            agent_name=agent.name,
            model=agent.model,
            color=agent.config.color,
            content=final_content,
            thinking=final_thinking,
            tool_actions=tool_actions,
            stayed_silent=stayed_silent,
            ended_conversation=ended_conversation,
            end_reason=end_reason,
            kickoff_fallback_used=fallback_used,
            done_reason=done_reason,
            prompt_tokens=prompt_tokens,
            eval_tokens=eval_tokens,
            load_ms=load_ms,
            eval_ms=eval_ms,
            total_ms=total_ms,
            tokens_per_sec=tok_per_sec,
            wire_messages=wire_messages,
        )

    async def _stream_chat_once(
        self,
        *,
        client: OllamaClient,
        agent: AutonomousAgent,
        turn_index: int,
        wire_messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        keep_alive: str | int,
        reset_active_buffers: bool = False,
    ) -> dict[str, Any]:
        assert self.session_id is not None

        if reset_active_buffers and self._active_turn is not None:
            self._active_turn["thinking"] = ""
            self._active_turn["content"] = ""

        thinking_parts: list[str] = []
        content_parts: list[str] = []
        raw_tool_calls: list[dict[str, Any]] = []
        done_reason: Optional[str] = None
        prompt_tokens = 0
        eval_tokens = 0
        load_ms = 0.0
        eval_ms = 0.0
        total_ms = 0.0

        async for chunk in client.chat_stream(
            model=agent.model,
            messages=wire_messages,
            options=agent.build_options(),
            think=agent.config.think,
            tools=tools,
            keep_alive=keep_alive,
        ):
            if chunk.thinking_delta:
                await self._set_phase(turn_index, agent, "thinking")
                thinking_parts.append(chunk.thinking_delta)
                if self._active_turn is not None:
                    self._active_turn["thinking"] += chunk.thinking_delta
                await self._emit(
                    ThinkingDeltaEvent(
                        session_id=self.session_id,
                        turn_index=turn_index,
                        agent_id=agent.id,
                        delta=chunk.thinking_delta,
                    )
                )

            if chunk.content_delta:
                await self._set_phase(turn_index, agent, "speaking")
                content_parts.append(chunk.content_delta)
                if self._active_turn is not None:
                    self._active_turn["content"] += chunk.content_delta
                await self._emit(
                    ContentDeltaEvent(
                        session_id=self.session_id,
                        turn_index=turn_index,
                        agent_id=agent.id,
                        delta=chunk.content_delta,
                    )
                )

            if chunk.tool_calls:
                raw_tool_calls.extend(chunk.tool_calls)

            if chunk.done:
                done_reason = chunk.done_reason
                prompt_tokens = chunk.prompt_eval_count
                eval_tokens = chunk.eval_count
                load_ms = chunk.load_duration_ns / 1e6
                eval_ms = chunk.eval_duration_ns / 1e6
                total_ms = chunk.total_duration_ns / 1e6

        return {
            "thinking": "".join(thinking_parts),
            "content": "".join(content_parts),
            "raw_tool_calls": raw_tool_calls,
            "done_reason": done_reason,
            "prompt_tokens": prompt_tokens,
            "eval_tokens": eval_tokens,
            "load_ms": load_ms,
            "eval_ms": eval_ms,
            "total_ms": total_ms,
        }

    async def _execute_raw_kickoff(
        self,
        client: OllamaClient,
        agent: AutonomousAgent,
        turn_index: int,
        seed_text: str = "",
    ) -> TurnRecord:
        assert self.config is not None
        assert self.session_id is not None

        content_parts: list[str] = []
        thinking_parts: list[str] = []
        done_reason: Optional[str] = None
        prompt_tokens = 0
        eval_tokens = 0
        load_ms = 0.0
        eval_ms = 0.0
        total_ms = 0.0

        options = agent.build_options()
        # Keep raw Turn 0 reasonably bounded so an unprompted raw stream doesn't ramble forever
        options["num_predict"] = min(options.get("num_predict", 512), 512) if options.get("num_predict", -1) > 0 else 512

        async for chunk in client.generate_raw_stream(
            model=agent.model,
            prompt=seed_text,
            options=options,
            keep_alive=self.config.keep_alive,
        ):
            if chunk.thinking_delta:
                await self._set_phase(turn_index, agent, "thinking")
                thinking_parts.append(chunk.thinking_delta)
                if self._active_turn is not None:
                    self._active_turn["thinking"] += chunk.thinking_delta
                await self._emit(
                    ThinkingDeltaEvent(
                        session_id=self.session_id,
                        turn_index=turn_index,
                        agent_id=agent.id,
                        delta=chunk.thinking_delta,
                    )
                )
            if chunk.content_delta:
                await self._set_phase(turn_index, agent, "speaking")
                content_parts.append(chunk.content_delta)
                if self._active_turn is not None:
                    self._active_turn["content"] += chunk.content_delta
                await self._emit(
                    ContentDeltaEvent(
                        session_id=self.session_id,
                        turn_index=turn_index,
                        agent_id=agent.id,
                        delta=chunk.content_delta,
                    )
                )
            if chunk.done:
                done_reason = chunk.done_reason
                prompt_tokens = chunk.prompt_eval_count
                eval_tokens = chunk.eval_count
                load_ms = chunk.load_duration_ns / 1e6
                eval_ms = chunk.eval_duration_ns / 1e6
                total_ms = chunk.total_duration_ns / 1e6

        content = "".join(content_parts).strip()
        agent.record_self_turn(content=content)

        eval_sec = eval_ms / 1000.0 if eval_ms > 0 else 0.0
        tok_per_sec = (eval_tokens / eval_sec) if eval_sec > 0 else 0.0

        return TurnRecord(
            turn_index=turn_index,
            agent_id=agent.id,
            agent_name=agent.name,
            model=agent.model,
            color=agent.config.color,
            content=content,
            thinking="".join(thinking_parts),
            done_reason=done_reason,
            prompt_tokens=prompt_tokens,
            eval_tokens=eval_tokens,
            load_ms=load_ms,
            eval_ms=eval_ms,
            total_ms=total_ms,
            tokens_per_sec=tok_per_sec,
            wire_messages=[{"mode": "raw_continuation", "prompt": seed_text}],
        )

    async def _check_loop(self, turn_index: int, current: TurnRecord) -> None:
        assert self.config is not None
        assert self.session_id is not None

        # Compare against the same agent's previous turn (2 turns ago for 2 agents)
        same_agent_prev = [
            t for t in self.turns[:-1] if t.agent_id == current.agent_id and t.content.strip()
        ]
        if not same_agent_prev:
            return

        sim = _trigram_jaccard(current.content, same_agent_prev[-1].content)
        if sim >= 0.72:
            paused = False
            if self.config.pause_on_loop:
                paused = True
                self.status = "paused"
                self._resume_event.clear()
                await self._emit(
                    SessionStateChangedEvent(
                        session_id=self.session_id,
                        status="paused",
                        detail=f"Auto-paused on high repetition ({sim:.0%})",
                    )
                )

            warn = LoopWarningEvent(
                session_id=self.session_id,
                turn_index=turn_index,
                similarity=round(sim, 3),
                paused=paused,
                message=(
                    f"High repetition detected for {current.agent_name} "
                    f"({sim:.0%} trigram overlap with previous turn). "
                    f"No text was injected."
                ),
            )
            self.warnings.append(warn.model_dump(mode="json"))
            await self._emit(warn)
