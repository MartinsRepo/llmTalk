from __future__ import annotations

import argparse
import asyncio
import sys
import webbrowser
from pathlib import Path

import uvicorn

from llm_talk.bus import EventBus
from llm_talk.config import SessionConfig
from llm_talk.events import (
    ContentDeltaEvent,
    ErrorEvent,
    LoopWarningEvent,
    SessionEndedEvent,
    ThinkingDeltaEvent,
    ToolActionEvent,
    TurnCompletedEvent,
    TurnStartedEvent,
)
from llm_talk.ollama_client import OllamaClient
from llm_talk.orchestrator import ConversationOrchestrator
from llm_talk.web.server import create_app


def _load_config(path: str | None) -> SessionConfig:
    if path:
        return SessionConfig.from_yaml(path)
    default_file = Path("config.yaml")
    if default_file.exists():
        return SessionConfig.from_yaml(default_file)
    return SessionConfig()


async def _cmd_check(config: SessionConfig) -> int:
    client = OllamaClient(config.ollama_url)
    print(f"Checking Ollama at {config.ollama_url} ...")
    try:
        models = await client.list_models()
        running = await client.get_running_models()
    except Exception as exc:
        print(f"[ERROR] Could not connect to Ollama: {exc}")
        return 1

    names = {m.get("name", "") for m in models}
    print(f"Found {len(models)} installed model(s).")
    ok = True
    for agent in config.agents:
        present = agent.model in names
        status = "OK" if present else "MISSING"
        print(f"  - {agent.name} ({agent.model}): {status}")
        if not present:
            ok = False

    if running:
        print("Currently loaded in RAM:")
        for r in running:
            gb = float(r.get("size", 0)) / (1024**3)
            print(f"  - {r.get('name')} ({gb:.2f} GB)")
    else:
        print("Currently loaded in RAM: none")

    return 0 if ok else 1


async def _cmd_run(config: SessionConfig, show_thinking: bool) -> int:
    bus = EventBus()
    orchestrator = ConversationOrchestrator(bus=bus)
    queue = bus.subscribe()

    session_id = await orchestrator.start(config)
    print(f"Started autonomous session: {session_id}")
    print("Press Ctrl+C to stop cleanly.\n")

    in_thinking = False
    try:
        while True:
            event = await queue.get()
            if isinstance(event, TurnStartedEvent):
                in_thinking = False
                print(f"\n=== Turn {event.turn_index + 1} | {event.agent_name} ({event.model}) ===")
            elif isinstance(event, ThinkingDeltaEvent):
                if show_thinking:
                    if not in_thinking:
                        print("[private thinking] ", end="", flush=True)
                        in_thinking = True
                    print(event.delta, end="", flush=True)
            elif isinstance(event, ContentDeltaEvent):
                if in_thinking:
                    print("\n[spoken]\n", end="", flush=True)
                    in_thinking = False
                print(event.delta, end="", flush=True)
            elif isinstance(event, ToolActionEvent):
                print(f"\n[agency action: {event.action.tool_name}({event.action.arguments})]")
            elif isinstance(event, TurnCompletedEvent):
                t = event.turn
                print(
                    f"\n--- ({t.eval_tokens} tok, {t.tokens_per_sec:.1f} tok/s, load {t.load_ms:.0f} ms) ---"
                )
            elif isinstance(event, LoopWarningEvent):
                print(f"\n[loop warning] {event.message}")
            elif isinstance(event, ErrorEvent):
                print(f"\n[error] {event.message}")
            elif isinstance(event, SessionEndedEvent):
                print(f"\nSession ended: {event.reason} ({event.total_turns} turns)")
                break
    except KeyboardInterrupt:
        print("\nStopping session...")
        await orchestrator.stop(reason="keyboard_interrupt")
    finally:
        bus.unsubscribe(queue)

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="llmtalk",
        description="Autonomous zero-instruction agent-to-agent conversation runtime for Ollama.",
    )
    parser.add_argument("--config", help="Path to YAML config file", default=None)

    sub = parser.add_subparsers(dest="command")

    web_p = sub.add_parser("web", help="Launch the local Web Observer UI (default)")
    web_p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    web_p.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    web_p.add_argument("--open", action="store_true", help="Open the UI in your browser")

    sub.add_parser("check", help="Check Ollama connectivity and configured models")

    run_p = sub.add_parser("run", help="Run a headless conversation directly in the terminal")
    run_p.add_argument("--max-turns", type=int, default=None)
    run_p.add_argument("--agency", choices=["pure", "voluntary"], default=None)
    run_p.add_argument("--memory", choices=["warm", "swap"], default=None)
    run_p.add_argument("--kickoff", choices=["pure_unseeded", "raw_continuation"], default=None)
    run_p.add_argument("--language", choices=["free", "en", "de"], default=None)
    run_p.add_argument(
        "--peer-awareness",
        choices=["blind", "ai_peer", "named_peer"],
        default=None,
        help="Whether agents are told they are talking to another AI model",
    )
    run_p.add_argument(
        "--web-access",
        action="store_true",
        help="Enable read-only internet access tools (web_search, fetch_webpage)",
    )
    run_p.add_argument("--seed", type=str, default=None, help="Optional Turn-0 opening seed")
    run_p.add_argument("--no-thinking", action="store_true", help="Hide private thinking output")

    args = parser.parse_args()
    config = _load_config(args.config)
    cmd = args.command or "web"

    if cmd == "check":
        sys.exit(asyncio.run(_cmd_check(config)))

    if cmd == "run":
        if args.max_turns is not None:
            config.max_turns = args.max_turns
        if args.agency is not None:
            config.agency_mode = args.agency
        if args.memory is not None:
            config.memory_mode = args.memory
        if args.kickoff is not None:
            config.kickoff_mode = args.kickoff
        if args.language is not None:
            config.output_language = args.language
        if args.peer_awareness is not None:
            config.peer_awareness = args.peer_awareness
        if args.web_access:
            config.web_access = True
        if args.seed is not None:
            config.initial_seed = args.seed
        sys.exit(asyncio.run(_cmd_run(config, show_thinking=not args.no_thinking)))

    # Default: web UI
    host = getattr(args, "host", "127.0.0.1")
    port = getattr(args, "port", 8765)
    url = f"http://{host}:{port}"
    print(f"llmTalk Local Observatory running at {url}")
    if getattr(args, "open", False):
        webbrowser.open(url)
    app = create_app(config)
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
