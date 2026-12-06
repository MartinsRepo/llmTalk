from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from llm_talk.bus import EventBus
from llm_talk.config import SessionConfig
from llm_talk.ollama_client import OllamaClient
from llm_talk.orchestrator import ConversationOrchestrator
from llm_talk.storage import SessionReader

STATIC_DIR = Path(__file__).parent / "static"


def create_app(default_config: SessionConfig | None = None) -> FastAPI:
    base_config = default_config or SessionConfig()
    bus = EventBus()
    orchestrator = ConversationOrchestrator(bus=bus)
    reader = SessionReader(base_config.sessions_dir)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        if orchestrator.status in ("running", "paused"):
            await orchestrator.stop(reason="server_shutdown")

    app = FastAPI(title="llmTalk Local Observatory", version="0.1.0", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    # Expose internals for testing
    app.state.bus = bus
    app.state.orchestrator = orchestrator
    app.state.base_config = base_config
    app.state.reader = reader

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        client = OllamaClient(base_config.ollama_url)
        try:
            models, running = await asyncio.gather(
                client.list_models(),
                client.get_running_models(),
            )
            return {
                "ollama_ok": True,
                "ollama_url": base_config.ollama_url,
                "models": [
                    {
                        "name": m.get("name", ""),
                        "size_gb": round(float(m.get("size", 0)) / (1024**3), 2),
                    }
                    for m in models
                ],
                "running": [
                    {
                        "name": r.get("name", ""),
                        "size_gb": round(float(r.get("size", 0)) / (1024**3), 2),
                        "size_vram_gb": round(float(r.get("size_vram", 0)) / (1024**3), 2),
                    }
                    for r in running
                ],
            }
        except Exception as exc:
            return {
                "ollama_ok": False,
                "ollama_url": base_config.ollama_url,
                "error": str(exc),
                "models": [],
                "running": [],
            }

    @app.get("/api/state")
    async def get_state() -> dict[str, Any]:
        return {
            "snapshot": orchestrator.get_snapshot(),
            "default_config": base_config.model_dump(mode="json"),
        }

    @app.post("/api/session/start")
    async def start_session(config: SessionConfig) -> dict[str, Any]:
        # Keep sessions inside configured sessions directory
        config.sessions_dir = base_config.sessions_dir
        session_id = await orchestrator.start(config)
        return {"session_id": session_id, "status": orchestrator.status}

    @app.post("/api/session/pause")
    async def pause_session() -> dict[str, Any]:
        await orchestrator.pause()
        return {"status": orchestrator.status}

    @app.post("/api/session/resume")
    async def resume_session() -> dict[str, Any]:
        await orchestrator.resume()
        return {"status": orchestrator.status}

    @app.post("/api/session/step")
    async def step_session() -> dict[str, Any]:
        await orchestrator.step_once()
        return {"status": orchestrator.status}

    @app.post("/api/session/stop")
    async def stop_session() -> dict[str, Any]:
        await orchestrator.stop(reason="stopped_by_observer")
        return {"status": orchestrator.status}

    @app.get("/api/sessions")
    async def list_sessions() -> dict[str, Any]:
        return {"sessions": reader.list_sessions()}

    @app.get("/api/sessions/{session_id}")
    async def get_session(session_id: str) -> dict[str, Any]:
        data = reader.load_session(session_id)
        if data is None:
            raise HTTPException(status_code=404, detail="Session not found")
        return data

    @app.get("/api/sessions/{session_id}/markdown")
    async def download_markdown(session_id: str) -> FileResponse:
        md_path = reader.get_markdown_path(session_id)
        if md_path is None:
            raise HTTPException(status_code=404, detail="Transcript not found")
        return FileResponse(
            path=str(md_path),
            media_type="text/markdown; charset=utf-8",
            filename=f"llmtalk_{session_id}.md",
        )

    @app.websocket("/ws")
    async def websocket_events(ws: WebSocket) -> None:
        await ws.accept()
        queue = bus.subscribe(maxsize=1024)
        try:
            # Send full current snapshot immediately on connect
            await ws.send_json(
                {
                    "type": "snapshot",
                    "snapshot": orchestrator.get_snapshot(),
                }
            )
            while True:
                event = await queue.get()
                await ws.send_text(event.model_dump_json())
        except (WebSocketDisconnect, asyncio.CancelledError):
            pass
        finally:
            bus.unsubscribe(queue)

    return app


app = create_app()
