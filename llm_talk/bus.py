from __future__ import annotations

import asyncio
from typing import AsyncIterator

from llm_talk.events import BaseEvent


class EventBus:
    """Lightweight async pub/sub bus broadcasting orchestration events to observers."""

    def __init__(self) -> None:
        self._subscribers: set[asyncio.Queue[BaseEvent]] = set()

    def subscribe(self, maxsize: int = 512) -> asyncio.Queue[BaseEvent]:
        q: asyncio.Queue[BaseEvent] = asyncio.Queue(maxsize=maxsize)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, queue: asyncio.Queue[BaseEvent]) -> None:
        self._subscribers.discard(queue)

    async def publish(self, event: BaseEvent) -> None:
        dead: list[asyncio.Queue[BaseEvent]] = []
        for q in list(self._subscribers):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                # Drop oldest delta if a slow UI client falls behind
                try:
                    q.get_nowait()
                    q.put_nowait(event)
                except asyncio.QueueEmpty:
                    dead.append(q)
        for q in dead:
            self._subscribers.discard(q)

    async def stream(self) -> AsyncIterator[BaseEvent]:
        q = self.subscribe()
        try:
            while True:
                yield await q.get()
        finally:
            self.unsubscribe(q)
