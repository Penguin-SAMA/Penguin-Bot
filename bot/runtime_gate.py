"""Keep a turn on one configuration while allowing concurrent ordinary requests."""

import asyncio
from contextlib import asynccontextmanager


class RuntimeGate:
    def __init__(self) -> None:
        self._entry = asyncio.Lock()
        self._idle = asyncio.Event()
        self._idle.set()
        self._readers = 0

    @asynccontextmanager
    async def read(self):
        async with self._entry:
            self._readers += 1
            self._idle.clear()
        try:
            yield
        finally:
            self._readers -= 1
            if not self._readers:
                self._idle.set()

    @asynccontextmanager
    async def write(self):
        async with self._entry:
            await self._idle.wait()
            yield
