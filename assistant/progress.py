"""One signal for everything that runs in the background: downloads, tool installs, model loads.

The bus says *that* something changed, never *what*. The managers stay the only copy of their
state, a listener reads a fresh snapshot after each signal, and one that falls behind skips the
steps it missed instead of working through a queue of them.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator


class ProgressBus:
    def __init__(self) -> None:
        self._listeners: set[asyncio.Event] = set()
        self._closed = False

    def changed(self) -> None:
        """Wake every listener. Event loop only: ``asyncio.Event`` is not thread-safe."""
        for event in self._listeners:
            event.set()

    def close(self) -> None:
        """End every ``watch``, now and later. The server waits for open responses before it
        stops, and a progress stream never ends by itself."""
        self._closed = True
        self.changed()

    async def watch(self) -> AsyncIterator[None]:
        """Yield once at the start, then after every change since the previous yield."""
        event = asyncio.Event()
        self._listeners.add(event)
        try:
            while not self._closed:
                # Cleared before the listener reads: a change during the read wakes it again.
                event.clear()
                yield
                await event.wait()
        finally:
            self._listeners.discard(event)
