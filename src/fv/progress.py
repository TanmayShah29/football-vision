"""Progress of long loops: a terminal bar, plus an optional listener (the web page)."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from typing import TypeVar

from tqdm import tqdm

T = TypeVar("T")
_listener: Callable[[float], None] | None = None


@contextmanager
def listen(fn: Callable[[float], None]) -> Iterator[None]:
    """Call `fn` with the finished share (0 to 1) of every tracked loop. An exception raised by
    `fn` stops the loop, which is how a run is cancelled."""
    global _listener
    before, _listener = _listener, fn
    try:
        yield
    finally:
        _listener = before


def track(items: Iterable[T], total: int, desc: str) -> Iterator[T]:
    for i, x in enumerate(tqdm(items, total=total, desc=desc)):
        if _listener:
            _listener(min(1.0, i / max(1, total)))
        yield x
