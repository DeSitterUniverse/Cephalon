"""Request-scoped retention policy, propagated to asyncio worker threads."""

from contextlib import contextmanager
from contextvars import ContextVar

_private = ContextVar("private_session", default=False)


def private() -> bool:
    return _private.get()


@contextmanager
def retention(private_session: bool):
    token = _private.set(private_session)
    try:
        yield
    finally:
        _private.reset(token)
