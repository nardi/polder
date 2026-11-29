"""The limit on the length of a chunk."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

_override: int | None = None


def min_chunk_length(namespace: Any) -> int:
    """The smallest mean number of values in a chunk, for the buffers of a namespace.

    An operation that returns an array with shorter chunks merges the chunks into one
    chunk. The cost of a chunk is one Python call to the namespace. A call costs about as
    much as 8 192 values for NumPy, and as much as 50 000 to 130 000 values for JAX
    without `jax.jit`. The limit for JAX is therefore larger."""
    if _override is not None:
        return _override
    return 2**20 if "jax" in getattr(namespace, "__name__", "") else 8192


@contextmanager
def override_min_chunk_length(length: int | None) -> Generator[None]:
    """Use one limit for all namespaces in a `with` block. The tests use a limit of 0, so
    that small arrays keep their chunks. The limit `None` restores the defaults."""
    global _override
    previous, _override = _override, length
    try:
        yield
    finally:
        _override = previous
