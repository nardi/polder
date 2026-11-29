"""Helpers that connect polder to the typing of Narwhals frames."""

from __future__ import annotations

from typing import Any

import narwhals as nw


def as_lazy(frame: nw.DataFrame[Any] | nw.LazyFrame[Any]) -> nw.LazyFrame[Any]:
    """Return a lazy frame for a frame that is eager or lazy.

    A frame of a constrained type variable can be either kind, so the type checker
    cannot tell which type `frame.lazy()` returns. The signature of this function
    states that the result is lazy in both cases."""
    return frame.lazy()
