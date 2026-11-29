"""Conditions that depend on data and are checked when the array is computed.

A lazy operation cannot raise an error for a condition that depends on data, such as labels
that do not match. It adds a check to the array instead. A check is a lazy frame with one
row and the columns `kind`, `message` and `passed`. The methods that compute the array
evaluate the checks of the array and raise the first message of a check that failed."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import narwhals as nw

from polder.exceptions import DuplicateLabelError, LabelAlignmentError
from polder.lazy.frames import as_lazy

type CheckKind = Literal["alignment", "duplicate", "value", "index", "equality"]

_ERRORS: dict[str, type[Exception]] = {
    "alignment": LabelAlignmentError,
    "duplicate": DuplicateLabelError,
    "value": ValueError,
    "index": IndexError,
}


def deferred_check(
    frame: nw.DataFrame[Any] | nw.LazyFrame[Any],
    passed: nw.Expr,
    message: str,
    kind: CheckKind = "alignment",
) -> nw.LazyFrame[Any]:
    """Create a check from a frame and an aggregation expression.

    The expression must give one boolean, which is `True` when the condition holds."""
    return as_lazy(frame).select(
        nw.lit(kind).alias("kind"),
        nw.lit(message).alias("message"),
        passed.alias("passed"),
    )


def failed_checks(
    checks: Sequence[nw.DataFrame[Any] | nw.LazyFrame[Any]],
) -> list[tuple[str, str]]:
    """Evaluate the checks in one query and return the kind and the message of each check
    that failed."""
    if not checks:
        return []
    combined = nw.concat([as_lazy(check) for check in checks])
    failed = combined.filter(~nw.col("passed")).collect()
    return list(zip(failed["kind"].to_list(), failed["message"].to_list(), strict=True))


def raise_failed_checks(
    checks: Sequence[nw.DataFrame[Any] | nw.LazyFrame[Any]],
) -> None:
    """Evaluate the checks in one query and raise the error of the first check that failed.

    Raises:
        LabelAlignmentError: If an alignment check failed.
        DuplicateLabelError: If a check for repeated label rows failed.
        IndexError: If an index is outside of its axis.
        ValueError: If another check failed.
    """
    failed = failed_checks(checks)
    if failed:
        kind, message = failed[0]
        raise _ERRORS[kind](message)


def merge_checks[FrameT: nw.DataFrame[Any] | nw.LazyFrame[Any]](
    *check_groups: Sequence[FrameT],
) -> tuple[FrameT, ...]:
    """Combine groups of checks in order, and keep each check object one time.

    Operands of an operation can share checks, and a repeated check would be evaluated
    again."""
    seen: set[int] = set()
    merged: list[FrameT] = []
    for group in check_groups:
        for check in group:
            if id(check) not in seen:
                seen.add(id(check))
                merged.append(check)
    return tuple(merged)
