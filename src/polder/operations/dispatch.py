"""Dispatch of an operation on the class of its first array argument.

An operation is a function in `polder.operations` that has the types of its signature and
no body. The decorator `dispatched` replaces the body by a `functools.singledispatch`
function. An implementation registers its own function for its array class, so that the
modules of the operations do not import the implementations."""

from __future__ import annotations

import functools
from collections.abc import Callable
from functools import singledispatch
from typing import Any, cast


def dispatched[Operation: Callable[..., Any]](stub: Operation) -> Operation:
    """Make a function with the signature of `stub` that dispatches on the class of its
    first argument.

    The result has the type of `stub`. The `cast` states this, because `singledispatch`
    cannot express the type variables of the signature."""
    name = getattr(stub, "__name__", "operation").removesuffix("_")

    @singledispatch
    def default(array: Any, /, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(
            f"`{name}` is not implemented for {type(array).__name__}."
        )

    @functools.wraps(stub)
    def operation(array: Any, /, *args: Any, **kwargs: Any) -> Any:
        return default(array, *args, **kwargs)

    # The registry is stored on the function, for `register`.
    setattr(operation, "_dispatch", default)
    return cast(Operation, operation)


def register(
    operation: Callable[..., Any], array_class: type, implementation: Callable[..., Any]
) -> None:
    """Register the implementation of an operation for an array class."""
    getattr(operation, "_dispatch").register(array_class, implementation)
