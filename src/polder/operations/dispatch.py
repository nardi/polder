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

    def missing(*args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(
            f"`{name}` is not implemented for "
            f"{', '.join(type(argument).__name__ for argument in args)}."
        )

    default = singledispatch(missing)

    @functools.wraps(stub)
    def operation(*args: Any, **kwargs: Any) -> Any:
        # The first argument is not always an array. A function can start with a scalar or a
        # function, so the operation dispatches on the first argument that has a
        # registered implementation.
        for argument in args:
            implementation = default.dispatch(type(argument))
            if implementation is not missing:
                return implementation(*args, **kwargs)
        return missing(*args, **kwargs)

    # The registry is stored on the function, for `register`.
    setattr(operation, "_dispatch", default)
    return cast(Operation, operation)


def register(
    operation: Callable[..., Any], array_class: type, implementation: Callable[..., Any]
) -> None:
    """Register the implementation of an operation for an array class."""
    getattr(operation, "_dispatch").register(array_class, implementation)


def function_form(
    name: str, operator_function: Callable[..., Any]
) -> Callable[..., Any]:
    """Return the function form of an operator function.

    An operator function returns `NotImplemented` for an operand of another type, so that
    Python can try the reflected method of the other operand. A function has no other
    operand to try, so the function form raises a `TypeError` instead."""

    def function(*operands: Any) -> Any:
        result = operator_function(*operands)
        if result is NotImplemented:
            raise TypeError(
                f"Unsupported operand types for `{name.removesuffix('_')}`: "
                f"{', '.join(type(operand).__name__ for operand in operands)}."
            )
        return result

    return function
