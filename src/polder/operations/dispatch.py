"""Dispatch of an operation on the class of its first array argument.

An operation is a function in `polder.operations` that has the types of its signature and
no body. The decorator `dispatched` replaces the body by a `functools.singledispatch`
function. An implementation registers its own function for its array class, so that the
modules of the operations do not import the implementations."""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator
from functools import singledispatch
from typing import Any, cast


def _candidates(args: tuple[Any, ...]) -> Iterator[Any]:
    """Yield the arguments that can decide the implementation of an operation, in order.

    A function such as `concat` has a list of arrays as its first argument, so the entries
    of a list or a tuple are candidates as well."""
    for argument in args:
        yield argument
        if isinstance(argument, (list, tuple)):
            yield from argument


def _describe(argument: Any) -> str:
    """Return the type of an argument for an error message. The message names the types
    of the entries of a list or a tuple."""
    if isinstance(argument, (list, tuple)):
        entry_types = sorted({type(entry).__name__ for entry in argument})
        return f"{type(argument).__name__}[{', '.join(entry_types)}]"
    return type(argument).__name__


def dispatched[Operation: Callable[..., Any]](stub: Operation) -> Operation:
    """Make a function with the signature of `stub` that dispatches on the class of its
    first argument.

    The result has the type of `stub`. The `cast` states this, because `singledispatch`
    cannot express the type variables of the signature."""
    name = getattr(stub, "__name__", "operation").removesuffix("_")

    def missing(*args: Any, **kwargs: Any) -> Any:
        if not args or (isinstance(args[0], (list, tuple)) and not args[0]):
            raise ValueError(f"`{name}` needs at least one array.")
        raise NotImplementedError(
            f"`{name}` is not implemented for "
            f"{', '.join(_describe(argument) for argument in args)}."
        )

    default = singledispatch(missing)

    @functools.wraps(stub)
    def operation(*args: Any, **kwargs: Any) -> Any:
        # The first argument is not always an array. A function can start with a scalar or a
        # function, so the operation dispatches on the first argument that has a
        # registered implementation.
        for argument in _candidates(args):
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
