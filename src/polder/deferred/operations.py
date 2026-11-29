"""The operations of the deferred implementation.

An operation that keeps the entries of its operands in place records a node in the graph
and changes the axis frames, without a computation. These are the elementwise functions,
the reductions and the changes of the order of the axes. Any other operation computes its
operands, calls the eager implementation and wraps the result in a deferred array."""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import narwhals as nw

import polder.operations as operations_package
import polder.operations.align as align_operation
import polder.operations.axes as axes_operations
import polder.operations.binary as binary_operations
import polder.operations.data_types as data_type_operations
import polder.operations.dispatch as dispatch
import polder.operations.like as like_operations
import polder.operations.reductions as reduction_operations
import polder.operations.unary as unary_operations
from polder.config import auto_align
from polder.deferred.graph import (
    Apply,
    Constant,
    Node,
    new_position_name,
    rename_positions,
)
from polder.eager.array import EagerFrameLabeledArray
from polder.exceptions import LabelAlignmentError
from polder.lazy.array import LazyFrameLabeledArray
from polder.lazy.checks import deferred_check, merge_checks
from polder.utils.axis import moveaxis_permutation, normalize_axes, normalize_axis

if TYPE_CHECKING:
    from polder.deferred.array import Axis, DeferredFrameLabeledArray

_ELEMENTWISE_BINARY = (
    "add subtract multiply divide floor_divide remainder pow_ bitwise_and bitwise_or "
    "bitwise_xor bitwise_left_shift bitwise_right_shift less less_equal greater "
    "greater_equal equal not_equal atan2 hypot copysign logaddexp maximum minimum "
    "nextafter logical_and logical_or logical_xor"
).split()
_OTHER_ELEMENTWISE = [
    (binary_operations, "where"),
    (binary_operations, "clip"),
    (data_type_operations, "astype"),
    (like_operations, "zeros_like"),
    (like_operations, "ones_like"),
    (like_operations, "empty_like"),
    (like_operations, "full_like"),
]
_REDUCTIONS = (
    "sum_ prod mean min_ max_ std var all_ any_ count_nonzero argmin argmax"
).split()


def _deferred_class() -> type[DeferredFrameLabeledArray]:
    from polder.deferred.array import DeferredFrameLabeledArray

    return DeferredFrameLabeledArray


def _flatten(arguments: Any) -> list[Any]:
    """The arguments of an operation, with the entries of lists and tuples."""
    flat: list[Any] = []
    for argument in arguments:
        if isinstance(argument, (list, tuple)):
            flat.extend(_flatten(argument))
        else:
            flat.append(argument)
    return flat


# Fallback ------------------------------------------------------------------------


def _to_eager(value: Any) -> Any:
    """Compute each deferred array in a value, and keep other values."""
    if isinstance(value, _deferred_class()):
        return value.compute()
    if isinstance(value, (list, tuple)):
        return type(value)(_to_eager(entry) for entry in value)
    return value


def _to_deferred(value: Any, lazy_backend: Any) -> Any:
    """Wrap each eager array in a value as a deferred array."""
    if isinstance(value, EagerFrameLabeledArray):
        return _deferred_class().from_eager(value, lazy_backend)
    if isinstance(value, (list, tuple)):
        return type(value)(_to_deferred(entry, lazy_backend) for entry in value)
    return value


def _fallback(operation: Callable[..., Any]) -> Callable[..., Any]:
    """Return an implementation that computes the operands and calls the eager
    implementation of the operation."""

    def implementation(*args: Any, **kwargs: Any) -> Any:
        template = next(
            entry
            for entry in _flatten([*args, *kwargs.values()])
            if isinstance(entry, _deferred_class())
        )
        result = operation(
            *[_to_eager(argument) for argument in args],
            **{key: _to_eager(value) for key, value in kwargs.items()},
        )
        return _to_deferred(result, template._lazy_backend)

    return implementation


# Alignment -----------------------------------------------------------------------


def _frame_owners(arrays: list[Axis]) -> dict[str, Any]:
    """The frame of each position column in a list of axes."""
    return {name: axis.frame for axis in arrays for name in axis.positions}


def _align_axes(
    left: DeferredFrameLabeledArray, right: DeferredFrameLabeledArray
) -> tuple[list[Axis], list[Axis], list[Any], Node] | None:
    """Join the axis frames of two arrays.

    Returns the axes, the closed axes and the checks of the combination, and the graph of
    `right` with renamed position columns. The result is `None` when the arrays have axes
    that cannot be joined without a computation: different numbers of axes, a labeled and
    an unlabeled axis, or an axis without label columns.

    Raises:
        LabelAlignmentError: If the frames of an axis have different label columns.
    """
    from polder.deferred.array import Axis

    if left.ndim != right.ndim:
        return None
    for left_axis, right_axis in zip(left._axes, right._axes, strict=True):
        if (left_axis.frame is None) != (right_axis.frame is None):
            return None
        if left_axis.frame is not None and not left_axis.columns:
            return None
    for number, (left_axis, right_axis) in enumerate(
        zip(left._axes, right._axes, strict=True)
    ):
        if left_axis.frame is not None and set(left_axis.columns) != set(
            right_axis.columns
        ):
            raise LabelAlignmentError(
                f"Cannot align arrays, because axis {number} has different label "
                f"columns: {list(left_axis.columns)} and {list(right_axis.columns)}."
            )

    # A position column that both arrays have in different frames gets a new name in the
    # frames of `right`, so that the frames can be joined.
    owners = _frame_owners([*left._axes, *left._closed])
    names: dict[str, str] = {}
    for axis in [*right._axes, *right._closed]:
        for name in axis.positions:
            if name in owners and owners[name] is not axis.frame:
                names[name] = new_position_name()

    def renamed(axis: Axis) -> Axis:
        if not any(name in names for name in axis.positions):
            return axis
        frame_names = {name: names[name] for name in axis.positions if name in names}
        frame = axis.frame.rename(frame_names) if axis.frame is not None else None
        return Axis(
            frame,
            axis.columns,
            tuple(frame_names.get(name, name) for name in axis.positions),
            axis.unique,
        )

    right_axes = [renamed(axis) for axis in right._axes]
    right_closed = [renamed(axis) for axis in right._closed]
    checks: list[Any] = []
    axes: list[Axis] = []
    for number, (left_axis, right_axis) in enumerate(
        zip(left._axes, right_axes, strict=True)
    ):
        if left_axis.frame is None or left_axis.frame is right_axis.frame:
            axes.append(left_axis)
            continue
        axes.append(_join(left_axis, right_axis, number, checks))
    closed = list(left._closed)
    for axis in right_closed:
        if all(axis.frame is not kept.frame for kept in closed):
            closed.append(axis)
    return axes, closed, checks, rename_positions(right._node, names)


def _join(left: Axis, right: Axis, number: int, checks: list[Any]) -> Axis:
    """Join the frames of one axis and add the checks of the join to `checks`."""
    from polder.deferred.array import Axis

    columns = list(left.columns)
    left_frame, right_frame = left.frame, right.frame
    assert left_frame is not None and right_frame is not None
    if not left.unique:
        checks.append(_unique_check(left_frame, columns, number))
    if not right.unique:
        checks.append(_unique_check(right_frame, columns, number))
    counts = left_frame.select(nw.len().alias("__left_rows")).join(
        right_frame.select(nw.len().alias("__right_rows")), how="cross"
    )
    checks.append(
        deferred_check(
            counts,
            (nw.col("__left_rows") == nw.col("__right_rows")).all(),
            "Cannot align arrays with label frames that have a different number of "
            f"rows, on axis {number}.",
        )
    )
    joined = left_frame.join(
        right_frame.select(*columns, *right.positions), on=columns, how="left"
    )
    checks.append(
        deferred_check(
            joined,
            (~nw.col(right.positions[0]).is_null()).all(),
            f"Cannot align arrays with differing labels, on axis {number}.",
        )
    )
    return Axis(joined, left.columns, (*left.positions, *right.positions), True)


def _unique_check(frame: Any, columns: list[str], number: int) -> Any:
    """A check that the rows of the label columns of a frame are unique."""
    counted = frame.group_by(*columns).agg(nw.len().alias("__count"))
    return deferred_check(
        counted,
        (nw.col("__count") == 1).all(),
        f"The labels of axis {number} have a repeated row, but the rows must be unique.",
        "duplicate",
    )


# Elementwise operations ----------------------------------------------------------


def _elementwise(
    operation: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]
) -> Any:
    """Record an elementwise operation.

    The array operands are joined on their label columns. The arrays must have the same
    number of axes and the same label columns on each axis. Other cases, and the case that
    `auto_align` is off, use the eager implementation."""
    fallback = _fallback(operation)
    operands = [*args, *kwargs.values()]
    deferred_class = _deferred_class()
    arrays = [entry for entry in operands if isinstance(entry, deferred_class)]
    if any(
        isinstance(entry, (EagerFrameLabeledArray, LazyFrameLabeledArray))
        for entry in operands
    ):
        return fallback(*args, **kwargs)
    if not auto_align() and len(arrays) > 1:
        return fallback(*args, **kwargs)

    base = arrays[0]
    axes, closed, checks = list(base._axes), list(base._closed), list(base._checks)
    nodes: dict[int, Node] = {id(base): base._node}
    state = base
    for other in arrays[1:]:
        if id(other) in nodes:
            continue
        if other is base:
            continue
        aligned = _align_axes(
            state.derive(_axes=tuple(axes), _closed=tuple(closed)), other
        )
        if aligned is None:
            return fallback(*args, **kwargs)
        axes, closed, new_checks, node = aligned
        checks = list(merge_checks(checks, list(other._checks), new_checks))
        nodes[id(other)] = node

    def node_of(entry: Any) -> Node:
        return (
            nodes[id(entry)] if isinstance(entry, deferred_class) else Constant(entry)
        )

    node = Apply(
        operation,
        tuple(node_of(entry) for entry in args),
        tuple((key, node_of(value)) for key, value in kwargs.items()),
    )
    return base.derive(
        _axes=tuple(axes),
        _node=node,
        _closed=tuple(closed),
        _checks=tuple(checks),
    )


def _elementwise_implementation(operation: Callable[..., Any]) -> Callable[..., Any]:
    def implementation(*args: Any, **kwargs: Any) -> Any:
        return _elementwise(operation, args, kwargs)

    return implementation


# Reductions ----------------------------------------------------------------------


def _reduction(operation: Callable[..., Any]) -> Callable[..., Any]:
    """Return the implementation of a reduction. The frames of the reduced axes move to
    the closed axes, because the graph still gathers the values of these axes."""
    fallback = _fallback(operation)

    def implementation(
        array: Any,
        /,
        *,
        axis: Any = None,
        keepdims: bool = False,
        over: Any = None,
        **kwargs: Any,
    ) -> Any:
        if over:
            return fallback(array, axis=axis, keepdims=keepdims, over=over, **kwargs)
        from polder.deferred.array import Axis

        reduced = normalize_axes(axis, array.ndim)
        closed = list(array._closed)
        for number in reduced:
            frame = array._axes[number]
            if frame.frame is not None:
                closed.append(frame)
        if keepdims:
            axes = tuple(
                Axis(None, (), ()) if number in reduced else frame
                for number, frame in enumerate(array._axes)
            )
        else:
            axes = tuple(
                frame
                for number, frame in enumerate(array._axes)
                if number not in reduced
            )
        keywords = {"axis": axis, "keepdims": keepdims, **kwargs}
        node = Apply(
            operation,
            (array._node,),
            tuple((key, Constant(value)) for key, value in keywords.items()),
        )
        return array.derive(_axes=axes, _node=node, _closed=tuple(closed))

    return implementation


# Axes ----------------------------------------------------------------------------


def _permuted(array: Any, permutation: tuple[int, ...]) -> Any:
    node = Apply(axes_operations.permute_dims, (array._node, Constant(permutation)))
    return array.derive(
        _axes=tuple(array._axes[number] for number in permutation), _node=node
    )


def _permute_dims(array: Any, /, axes: tuple[int, ...]) -> Any:
    permutation = tuple(normalize_axis(number, array.ndim) for number in axes)
    if sorted(permutation) != list(range(array.ndim)):
        return _fallback(axes_operations.permute_dims)(array, axes)
    return _permuted(array, permutation)


def _moveaxis(array: Any, source: Any, destination: Any, /) -> Any:
    return _permuted(array, moveaxis_permutation(source, destination, array.ndim))


def _matrix_transpose(array: Any, /) -> Any:
    if array.ndim < 2:
        return _fallback(axes_operations.matrix_transpose)(array)
    permutation = (*range(array.ndim - 2), array.ndim - 1, array.ndim - 2)
    return _permuted(array, permutation)


# Registration --------------------------------------------------------------------


def _register(operation: Any, array_class: type, implementation: Any) -> None:
    """Register an implementation for an operation that uses either kind of dispatch."""
    if hasattr(operation, "_dispatch"):
        dispatch.register(operation, array_class, implementation)
    else:
        operation.register(array_class, implementation)


def register_operations(array_class: type) -> None:
    """Register the operations for the deferred array class."""
    native: dict[int, Any] = {}

    def register_native(operation: Any, implementation: Any) -> None:
        native[id(operation)] = operation
        _register(operation, array_class, implementation)

    for name in unary_operations.__all__:
        operation = getattr(unary_operations, name)
        register_native(operation, _elementwise_implementation(operation))
    for name in _ELEMENTWISE_BINARY:
        operation = getattr(binary_operations, name)
        register_native(operation, _elementwise_implementation(operation))
    for module, name in _OTHER_ELEMENTWISE:
        operation = getattr(module, name)
        register_native(operation, _elementwise_implementation(operation))
    for name in _REDUCTIONS:
        operation = getattr(reduction_operations, name)
        register_native(operation, _reduction(operation))
    register_native(axes_operations.permute_dims, _permute_dims)
    register_native(axes_operations.moveaxis, _moveaxis)
    register_native(axes_operations.matrix_transpose, _matrix_transpose)

    # All other operations compute their operands.
    for module_info in pkgutil.iter_modules(operations_package.__path__):
        module = importlib.import_module(f"polder.operations.{module_info.name}")
        for name, operation in vars(module).items():
            if name.startswith("_") or id(operation) in native:
                continue
            if hasattr(operation, "_dispatch") or (
                callable(operation)
                and hasattr(operation, "register")
                and hasattr(operation, "dispatch")
            ):
                _register(operation, array_class, _fallback(operation))
    align_operation.register(array_class, _fallback(align_operation.align))
