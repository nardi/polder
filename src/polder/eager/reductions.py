from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np

import polder.operations.dispatch as dispatch
import polder.operations.reductions as operation_module
from polder.eager.groups import group_labels
from polder.eager.labels import Labels
from polder.eager.scatter import GroupOperation, accumulation_dtype, scatter_reduce
from polder.exceptions import UnlabeledAxisError
from polder.protocols.value_array import ValueNamespace
from polder.utils.axis import AxisArgument, normalize_axes, normalize_axis

if TYPE_CHECKING:
    from polder.eager.array import AnyEagerFrameLabeledArray

type Namespace = ValueNamespace[Any]
type GroupReduction = Callable[..., Any]


def _reduced_labels[ArrayT: AnyEagerFrameLabeledArray](
    array: ArrayT, values: Any, axes: tuple[int, ...], keepdims: bool
) -> ArrayT:
    """Create the result of a reduction over `axes`. A reduced axis is removed. With
    `keepdims`, it stays as an unlabeled axis."""
    labels = (
        tuple(None if i in axes else frame for i, frame in enumerate(array._labels))
        if keepdims
        else tuple(frame for i, frame in enumerate(array._labels) if i not in axes)
    )
    return type(array)(Labels.derive(labels, array._labels), values)


def _floating(xp: Namespace, values: Any) -> Any:
    """Return the values as floating point numbers, in the default type of the library
    when they are integers or booleans."""
    if xp.isdtype(values.dtype, ("real floating", "complex floating")):
        return values
    return xp.astype(values, cast(Any, xp).asarray(0.0).dtype)


def _counts(
    xp: Namespace, codes: np.ndarray, n_groups: int, axis: int, like: Any
) -> Any:
    """Return the number of entries of each group, with the shape and the data type of
    `like`, so that it broadcasts against the result of a reduction."""
    shape = (*(1,) * axis, n_groups, *(1,) * (len(like.shape) - axis - 1))
    counts = np.bincount(codes, minlength=n_groups).reshape(shape)
    return xp.asarray(counts, dtype=like.dtype)


def _group_sum(xp, values, axis, codes, n_groups, *, dtype=None):
    if dtype is not None:
        values = xp.astype(values, dtype)
    return scatter_reduce(xp, "sum", values, axis, codes, n_groups)


def _group_prod(xp, values, axis, codes, n_groups, *, dtype=None):
    if dtype is not None:
        values = xp.astype(values, dtype)
    return scatter_reduce(xp, "prod", values, axis, codes, n_groups)


def _group_min(xp, values, axis, codes, n_groups):
    return scatter_reduce(xp, "min", values, axis, codes, n_groups)


def _group_max(xp, values, axis, codes, n_groups):
    return scatter_reduce(xp, "max", values, axis, codes, n_groups)


def _group_mean(xp, values, axis, codes, n_groups):
    sums = scatter_reduce(xp, "sum", _floating(xp, values), axis, codes, n_groups)
    return xp.divide(sums, _counts(xp, codes, n_groups, axis, sums))


def _group_var(xp, values, axis, codes, n_groups, *, correction=0.0):
    values = _floating(xp, values)
    means = _group_mean(xp, values, axis, codes, n_groups)
    centered = xp.subtract(values, xp.take(means, xp.asarray(codes), axis=axis))
    sums = scatter_reduce(
        xp, "sum", xp.multiply(centered, centered), axis, codes, n_groups
    )
    counts = _counts(xp, codes, n_groups, axis, sums)
    return xp.divide(sums, xp.subtract(counts, correction))


def _group_std(xp, values, axis, codes, n_groups, *, correction=0.0):
    variances = _group_var(xp, values, axis, codes, n_groups, correction=correction)
    return xp.sqrt(variances)


def _group_all(xp, values, axis, codes, n_groups):
    integers = xp.astype(values, cast(Any, xp).int8)
    result = scatter_reduce(xp, "min", integers, axis, codes, n_groups)
    return xp.astype(result, cast(Any, xp).bool)


def _group_any(xp, values, axis, codes, n_groups):
    integers = xp.astype(values, cast(Any, xp).int8)
    result = scatter_reduce(xp, "max", integers, axis, codes, n_groups)
    return xp.astype(result, cast(Any, xp).bool)


def _group_count_nonzero(xp, values, axis, codes, n_groups):
    counts_dtype = accumulation_dtype(xp, cast(Any, xp).bool, "sum")
    nonzero = xp.astype(xp.not_equal(values, 0), counts_dtype)
    return scatter_reduce(xp, "sum", nonzero, axis, codes, n_groups)


def _generate_reduction(
    select: Callable[[Namespace], Callable[..., Any]], group_reduction: GroupReduction
):
    """Generate a reduction from the function of the array namespace and the function that
    reduces in groups."""

    def reduction[ArrayT: AnyEagerFrameLabeledArray](
        array: ArrayT,
        /,
        *,
        axis: AxisArgument = None,
        keepdims: bool = False,
        over: Mapping[int, Sequence[str]] | None = None,
        **arguments: Any,
    ) -> ArrayT:
        if over is not None:
            if axis is not None:
                raise ValueError("The arguments `axis` and `over` exclude each other.")
            if keepdims:
                raise ValueError("The argument `keepdims` cannot be used with `over`.")
            if len(over) != 1:
                raise ValueError(
                    f"The argument `over` accepts one axis, but it has {len(over)}."
                )
            ((over_axis, columns),) = over.items()
            over_axis = normalize_axis(over_axis, len(array._labels))
            frame = array._labels[over_axis]
            if frame is None:
                raise UnlabeledAxisError(
                    f"Cannot reduce over the labels of the unlabeled axis {over_axis}."
                )
            groups = group_labels(frame, list(columns))
            if groups.labels is None:
                # All columns are removed, so the axis is reduced as a whole.
                return reduction(array, axis=over_axis, **arguments)
            xp = array.array_namespace
            values = group_reduction(
                xp, array._values, over_axis, groups.codes, groups.n_groups, **arguments
            )
            labels = list(array._labels)
            labels[over_axis] = groups.labels
            # The groups are unique by construction.
            return type(array)(
                Labels.derive(labels, array._labels, unique_axes=[over_axis]), values
            )

        axes = normalize_axes(axis, len(array._labels))
        values = select(array.array_namespace)(
            array._values,
            axis=None if axis is None else axes,
            keepdims=keepdims,
            **arguments,
        )
        return _reduced_labels(array, values, axes, keepdims)

    return reduction


def _count_nonzero_function(xp: Namespace) -> Callable[..., Any]:
    def count(values: Any, **arguments: Any) -> Any:
        # The array API defines a sum of booleans for some libraries only, so the booleans
        # are converted to integers of the default type first.
        counts_dtype = accumulation_dtype(xp, cast(Any, xp).bool, "sum")
        return xp.sum(xp.astype(xp.not_equal(values, 0), counts_dtype), **arguments)

    return count


sum_ = _generate_reduction(lambda xp: xp.sum, _group_sum)
prod = _generate_reduction(lambda xp: xp.prod, _group_prod)
mean = _generate_reduction(lambda xp: xp.mean, _group_mean)
min_ = _generate_reduction(lambda xp: xp.min, _group_min)
max_ = _generate_reduction(lambda xp: xp.max, _group_max)
std = _generate_reduction(lambda xp: xp.std, _group_std)
var = _generate_reduction(lambda xp: xp.var, _group_var)
all_ = _generate_reduction(lambda xp: xp.all, _group_all)
any_ = _generate_reduction(lambda xp: xp.any, _group_any)
count_nonzero = _generate_reduction(_count_nonzero_function, _group_count_nonzero)


def _single_axis(array: AnyEagerFrameLabeledArray, axis: int | None) -> int:
    """Return the axis for a function that takes one axis. `None` selects the only axis of
    an array with one dimension."""
    ndim = len(array._labels)
    if axis is None:
        if ndim != 1:
            raise ValueError(
                "The argument `axis` is required for an array that does not have 1 "
                f"dimension, but this array has {ndim}."
            )
        return 0
    return normalize_axis(axis, ndim)


def _generate_position_reduction(select: Callable[[Namespace], Callable[..., Any]]):
    def reduction[ArrayT: AnyEagerFrameLabeledArray](
        array: ArrayT, /, *, axis: int | None = None, keepdims: bool = False
    ) -> ArrayT:
        axis = _single_axis(array, axis)
        values = select(array.array_namespace)(
            array._values, axis=axis, keepdims=keepdims
        )
        return _reduced_labels(array, values, (axis,), keepdims)

    return reduction


argmin = _generate_position_reduction(lambda xp: xp.argmin)
argmax = _generate_position_reduction(lambda xp: xp.argmax)


def _generate_cumulative(select: Callable[[Namespace], Callable[..., Any]]):
    def accumulate[ArrayT: AnyEagerFrameLabeledArray](
        array: ArrayT, /, *, axis: int | None = None, dtype: Any = None
    ) -> ArrayT:
        axis = _single_axis(array, axis)
        values = select(array.array_namespace)(array._values, axis=axis, dtype=dtype)
        return type(array)(array._labels, values)

    return accumulate


cumulative_sum = _generate_cumulative(lambda xp: xp.cumulative_sum)
cumulative_prod = _generate_cumulative(lambda xp: xp.cumulative_prod)


def register_operations(array_class: type) -> None:
    """Register the reductions for the eager array class."""
    for name in operation_module.__all__:
        implementation = globals()[name]
        dispatch.register(getattr(operation_module, name), array_class, implementation)


__all__ = ["GroupOperation"]
