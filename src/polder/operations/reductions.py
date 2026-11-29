"""Reductions of frame-labeled arrays.

A reduction removes the axes that it combines, and it removes their labels. With
`keepdims=True`, a reduced axis stays as an unlabeled axis of size 1. With `over`, only the
listed label columns of an axis are combined, see the argument below."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from polder.operations.dispatch import dispatched
from polder.protocols.array import AnyFrameLabeledArray
from polder.utils.axis import AxisArgument

__all__ = [
    "sum_",
    "prod",
    "mean",
    "min_",
    "max_",
    "std",
    "var",
    "all_",
    "any_",
    "count_nonzero",
    "argmin",
    "argmax",
    "cumulative_sum",
    "cumulative_prod",
]


@dispatched
def sum_[ArrayT: AnyFrameLabeledArray](
    array: ArrayT,
    /,
    *,
    axis: AxisArgument = None,
    keepdims: bool = False,
    over: Mapping[int, Sequence[str]] | None = None,
    dtype: Any = None,
) -> ArrayT:
    """Sum the entries along one or more axes.

    Args:
        array: The array to reduce.
        axis: The axis or the axes to reduce. A negative axis counts from the last axis, and
            `None` reduces all axes. The arguments `axis` and `over` exclude each other.
        keepdims: Whether the reduced axes stay as unlabeled axes of size 1.
        over: A mapping from an axis to the label columns of that axis that the reduction
            combines. The entries with equal values in the other columns form a group, and
            the result has one row for each group, in the order of the first appearance of
            the group. This is equal to a `pivot` of the columns followed by a reduction, but
            it does not create the dense array. Only one axis is allowed.
        dtype: The data type of the result and of the accumulation. The default depends on the data type of the array, as in the array API.

    Returns:
        An array with the labels of the axes that are not reduced.

    Raises:
        ValueError: If both `axis` and `over` are given, or `over` has an unknown label
            column or more than one axis.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def prod[ArrayT: AnyFrameLabeledArray](
    array: ArrayT,
    /,
    *,
    axis: AxisArgument = None,
    keepdims: bool = False,
    over: Mapping[int, Sequence[str]] | None = None,
    dtype: Any = None,
) -> ArrayT:
    """Multiply the entries along one or more axes.

    Args:
        array: The array to reduce.
        axis: The axis or the axes to reduce. A negative axis counts from the last axis, and
            `None` reduces all axes. The arguments `axis` and `over` exclude each other.
        keepdims: Whether the reduced axes stay as unlabeled axes of size 1.
        over: A mapping from an axis to the label columns of that axis that the reduction
            combines. The entries with equal values in the other columns form a group, and
            the result has one row for each group, in the order of the first appearance of
            the group. This is equal to a `pivot` of the columns followed by a reduction, but
            it does not create the dense array. Only one axis is allowed.
        dtype: The data type of the result and of the accumulation. The default depends on the data type of the array, as in the array API.

    Returns:
        An array with the labels of the axes that are not reduced.

    Raises:
        ValueError: If both `axis` and `over` are given, or `over` has an unknown label
            column or more than one axis.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def mean[ArrayT: AnyFrameLabeledArray](
    array: ArrayT,
    /,
    *,
    axis: AxisArgument = None,
    keepdims: bool = False,
    over: Mapping[int, Sequence[str]] | None = None,
) -> ArrayT:
    """Return the mean of the entries along one or more axes.

    Args:
        array: The array to reduce.
        axis: The axis or the axes to reduce. A negative axis counts from the last axis, and
            `None` reduces all axes. The arguments `axis` and `over` exclude each other.
        keepdims: Whether the reduced axes stay as unlabeled axes of size 1.
        over: A mapping from an axis to the label columns of that axis that the reduction
            combines. The entries with equal values in the other columns form a group, and
            the result has one row for each group, in the order of the first appearance of
            the group. This is equal to a `pivot` of the columns followed by a reduction, but
            it does not create the dense array. Only one axis is allowed.

    Returns:
        An array with the labels of the axes that are not reduced.

    Raises:
        ValueError: If both `axis` and `over` are given, or `over` has an unknown label
            column or more than one axis.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def min_[ArrayT: AnyFrameLabeledArray](
    array: ArrayT,
    /,
    *,
    axis: AxisArgument = None,
    keepdims: bool = False,
    over: Mapping[int, Sequence[str]] | None = None,
) -> ArrayT:
    """Return the smallest entry along one or more axes.

    Args:
        array: The array to reduce.
        axis: The axis or the axes to reduce. A negative axis counts from the last axis, and
            `None` reduces all axes. The arguments `axis` and `over` exclude each other.
        keepdims: Whether the reduced axes stay as unlabeled axes of size 1.
        over: A mapping from an axis to the label columns of that axis that the reduction
            combines. The entries with equal values in the other columns form a group, and
            the result has one row for each group, in the order of the first appearance of
            the group. This is equal to a `pivot` of the columns followed by a reduction, but
            it does not create the dense array. Only one axis is allowed.

    Returns:
        An array with the labels of the axes that are not reduced.

    Raises:
        ValueError: If both `axis` and `over` are given, or `over` has an unknown label
            column or more than one axis.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def max_[ArrayT: AnyFrameLabeledArray](
    array: ArrayT,
    /,
    *,
    axis: AxisArgument = None,
    keepdims: bool = False,
    over: Mapping[int, Sequence[str]] | None = None,
) -> ArrayT:
    """Return the largest entry along one or more axes.

    Args:
        array: The array to reduce.
        axis: The axis or the axes to reduce. A negative axis counts from the last axis, and
            `None` reduces all axes. The arguments `axis` and `over` exclude each other.
        keepdims: Whether the reduced axes stay as unlabeled axes of size 1.
        over: A mapping from an axis to the label columns of that axis that the reduction
            combines. The entries with equal values in the other columns form a group, and
            the result has one row for each group, in the order of the first appearance of
            the group. This is equal to a `pivot` of the columns followed by a reduction, but
            it does not create the dense array. Only one axis is allowed.

    Returns:
        An array with the labels of the axes that are not reduced.

    Raises:
        ValueError: If both `axis` and `over` are given, or `over` has an unknown label
            column or more than one axis.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def std[ArrayT: AnyFrameLabeledArray](
    array: ArrayT,
    /,
    *,
    axis: AxisArgument = None,
    keepdims: bool = False,
    over: Mapping[int, Sequence[str]] | None = None,
    correction: float = 0.0,
) -> ArrayT:
    """Return the standard deviation of the entries along one or more axes.

    Args:
        array: The array to reduce.
        axis: The axis or the axes to reduce. A negative axis counts from the last axis, and
            `None` reduces all axes. The arguments `axis` and `over` exclude each other.
        keepdims: Whether the reduced axes stay as unlabeled axes of size 1.
        over: A mapping from an axis to the label columns of that axis that the reduction
            combines. The entries with equal values in the other columns form a group, and
            the result has one row for each group, in the order of the first appearance of
            the group. This is equal to a `pivot` of the columns followed by a reduction, but
            it does not create the dense array. Only one axis is allowed.
        correction: The difference between the number of entries and the divisor of the variance. The default 0 gives the standard deviation of the entries as a population.

    Returns:
        An array with the labels of the axes that are not reduced.

    Raises:
        ValueError: If both `axis` and `over` are given, or `over` has an unknown label
            column or more than one axis.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def var[ArrayT: AnyFrameLabeledArray](
    array: ArrayT,
    /,
    *,
    axis: AxisArgument = None,
    keepdims: bool = False,
    over: Mapping[int, Sequence[str]] | None = None,
    correction: float = 0.0,
) -> ArrayT:
    """Return the variance of the entries along one or more axes.

    Args:
        array: The array to reduce.
        axis: The axis or the axes to reduce. A negative axis counts from the last axis, and
            `None` reduces all axes. The arguments `axis` and `over` exclude each other.
        keepdims: Whether the reduced axes stay as unlabeled axes of size 1.
        over: A mapping from an axis to the label columns of that axis that the reduction
            combines. The entries with equal values in the other columns form a group, and
            the result has one row for each group, in the order of the first appearance of
            the group. This is equal to a `pivot` of the columns followed by a reduction, but
            it does not create the dense array. Only one axis is allowed.
        correction: The difference between the number of entries and the divisor of the variance. The default 0 gives the variance of the entries as a population.

    Returns:
        An array with the labels of the axes that are not reduced.

    Raises:
        ValueError: If both `axis` and `over` are given, or `over` has an unknown label
            column or more than one axis.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def all_[ArrayT: AnyFrameLabeledArray](
    array: ArrayT,
    /,
    *,
    axis: AxisArgument = None,
    keepdims: bool = False,
    over: Mapping[int, Sequence[str]] | None = None,
) -> ArrayT:
    """Test whether all entries along one or more axes are true.

    Args:
        array: The array to reduce.
        axis: The axis or the axes to reduce. A negative axis counts from the last axis, and
            `None` reduces all axes. The arguments `axis` and `over` exclude each other.
        keepdims: Whether the reduced axes stay as unlabeled axes of size 1.
        over: A mapping from an axis to the label columns of that axis that the reduction
            combines. The entries with equal values in the other columns form a group, and
            the result has one row for each group, in the order of the first appearance of
            the group. This is equal to a `pivot` of the columns followed by a reduction, but
            it does not create the dense array. Only one axis is allowed.

    Returns:
        An array with the labels of the axes that are not reduced.

    Raises:
        ValueError: If both `axis` and `over` are given, or `over` has an unknown label
            column or more than one axis.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def any_[ArrayT: AnyFrameLabeledArray](
    array: ArrayT,
    /,
    *,
    axis: AxisArgument = None,
    keepdims: bool = False,
    over: Mapping[int, Sequence[str]] | None = None,
) -> ArrayT:
    """Test whether any entry along one or more axes is true.

    Args:
        array: The array to reduce.
        axis: The axis or the axes to reduce. A negative axis counts from the last axis, and
            `None` reduces all axes. The arguments `axis` and `over` exclude each other.
        keepdims: Whether the reduced axes stay as unlabeled axes of size 1.
        over: A mapping from an axis to the label columns of that axis that the reduction
            combines. The entries with equal values in the other columns form a group, and
            the result has one row for each group, in the order of the first appearance of
            the group. This is equal to a `pivot` of the columns followed by a reduction, but
            it does not create the dense array. Only one axis is allowed.

    Returns:
        An array with the labels of the axes that are not reduced.

    Raises:
        ValueError: If both `axis` and `over` are given, or `over` has an unknown label
            column or more than one axis.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def count_nonzero[ArrayT: AnyFrameLabeledArray](
    array: ArrayT,
    /,
    *,
    axis: AxisArgument = None,
    keepdims: bool = False,
    over: Mapping[int, Sequence[str]] | None = None,
) -> ArrayT:
    """Count the entries that are not zero along one or more axes.

    Args:
        array: The array to reduce.
        axis: The axis or the axes to reduce. A negative axis counts from the last axis, and
            `None` reduces all axes. The arguments `axis` and `over` exclude each other.
        keepdims: Whether the reduced axes stay as unlabeled axes of size 1.
        over: A mapping from an axis to the label columns of that axis that the reduction
            combines. The entries with equal values in the other columns form a group, and
            the result has one row for each group, in the order of the first appearance of
            the group. This is equal to a `pivot` of the columns followed by a reduction, but
            it does not create the dense array. Only one axis is allowed.

    Returns:
        An array with the labels of the axes that are not reduced.

    Raises:
        ValueError: If both `axis` and `over` are given, or `over` has an unknown label
            column or more than one axis.
        NotImplementedError: If the implementation of the array has no function.
    """
    raise NotImplementedError


@dispatched
def argmin[ArrayT: AnyFrameLabeledArray](
    array: ArrayT, /, *, axis: int | None = None, keepdims: bool = False
) -> ArrayT:
    """Return the position of the smallest entry along an axis.

    The result has the integer positions in the stored order of the labels of the axis, as
    in the array API. A position is only valid for the label order of this array. Equal
    entries give the first position. To get the label row of a position, call
    `array.labels(axis)` outside of `jax.jit`.

    Args:
        array: The array to search.
        axis: The axis to search. It can be `None` for an array with one dimension.
        keepdims: Whether the reduced axis stays as an unlabeled axis of size 1.

    Returns:
        An array of integer positions with the labels of the axes that are not reduced.
    """
    raise NotImplementedError


@dispatched
def argmax[ArrayT: AnyFrameLabeledArray](
    array: ArrayT, /, *, axis: int | None = None, keepdims: bool = False
) -> ArrayT:
    """Return the position of the largest entry along an axis.

    The result has the integer positions in the stored order of the labels of the axis, as
    in the array API. A position is only valid for the label order of this array. Equal
    entries give the first position. To get the label row of a position, call
    `array.labels(axis)` outside of `jax.jit`.

    Args:
        array: The array to search.
        axis: The axis to search. It can be `None` for an array with one dimension.
        keepdims: Whether the reduced axis stays as an unlabeled axis of size 1.

    Returns:
        An array of integer positions with the labels of the axes that are not reduced.
    """
    raise NotImplementedError


@dispatched
def cumulative_sum[ArrayT: AnyFrameLabeledArray](
    array: ArrayT, /, *, axis: int | None = None, dtype: Any = None
) -> ArrayT:
    """Return the cumulative sums of the entries along an axis.

    The labels do not change. The accumulation follows the stored order of the label rows
    of the axis. Call `sort_by_labels` first when the order must follow the labels.

    Args:
        array: The array to accumulate.
        axis: The axis to accumulate along. It can be `None` for an array with one
            dimension.
        dtype: The data type of the result and of the accumulation.

    Returns:
        An array with the labels of the argument.
    """
    raise NotImplementedError


@dispatched
def cumulative_prod[ArrayT: AnyFrameLabeledArray](
    array: ArrayT, /, *, axis: int | None = None, dtype: Any = None
) -> ArrayT:
    """Return the cumulative products of the entries along an axis.

    The labels do not change. The accumulation follows the stored order of the label rows
    of the axis. Call `sort_by_labels` first when the order must follow the labels.

    Args:
        array: The array to accumulate.
        axis: The axis to accumulate along. It can be `None` for an array with one
            dimension.
        dtype: The data type of the result and of the accumulation.

    Returns:
        An array with the labels of the argument.
    """
    raise NotImplementedError
