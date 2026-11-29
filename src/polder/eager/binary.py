from __future__ import annotations

import operator
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from polder.config import auto_align
from polder.eager.align import align
from polder.eager.labels import Labels, labels_are_equal
from polder.eager.value_array import array_equal, index_axis
from polder.protocols.value_array import Scalar

if TYPE_CHECKING:
    from polder.eager.array import AnyEagerFrameLabeledArray

__all__ = [
    "equals",
    "add",
    "sub",
    "mul",
    "truediv",
    "floordiv",
    "mod",
    "pow",
    "and_",
    "or_",
    "xor",
    "lshift",
    "rshift",
    "lt",
    "le",
    "gt",
    "ge",
    "eq",
    "ne",
]


def equals[ArrayT: AnyEagerFrameLabeledArray](a: ArrayT, b: ArrayT) -> bool:
    if type(a) is not type(b):
        return False

    labels_equal = all(
        labels_are_equal(l1, l2) if l1 is not None and l2 is not None else l1 is l2
        for l1, l2 in zip(a._labels, b._labels, strict=True)
    )
    return labels_equal and array_equal(a._values, b._values, equal_nan=True)


def _is_scalar(operand: object) -> bool:
    """Whether an operand is a Python scalar or a NumPy scalar of any type."""
    return isinstance(operand, (*Scalar.__args__, np.number, np.bool_))


def _generate_binop(op: Callable[[Any, Any], Any]):
    def _perform_binop[ArrayT: AnyEagerFrameLabeledArray](
        left: ArrayT | Scalar,
        right: ArrayT | Scalar,
        /,
    ) -> ArrayT:
        from polder.eager.array import EagerFrameLabeledArray

        if isinstance(left, EagerFrameLabeledArray) and isinstance(
            right, EagerFrameLabeledArray
        ):
            # Use the auto_align setting to determine whether to perform alignment or
            # just check it.
            left_array, right_array = align(left, right, check_only=not auto_align())
            labels = _combined_labels(left_array, right_array)
            values = op(left_array._values, right_array._values)
            return type(left_array)(labels, values)

        # A scalar is passed to the operator as it is. The array library then applies its
        # own promotion rules, in which the scalar takes the data type of the array.
        if isinstance(left, EagerFrameLabeledArray) and _is_scalar(right):
            return type(left)(left._labels, op(left._values, right))
        if isinstance(right, EagerFrameLabeledArray) and _is_scalar(left):
            return type(right)(right._labels, op(left, right._values))

        # Python then tries the reflected method of the other operand.
        return NotImplemented

    return _perform_binop


def _combined_labels(
    left: AnyEagerFrameLabeledArray, right: AnyEagerFrameLabeledArray
) -> Labels[Any]:
    """Return the labels of the result of an operation on two aligned arrays.

    An unlabeled axis takes the labels of the other array. The container of the labels
    of an operand is returned when it already has the right frames, so that the frame
    objects and the container stay the same objects."""
    frames = tuple(
        l1 if l1 is not None else l2
        for l1, l2 in zip(left._labels, right._labels, strict=True)
    )
    for operand in (left, right):
        if all(a is b for a, b in zip(frames, operand._labels, strict=True)):
            return operand._labels
    return Labels(frames)


def matmul[ArrayT: AnyEagerFrameLabeledArray](left: ArrayT, right: ArrayT) -> ArrayT:
    """Matrix multiplication of two labeled arrays.

    The shapes follow the array API. The last axis of `left` is aligned with the second to
    last axis of `right`, or with its only axis when `right` is a vector. The stack axes
    in front of the matrix axes are aligned and broadcast as in a binary operation. The
    result has the stack labels, the labels of the second to last axis of `left` and the
    labels of the last axis of `right`. The axis of a vector is removed from the result.
    """
    from polder.eager.array import EagerFrameLabeledArray

    if not (
        isinstance(left, EagerFrameLabeledArray)
        and isinstance(right, EagerFrameLabeledArray)
    ):
        return NotImplemented

    left_ndim, right_ndim = len(left._labels), len(right._labels)
    if left_ndim == 0 or right_ndim == 0:
        raise ValueError(
            "Matrix multiplication needs arrays with at least 1 dimension."
        )

    # A vector is a matrix with an extra axis of size 1, which is removed afterwards.
    left_matrix = left[None, :] if left_ndim == 1 else left
    right_matrix = right[:, None] if right_ndim == 1 else right
    n_left, n_right = len(left_matrix._labels), len(right_matrix._labels)

    # Align the contracted axes, and the stack axes in front of the matrix axes, which are
    # matched from the last one backwards.
    contracted_axes = (n_left - 1, n_right - 2)
    stack_axes = tuple(
        (n_left - 2 - i, n_right - 2 - i) for i in range(1, min(n_left, n_right) - 1)
    )
    aligned_left, aligned_right = align(
        left_matrix, right_matrix, axes=(contracted_axes, *stack_axes)
    )

    xp = aligned_left.array_namespace
    values = xp.matmul(aligned_left._values, aligned_right._values)

    # The stack axes of the shorter array are padded with unlabeled axes in front, so that
    # the labels of both arrays can be combined.
    left_stack = list(aligned_left._labels[:-2])
    right_stack = list(aligned_right._labels[:-2])
    n_stack = max(len(left_stack), len(right_stack))
    left_stack = [None] * (n_stack - len(left_stack)) + left_stack
    right_stack = [None] * (n_stack - len(right_stack)) + right_stack
    labels: list[Any] = [
        l1 if l1 is not None else l2 for l1, l2 in zip(left_stack, right_stack)
    ]
    labels += [aligned_left._labels[-2], aligned_right._labels[-1]]

    # Remove the axes that were added to the vectors.
    if right_ndim == 1:
        values = index_axis(xp, values, len(labels) - 1, 0)
        labels.pop()
    if left_ndim == 1:
        values = index_axis(xp, values, n_stack, 0)
        labels.pop(n_stack)

    return type(aligned_left).from_values_and_labels(values, labels)


# Arithmetic operators
add = _generate_binop(operator.add)
sub = _generate_binop(operator.sub)
mul = _generate_binop(operator.mul)
truediv = _generate_binop(operator.truediv)
floordiv = _generate_binop(operator.floordiv)
mod = _generate_binop(operator.mod)
pow = _generate_binop(operator.pow)

# Bitwise operators
and_ = _generate_binop(operator.and_)
or_ = _generate_binop(operator.or_)
xor = _generate_binop(operator.xor)
lshift = _generate_binop(operator.lshift)
rshift = _generate_binop(operator.rshift)

# Comparison operators
lt = _generate_binop(operator.lt)
le = _generate_binop(operator.le)
gt = _generate_binop(operator.gt)
ge = _generate_binop(operator.ge)
eq = _generate_binop(operator.eq)
ne = _generate_binop(operator.ne)
