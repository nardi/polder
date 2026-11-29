from __future__ import annotations

import operator
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import polder.operations.binary as operation_module
import polder.operations.dispatch as dispatch
from polder.eager.align import align, align_operands
from polder.eager.labels import labels_are_equal
from polder.eager.value_array import array_equal, index_axis
from polder.protocols.value_array import Scalar, ValueNamespace
from polder.utils.scalars import is_scalar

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


def _is_operand(operand: object) -> bool:
    """Whether an operand is an eager array or a scalar."""
    from polder.eager.array import EagerFrameLabeledArray

    return isinstance(operand, EagerFrameLabeledArray) or is_scalar(operand)


def _generate_binop(op_generator: Callable[[ValueNamespace[Any]], Callable[..., Any]]):
    """Generate an elementwise operation on two operands, from a function that selects
    the operation from the array namespace."""

    def _perform_binop[ArrayT: AnyEagerFrameLabeledArray](
        left: ArrayT | Scalar,
        right: ArrayT | Scalar,
        /,
    ) -> ArrayT:
        from polder.eager.array import EagerFrameLabeledArray

        if not (_is_operand(left) and _is_operand(right)):
            # Python then tries the reflected method of the other operand.
            return NotImplemented
        if not (
            isinstance(left, EagerFrameLabeledArray)
            or isinstance(right, EagerFrameLabeledArray)
        ):
            return NotImplemented

        # A scalar is passed to the operation as it is. The array library then applies its
        # own promotion rules, in which the scalar takes the data type of the array.
        operands = align_operands(left, right)
        op = op_generator(operands.array.array_namespace)
        return type(operands.array)(operands.labels, op(*operands.values))

    return _perform_binop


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
add = _generate_binop(lambda _: operator.add)
sub = _generate_binop(lambda _: operator.sub)
mul = _generate_binop(lambda _: operator.mul)
truediv = _generate_binop(lambda _: operator.truediv)
floordiv = _generate_binop(lambda _: operator.floordiv)
mod = _generate_binop(lambda _: operator.mod)
pow = _generate_binop(lambda _: operator.pow)

# Bitwise operators
and_ = _generate_binop(lambda _: operator.and_)
or_ = _generate_binop(lambda _: operator.or_)
xor = _generate_binop(lambda _: operator.xor)
lshift = _generate_binop(lambda _: operator.lshift)
rshift = _generate_binop(lambda _: operator.rshift)

# Comparison operators
lt = _generate_binop(lambda _: operator.lt)
le = _generate_binop(lambda _: operator.le)
gt = _generate_binop(lambda _: operator.gt)
ge = _generate_binop(lambda _: operator.ge)
eq = _generate_binop(lambda _: operator.eq)
ne = _generate_binop(lambda _: operator.ne)

# Functions without an operator
atan2 = _generate_binop(lambda xp: xp.atan2)
hypot = _generate_binop(lambda xp: xp.hypot)
copysign = _generate_binop(lambda xp: xp.copysign)
logaddexp = _generate_binop(lambda xp: xp.logaddexp)
maximum = _generate_binop(lambda xp: xp.maximum)
minimum = _generate_binop(lambda xp: xp.minimum)
nextafter = _generate_binop(lambda xp: xp.nextafter)
logical_and = _generate_binop(lambda xp: xp.logical_and)
logical_or = _generate_binop(lambda xp: xp.logical_or)
logical_xor = _generate_binop(lambda xp: xp.logical_xor)


def where[ArrayT: AnyEagerFrameLabeledArray](
    condition: ArrayT, x1: ArrayT | Scalar, x2: ArrayT | Scalar, /
) -> ArrayT:
    """Choose the entries of `x1` where `condition` is true and the entries of `x2`
    elsewhere, after alignment of the three operands."""
    operands = align_operands(condition, x1, x2)
    xp = operands.array.array_namespace
    return type(operands.array)(operands.labels, xp.where(*operands.values))


def clip[ArrayT: AnyEagerFrameLabeledArray](
    x: ArrayT, /, min: ArrayT | Scalar | None = None, max: ArrayT | Scalar | None = None
) -> ArrayT:
    """Limit the entries of `x` to the range from `min` to `max`, after alignment of the
    operands. A limit that is `None` is not applied."""
    limits = [limit for limit in (min, max) if limit is not None]
    operands = align_operands(x, *limits)
    values = iter(operands.values[1:])
    lower = next(values) if min is not None else None
    upper = next(values) if max is not None else None
    xp = operands.array.array_namespace
    return type(operands.array)(
        operands.labels, xp.clip(operands.values[0], min=lower, max=upper)
    )


# The function forms of the operations, by their names in the array API.
_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "add": add,
    "subtract": sub,
    "multiply": mul,
    "divide": truediv,
    "floor_divide": floordiv,
    "remainder": mod,
    "pow_": pow,
    "bitwise_and": and_,
    "bitwise_or": or_,
    "bitwise_xor": xor,
    "bitwise_left_shift": lshift,
    "bitwise_right_shift": rshift,
    "less": lt,
    "less_equal": le,
    "greater": gt,
    "greater_equal": ge,
    "equal": eq,
    "not_equal": ne,
    "atan2": atan2,
    "hypot": hypot,
    "copysign": copysign,
    "logaddexp": logaddexp,
    "maximum": maximum,
    "minimum": minimum,
    "nextafter": nextafter,
    "logical_and": logical_and,
    "logical_or": logical_or,
    "logical_xor": logical_xor,
}


def register_operations(array_class: type) -> None:
    """Register the functions for the eager array class."""
    for name, operation in _FUNCTIONS.items():
        dispatch.register(
            getattr(operation_module, name),
            array_class,
            dispatch.function_form(name, operation),
        )
    dispatch.register(operation_module.where, array_class, where)
    dispatch.register(operation_module.clip, array_class, clip)
