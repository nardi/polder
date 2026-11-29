from __future__ import annotations

import operator
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

import narwhals as nw
import numpy as np

import polder.operations.binary as operation_module
import polder.operations.dispatch as dispatch
from polder.config import auto_align
from polder.lazy.align import align
from polder.lazy.checks import merge_checks
from polder.lazy.dtypes import cast_like_numpy, numpy_dtype
from polder.protocols.value_array import Scalar
from polder.utils.scalars import is_scalar

if TYPE_CHECKING:
    from polder.lazy.array import AnyLazyFrameLabeledArray


def _generate_binop(
    op: Callable[[nw.Expr, nw.Expr], nw.Expr],
    numpy_function: Callable[..., Any],
):
    """Generate a binary operation from an expression and the NumPy function with the
    same meaning. The NumPy function decides the data type of the result, because the
    eager implementation returns that data type."""

    def _perform_binop[ArrayT: AnyLazyFrameLabeledArray](
        left: ArrayT | Scalar,
        right: ArrayT | Scalar,
        /,
    ) -> ArrayT:
        from polder.lazy.array import LazyFrameLabeledArray

        if isinstance(left, LazyFrameLabeledArray) and isinstance(
            right, LazyFrameLabeledArray
        ):
            return _combine_arrays(left, right, op, numpy_function)
        if isinstance(left, LazyFrameLabeledArray) and is_scalar(right):
            return _apply_scalar(left, right, op, numpy_function, scalar_first=False)
        if isinstance(right, LazyFrameLabeledArray) and is_scalar(left):
            return _apply_scalar(right, left, op, numpy_function, scalar_first=True)
        # Python then tries the reflected method of the other operand.
        return NotImplemented

    return _perform_binop


def _value_dtype(array: AnyLazyFrameLabeledArray) -> np.dtype[Any]:
    """The NumPy data type of the values of a lazy array."""
    return numpy_dtype(array._values.collect_schema()["value"])


def _apply_scalar[ArrayT: AnyLazyFrameLabeledArray](
    array: ArrayT,
    scalar: Scalar,
    op: Callable[[nw.Expr, nw.Expr], nw.Expr],
    numpy_function: Callable[..., Any],
    *,
    scalar_first: bool,
) -> ArrayT:
    """Apply an operation to an array and a scalar, with the scalar as a literal in the
    expression. No join is necessary, and the labels and the shape do not change."""
    operands = (
        (scalar, _value_dtype(array)) if scalar_first else (_value_dtype(array), scalar)
    )
    column = nw.col("value")
    if isinstance(scalar, complex):
        raise NotImplementedError("Lazy arrays do not support complex-valued scalars.")
    literal = nw.lit(scalar)
    expression = op(literal, column) if scalar_first else op(column, literal)
    values = array._values.with_columns(
        cast_like_numpy(expression, numpy_function, *operands).alias("value")
    )
    return array._replace(_values=values)


def _combine_arrays[ArrayT: AnyLazyFrameLabeledArray](
    left: ArrayT,
    right: ArrayT,
    op: Callable[[nw.Expr, nw.Expr], nw.Expr],
    numpy_function: Callable[..., Any],
) -> ArrayT:
    """Apply an operation to two aligned arrays.

    The result contains the checks of both operands and the checks of the alignment."""
    dtypes = (_value_dtype(left), _value_dtype(right))
    left_array, right_array = align(left, right, check_only=not auto_align())

    n_dims = left_array._n_dims
    indexed_labels = tuple(
        l1 if l1 is not None else l2
        for l1, l2 in zip(
            left_array._indexed_labels, right_array._indexed_labels, strict=True
        )
    )

    shape = left_array._shape.join(
        right_array._shape,
        on="axis",
        how="inner",
    ).select("axis", nw.max_horizontal("size", "size_right").alias("size"))

    # Keep track of which axes are unlabeled and will be broadcasted, and
    # exclude those from the join columns.
    unlabeled_axes = [
        (l1 is None, l2 is None)
        for l1, l2 in zip(
            left_array._indexed_labels, right_array._indexed_labels, strict=True
        )
    ]
    broadcasted_axes = [
        i
        for i, (left_unlabeled, right_unlabeled) in enumerate(unlabeled_axes)
        if left_unlabeled or right_unlabeled
    ]
    aligned_axis_columns = [
        f"__index{i}" for i in range(n_dims) if i not in broadcasted_axes
    ]

    # Combine the values in both arrays. The arrays with zero dimensions have a
    # placeholder column instead of index columns, which joins as a cross join.
    if aligned_axis_columns:
        values = left_array._values.join(
            right_array._values,
            on=aligned_axis_columns,
            how="inner",
        )
    else:
        values = left_array._values.join(
            right_array._values,
            how="cross",
        )

    # Pick a single set of indices for the values.
    values = values.select(
        *(["__placeholder"] if n_dims == 0 else []),
        *[
            # For each axis, take the indices of the left array, unless that
            # is an unlabeled axis. In that case it is either broadcasted
            # over the right axis, or both are unlabeled. In both cases it
            # is then fine to pick the right indices.
            f"__index{i}"
            if not left_unlabeled
            else nw.col(f"__index{i}_right").alias(f"__index{i}")
            for i, (left_unlabeled, _) in enumerate(unlabeled_axes)
        ],
        # Apply the operator to the two value columns, in the data type of the eager
        # implementation.
        cast_like_numpy(
            op(nw.col("value"), nw.col("value_right")), numpy_function, *dtypes
        ).alias("value"),
    )
    return cast(
        ArrayT,
        left_array._replace(
            _indexed_labels=indexed_labels,
            _values=values,
            _shape=shape,
            _checks=merge_checks(left_array._checks, right_array._checks),
        ),
    )


# Arithmetic operators
add = _generate_binop(operator.add, np.add)
sub = _generate_binop(operator.sub, np.subtract)
mul = _generate_binop(operator.mul, np.multiply)
truediv = _generate_binop(operator.truediv, np.true_divide)
floordiv = _generate_binop(operator.floordiv, np.floor_divide)
mod = _generate_binop(operator.mod, np.remainder)
pow = _generate_binop(operator.pow, np.power)

# Bitwise operators
and_ = _generate_binop(operator.and_, np.bitwise_and)
or_ = _generate_binop(operator.or_, np.bitwise_or)
# Narwhals doesn't have xor, lshift and rshift, so we'll have to write them out.
xor = _generate_binop(lambda a, b: (a | b) & ~(a & b), np.bitwise_xor)
lshift = _generate_binop(lambda a, b: a * 2**b, np.left_shift)
rshift = _generate_binop(lambda a, b: a // 2**b, np.right_shift)

# Comparison operators
lt = _generate_binop(operator.lt, np.less)
le = _generate_binop(operator.le, np.less_equal)
gt = _generate_binop(operator.gt, np.greater)
ge = _generate_binop(operator.ge, np.greater_equal)
eq = _generate_binop(operator.eq, np.equal)
ne = _generate_binop(operator.ne, np.not_equal)


# The existing lazy functions, by their names in the array API. The other functions of
# the array API have no lazy implementation yet.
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
}


def register_operations(array_class: type) -> None:
    """Register the functions for the lazy array class."""
    for name, operation in _FUNCTIONS.items():
        dispatch.register(
            getattr(operation_module, name),
            array_class,
            dispatch.function_form(name, operation),
        )
