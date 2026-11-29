from __future__ import annotations

import operator
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import narwhals as nw
import numpy as np

import polder.operations.binary as operation_module
import polder.operations.dispatch as dispatch
from polder.lazy.dtypes import narwhals_dtype, numpy_dtype, result_dtype
from polder.lazy.elementwise import elementwise
from polder.lazy.native import apply_to_columns, native_function
from polder.protocols.value_array import Scalar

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
        # Python then tries the reflected method of the other operand, when this
        # returns `NotImplemented`.
        return elementwise([left, right], lambda e: op(*e), numpy_function)

    return _perform_binop


def _generate_integer_binop(
    op: Callable[[nw.Expr, nw.Expr], nw.Expr],
    numpy_function: Callable[..., Any],
    name: str,
    other_name: str | None = None,
):
    """Generate a binary operation that uses the native expression `name` for integer
    operands, on a backend that has the expression. Narwhals defines the operators `&`
    and `|` for booleans, so the backends can differ for integers. The expression
    `other_name` is the native expression for other operands, and all remaining cases use
    the expression `op`."""

    def native(frame: Any, columns: list[str]) -> Any:
        schema = frame.collect_schema()
        integers = all(schema[column].is_integer() for column in columns)
        if integers and native_function(frame, name) is not None:
            # The kernels of a backend can need operands of one data type.
            dtype = narwhals_dtype(
                result_dtype(
                    numpy_function, *[numpy_dtype(schema[column]) for column in columns]
                )
            )
            casted = frame.with_columns(*[
                nw.col(column).cast(dtype) for column in columns
            ])
            return apply_to_columns(casted, name, columns)
        if (
            not integers
            and other_name is not None
            and native_function(frame, other_name) is not None
        ):
            return apply_to_columns(frame, other_name, columns)
        return frame.with_columns(
            op(*[nw.col(column) for column in columns]).alias("value")
        )

    def _perform_binop[ArrayT: AnyLazyFrameLabeledArray](
        left: ArrayT | Scalar, right: ArrayT | Scalar, /
    ) -> ArrayT:
        return elementwise([left, right], None, numpy_function, native=native)

    _perform_binop.__name__ = name
    return _perform_binop


def _generate_native_binop(name: str, numpy_function: Callable[..., Any]):
    """Generate a binary operation from the native expression `name` of the backend. See
    `polder.lazy.native`."""

    def _perform_binop[ArrayT: AnyLazyFrameLabeledArray](
        left: ArrayT | Scalar,
        right: ArrayT | Scalar,
        /,
    ) -> ArrayT:
        return elementwise(
            [left, right],
            None,
            numpy_function,
            native=lambda frame, columns: apply_to_columns(frame, name, columns),
        )

    _perform_binop.__name__ = name
    return _perform_binop


# Arithmetic operators
add = _generate_binop(operator.add, np.add)
sub = _generate_binop(operator.sub, np.subtract)
mul = _generate_binop(operator.mul, np.multiply)
truediv = _generate_binop(operator.truediv, np.true_divide)
floordiv = _generate_integer_binop(
    operator.floordiv, np.floor_divide, "floor_divide_integers", "floor_divide_floats"
)
mod = _generate_binop(operator.mod, np.remainder)
pow = _generate_binop(operator.pow, np.power)

# Bitwise operators
and_ = _generate_integer_binop(operator.and_, np.bitwise_and, "bitwise_and")
or_ = _generate_integer_binop(operator.or_, np.bitwise_or, "bitwise_or")
# Narwhals doesn't have xor, lshift and rshift, so we'll have to write them out.
xor = _generate_integer_binop(
    lambda a, b: (a | b) & ~(a & b), np.bitwise_xor, "bitwise_xor"
)
lshift = _generate_binop(lambda a, b: a * 2**b, np.left_shift)
rshift = _generate_binop(lambda a, b: a // 2**b, np.right_shift)

# Comparison operators
lt = _generate_binop(operator.lt, np.less)
le = _generate_binop(operator.le, np.less_equal)
gt = _generate_binop(operator.gt, np.greater)
ge = _generate_binop(operator.ge, np.greater_equal)
eq = _generate_binop(operator.eq, np.equal)
ne = _generate_binop(operator.ne, np.not_equal)


# Functions without an operator. Narwhals has no expression for `atan2`. The others are
# derived. A `NaN` is larger than all numbers in Polars, so the minimum and the maximum
# test for it first. The sign of a zero is not known to the comparison with 0, so
# `copysign` of a negative zero is wrong.
atan2 = _generate_native_binop("atan2", np.arctan2)


def _hypot(x: nw.Expr, y: nw.Expr) -> nw.Expr:
    """The length of the vector, scaled by the larger entry against an overflow."""
    x, y = x.cast(nw.Float64).abs(), y.cast(nw.Float64).abs()
    largest = nw.max_horizontal(x, y)
    infinite = (~x.is_finite() & ~x.is_nan()) | (~y.is_finite() & ~y.is_nan())
    return (
        nw
        .when(infinite)
        .then(float("inf"))
        .otherwise(
            nw
            .when(largest == 0)
            .then(0.0)
            .otherwise(largest * ((x / largest) ** 2 + (y / largest) ** 2).sqrt())
        )
    )


def _with_nan(op: Callable[[nw.Expr, nw.Expr], nw.Expr]):
    """A comparison function that returns a `NaN` when an operand is a `NaN`."""

    def apply(x: nw.Expr, y: nw.Expr) -> nw.Expr:
        return nw.when(x.is_nan() | y.is_nan()).then(float("nan")).otherwise(op(x, y))

    return apply


hypot = _generate_binop(_hypot, np.hypot)
copysign = _generate_binop(
    lambda x, y: nw.when(y < 0).then(0 - x.abs()).otherwise(x.abs()), np.copysign
)
logaddexp = _generate_binop(
    lambda x, y: (
        nw
        .when(x == y)
        .then(x + float(np.log(2)))
        .otherwise(nw.max_horizontal(x, y) + (1 + (0 - (x - y).abs()).exp()).log())
    ),
    np.logaddexp,
)
maximum = _generate_binop(_with_nan(lambda x, y: nw.max_horizontal(x, y)), np.maximum)
minimum = _generate_binop(_with_nan(lambda x, y: nw.min_horizontal(x, y)), np.minimum)
logical_and = _generate_binop(operator.and_, np.logical_and)
logical_or = _generate_binop(operator.or_, np.logical_or)
logical_xor = _generate_binop(lambda a, b: (a | b) & ~(a & b), np.logical_xor)


def where[ArrayT: AnyLazyFrameLabeledArray](
    condition: ArrayT, x1: ArrayT | Scalar, x2: ArrayT | Scalar, /
) -> ArrayT:
    """Choose the entries of `x1` where `condition` is true and the entries of `x2`
    elsewhere, after alignment of the three operands."""
    return elementwise(
        [condition, x1, x2],
        lambda e: nw.when(e[0]).then(e[1]).otherwise(e[2]),
        np.where,
    )


def clip[ArrayT: AnyLazyFrameLabeledArray](
    x: ArrayT, /, min: ArrayT | Scalar | None = None, max: ArrayT | Scalar | None = None
) -> ArrayT:
    """Limit the entries of `x` to the range from `min` to `max`, after alignment of the
    operands. A limit that is `None` is not applied."""
    limits = [limit for limit in (min, max) if limit is not None]

    def build(expressions: list[nw.Expr]) -> nw.Expr:
        values = iter(expressions[1:])
        lower = next(values) if min is not None else None
        upper = next(values) if max is not None else None
        return expressions[0].clip(lower, upper)

    return elementwise([x, *limits], build, np.clip)


# The lazy functions, by their names in the array API. `nextafter` has no lazy
# implementation, because no backend has a function for it.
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
    "logical_and": logical_and,
    "logical_or": logical_or,
    "logical_xor": logical_xor,
}


def register_operations(array_class: type) -> None:
    """Register the functions for the lazy array class."""
    for name, operation in _FUNCTIONS.items():
        dispatch.register(
            getattr(operation_module, name),
            array_class,
            dispatch.function_form(name, operation),
        )
    dispatch.register(operation_module.where, array_class, where)
    dispatch.register(operation_module.clip, array_class, clip)
