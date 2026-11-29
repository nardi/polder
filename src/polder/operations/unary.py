"""Unary operations on frame-labeled arrays.

Each operation is a `functools.singledispatch` function. An implementation registers its
own function for its array class, so that this module does not import the
implementations."""

from collections.abc import Callable
from functools import singledispatch
from typing import Any, Protocol, cast

from polder.protocols.array import AnyFrameLabeledArray

__all__ = [
    "pos",
    "neg",
    "abs_",
    "invert",
    "acos",
    "acosh",
    "asin",
    "asinh",
    "atan",
    "atanh",
    "bitwise_invert",
    "ceil",
    "conj",
    "cos",
    "cosh",
    "exp",
    "expm1",
    "floor",
    "imag",
    "isfinite",
    "isinf",
    "isnan",
    "log",
    "log1p",
    "log2",
    "log10",
    "logical_not",
    "real",
    "reciprocal",
    "round_",
    "sign",
    "signbit",
    "sin",
    "sinh",
    "square",
    "sqrt",
    "tan",
    "tanh",
    "trunc",
]


class UnaryOperation(Protocol):
    """The type of a unary operation, which returns an array of the type of its
    argument."""

    def __call__[ArrayT: AnyFrameLabeledArray](self, array: ArrayT, /) -> ArrayT: ...

    def register(
        self, array_class: type, implementation: Callable[[Any], Any], /
    ) -> Callable[[Any], Any]:
        """Register the implementation of the operation for an array class."""
        ...


def _unary_operation(name: str) -> UnaryOperation:
    """Create the dispatching function of a unary operation.

    The `cast` states the type of the operation, which `singledispatch` cannot express
    because its signature has no type variable for the array."""

    @singledispatch
    def operation(array: Any, /) -> Any:
        raise NotImplementedError(
            f"`{name}` is not implemented for {type(array).__name__}."
        )

    return cast(UnaryOperation, operation)


pos = _unary_operation("pos")
neg = _unary_operation("neg")
abs_ = _unary_operation("abs")
invert = _unary_operation("invert")
acos = _unary_operation("acos")
acosh = _unary_operation("acosh")
asin = _unary_operation("asin")
asinh = _unary_operation("asinh")
atan = _unary_operation("atan")
atanh = _unary_operation("atanh")
bitwise_invert = _unary_operation("bitwise_invert")
ceil = _unary_operation("ceil")
conj = _unary_operation("conj")
cos = _unary_operation("cos")
cosh = _unary_operation("cosh")
exp = _unary_operation("exp")
expm1 = _unary_operation("expm1")
floor = _unary_operation("floor")
imag = _unary_operation("imag")
isfinite = _unary_operation("isfinite")
isinf = _unary_operation("isinf")
isnan = _unary_operation("isnan")
log = _unary_operation("log")
log1p = _unary_operation("log1p")
log2 = _unary_operation("log2")
log10 = _unary_operation("log10")
logical_not = _unary_operation("logical_not")
real = _unary_operation("real")
reciprocal = _unary_operation("reciprocal")
round_ = _unary_operation("round")
sign = _unary_operation("sign")
signbit = _unary_operation("signbit")
sin = _unary_operation("sin")
sinh = _unary_operation("sinh")
square = _unary_operation("square")
sqrt = _unary_operation("sqrt")
tan = _unary_operation("tan")
tanh = _unary_operation("tanh")
trunc = _unary_operation("trunc")
