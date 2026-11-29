from typing import Any, cast

import array_api_extra as xpx
from array_api_compat import array_namespace

from polder.protocols.value_array import Scalar, ValueArray, ValueNamespace

__all__ = ["array_equal", "namespace_of", "set_entries"]


def namespace_of[ArrayT: ValueArray](values: ArrayT) -> ValueNamespace[ArrayT]:
    """Return the array API namespace of an array.

    This function contains the only `cast` that connects the namespace of an array
    library to the `ValueNamespace` protocol. The type checker cannot verify that the
    signatures of the namespace functions match the protocol."""
    return cast(ValueNamespace[ArrayT], array_namespace(values))


def set_entries[ArrayT: ValueArray](
    values: ArrayT, index: tuple[Any, ...], fill_value: Scalar
) -> ArrayT:
    """Return a copy of `values` in which the entries at `index` have the value
    `fill_value`. The index must not contain a repeated position.

    The `at` function of `array-api-extra` has its own array protocol, which NumPy and
    JAX arrays do not satisfy as far as the type checker can tell. The `cast` here
    connects the two protocols."""
    return cast(ArrayT, xpx.at(cast(Any, values))[index].set(fill_value))


def array_equal[ArrayT: ValueArray](
    a1: ArrayT, a2: ArrayT, equal_nan: bool = False
) -> bool:
    """Reproduction of numpy.array_equal using the array API interface."""
    xp = namespace_of(a1)

    if a1.shape != a2.shape:
        return False

    if not equal_nan:
        return bool(xp.all(xp.equal(a1, a2)))

    if a1 is a2:
        # nan will compare equal so an array will compare equal to itself.
        return True

    # Handling NaN values if equal_nan is True
    a1nan, a2nan = xp.isnan(a1), xp.isnan(a2)

    # NaN's occur at different locations
    if not xp.all(xp.equal(a1nan, a2nan)):
        return False

    nan_mask = a1nan  # or a2nan

    # Indexing the non-NaN values of a1/a2 gives a dynamic shape. Instead we
    # create regular equality result, and fill in true for the places where we
    # know both are NaN.
    elements_eq = xp.equal(a1, a2)
    elements_eq = xp.where(nan_mask, True, elements_eq)

    return bool(xp.all(elements_eq))
