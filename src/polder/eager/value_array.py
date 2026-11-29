from typing import Any, cast

from array_api_compat import array_namespace

from polder.protocols.value_array import ValueArray, ValueNamespace

__all__ = ["array_equal", "index_axis", "namespace_of"]


def namespace_of[ArrayT: ValueArray](values: ArrayT) -> ValueNamespace[ArrayT]:
    """Return the array API namespace of an array.

    This function contains the only `cast` that connects the namespace of an array
    library to the `ValueNamespace` protocol. The type checker cannot verify that the
    signatures of the namespace functions match the protocol."""
    return cast(ValueNamespace[ArrayT], array_namespace(values))


def index_axis[ArrayT: ValueArray](
    xp: ValueNamespace[ArrayT], values: ArrayT, axis: int, index: Any
) -> ArrayT:
    """Index `values` along one axis and keep all other axes.

    The index is an integer, a slice, `None`, or an integer array. The array API only
    defines an index with an integer array through `take`, so an integer array uses
    that function."""
    if hasattr(index, "dtype"):
        # The index can be an array of another library, such as NumPy, so it is converted
        # first.
        index = xp.asarray(index)
        if xp.isdtype(index.dtype, "integral"):
            return xp.take(values, index, axis=axis)
    # A trailing `...` makes the index valid for each number of dimensions.
    return values[(slice(None),) * axis + (index, ...)]


def array_equal[ArrayT: ValueArray](
    a1: ArrayT, a2: ArrayT, equal_nan: bool = False
) -> bool:
    """Reproduction of numpy.array_equal using the array API interface."""
    xp = namespace_of(a1)

    if a1.shape != a2.shape:
        return False

    # Only floating point and complex numbers can be NaN. The array API defines `isnan` for
    # numeric arrays only, so other arrays are compared as they are.
    can_be_nan = xp.isdtype(a1.dtype, ("real floating", "complex floating"))
    if not equal_nan or not can_be_nan:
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
