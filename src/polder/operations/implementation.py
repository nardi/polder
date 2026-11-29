"""Detection of the implementation of an array."""

from polder.deferred.array import DeferredFrameLabeledArray
from polder.eager.array import EagerFrameLabeledArray
from polder.lazy.array import LazyFrameLabeledArray
from polder.protocols.implementations import (
    DEFERRED,
    EAGER,
    LAZY,
    FrameLabeledArrayImplementation,
)


def implementation_of(array: object) -> FrameLabeledArrayImplementation | None:
    """Return the implementation of an array, or `None` for an unknown array type.

    The type checker overflows its stack when `isinstance` narrows a value from the
    protocol type to the lazy implementation, or a value with a type variable as its
    type. This function has an argument of type `object`, so callers do not narrow
    their values."""
    if isinstance(array, EagerFrameLabeledArray):
        return EAGER
    if isinstance(array, LazyFrameLabeledArray):
        return LAZY
    if isinstance(array, DeferredFrameLabeledArray):
        return DEFERRED
    return None
