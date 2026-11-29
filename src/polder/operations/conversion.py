from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, overload

import narwhals as nw

if TYPE_CHECKING:
    import polars as pl

from polder.deferred.array import DeferredFrameLabeledArray
from polder.eager.array import AnyEagerFrameLabeledArray, EagerFrameLabeledArray
from polder.lazy.array import LazyFrameLabeledArray
from polder.operations.implementation import implementation_of
from polder.protocols.array import AnyDataFrame, FrameLabeledArray
from polder.protocols.implementations import (
    DEFERRED,
    EAGER,
    LAZY,
    FrameLabeledArrayImplementation,
)
from polder.protocols.value_array import ValueArray


# A lazy array that is converted to the lazy implementation has no overload that returns
# the type of the argument, because such an overload overflows the stack of ty 0.0.109.
# The general overload for the lazy implementation below applies to it instead.
@overload
def convert[ArrayT: AnyEagerFrameLabeledArray](
    array: ArrayT,
    *,
    implementation: Literal[FrameLabeledArrayImplementation.EAGER],
) -> ArrayT: ...


if TYPE_CHECKING:

    @overload
    def convert(
        array: EagerFrameLabeledArray[nw.DataFrame[pl.DataFrame], Any],
        *,
        implementation: Literal[FrameLabeledArrayImplementation.LAZY],
        lazy_backend: Any = ...,
    ) -> LazyFrameLabeledArray[
        nw.DataFrame[pl.DataFrame], nw.LazyFrame[pl.LazyFrame]
    ]: ...


@overload
def convert[ExternalFrameT: AnyDataFrame](
    array: EagerFrameLabeledArray[ExternalFrameT, Any],
    *,
    implementation: Literal[FrameLabeledArrayImplementation.LAZY],
    lazy_backend: Any = ...,
) -> LazyFrameLabeledArray[ExternalFrameT, Any]: ...


@overload
def convert[LabelFrameT: AnyDataFrame](
    array: FrameLabeledArray[LabelFrameT, Any],
    *,
    implementation: Literal[FrameLabeledArrayImplementation.LAZY],
    lazy_backend: Any = ...,
) -> LazyFrameLabeledArray[LabelFrameT, Any]: ...


@overload
def convert(
    array: FrameLabeledArray[Any, Any],
    *,
    implementation: Literal[FrameLabeledArrayImplementation.DEFERRED],
    lazy_backend: Any = ...,
) -> DeferredFrameLabeledArray: ...


@overload
def convert[LabelFrameT: AnyDataFrame, ValueArrayT: ValueArray](
    array: FrameLabeledArray[LabelFrameT, ValueArrayT],
    *,
    implementation: Literal[FrameLabeledArrayImplementation.EAGER],
) -> EagerFrameLabeledArray[LabelFrameT, ValueArrayT]: ...


def convert(
    array: FrameLabeledArray[Any, Any],
    *,
    implementation: FrameLabeledArrayImplementation = EAGER,
    lazy_backend: Any = None,
) -> FrameLabeledArray[Any, Any]:
    """Convert a FrameLabeledArray to a different implementation.

    If the array is already in the target implementation, it is returned
    unchanged without copying any data.

    Args:
        array: The array to convert.
        implementation: The target implementation. Defaults to EAGER.
        lazy_backend: The backend of the lazy frames, when the target is LAZY or
            DEFERRED, as for
            `from_values_and_labels`. An array that is already lazy is returned
            unchanged, also when its backend is another one.

    Returns:
        The array in the target implementation.
    """
    match implementation:
        case FrameLabeledArrayImplementation.EAGER:
            if implementation_of(array) == EAGER:
                return array
            if isinstance(array, DeferredFrameLabeledArray):
                return array.compute()
            return EagerFrameLabeledArray.from_values_and_labels(
                array.values(), array.labels()
            )
        case FrameLabeledArrayImplementation.LAZY:
            if implementation_of(array) == LAZY:
                return array
            return LazyFrameLabeledArray.from_values_and_labels(
                array.values(), array.labels(), lazy_backend=lazy_backend
            )
        case FrameLabeledArrayImplementation.DEFERRED:
            if implementation_of(array) == DEFERRED:
                return array
            return DeferredFrameLabeledArray.from_values_and_labels(
                array.values(), array.labels(), lazy_backend=lazy_backend
            )
    raise NotImplementedError()
