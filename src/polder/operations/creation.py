from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, Literal, overload

import narwhals as nw
import numpy as np
from array_api_compat import is_array_api_obj
from narwhals.typing import IntoDataFrame, IntoDataFrameT

if TYPE_CHECKING:
    import polars as pl

from polder.deferred.array import DeferredFrameLabeledArray
from polder.eager.array import EagerFrameLabeledArray
from polder.lazy.array import LazyFrameLabeledArray
from polder.protocols.array import FrameLabeledArray
from polder.protocols.implementations import (
    EAGER,
    LAZY,
    FrameLabeledArrayImplementation,
)
from polder.protocols.value_array import ValueArray


@overload
def from_values_and_labels(
    values: ValueArray,
    labels: Iterable[pl.DataFrame | None],
    *,
    implementation: Literal[FrameLabeledArrayImplementation.LAZY],
    lazy_backend: Any = ...,
) -> LazyFrameLabeledArray[nw.DataFrame[pl.DataFrame], nw.LazyFrame[pl.LazyFrame]]: ...


@overload
def from_values_and_labels(
    values: ValueArray,
    labels: Iterable[IntoDataFrameT | None],
    *,
    implementation: Literal[FrameLabeledArrayImplementation.LAZY],
    lazy_backend: Any = ...,
) -> LazyFrameLabeledArray[nw.DataFrame[IntoDataFrameT], Any]: ...


@overload
def from_values_and_labels[NativeFrameT: IntoDataFrame](
    values: ValueArray,
    labels: Iterable[NativeFrameT | None],
    *,
    implementation: Literal[FrameLabeledArrayImplementation.DEFERRED],
    lazy_backend: Any = ...,
) -> DeferredFrameLabeledArray: ...


@overload
def from_values_and_labels[ValueArrayT: ValueArray, NativeFrameT: IntoDataFrame](
    values: ValueArrayT,
    labels: Iterable[NativeFrameT | None],
    *,
    implementation: Literal[FrameLabeledArrayImplementation.EAGER] = ...,
) -> EagerFrameLabeledArray[nw.DataFrame[NativeFrameT], ValueArrayT]: ...


def from_values_and_labels(
    values: ValueArray,
    labels: Iterable[IntoDataFrameT | None],
    *,
    implementation: FrameLabeledArrayImplementation = EAGER,
    lazy_backend: Any = None,
) -> FrameLabeledArray[nw.DataFrame[IntoDataFrameT], Any]:
    """Create a frame-labeled array from a value array and a label frame per axis.

    There is one label frame per axis, so the number of frames must equal the number of
    dimensions of `values`, and the number of rows of each frame must match the size of
    the corresponding axis. A frame may have more than one column, which attaches several
    labels to the same axis. An axis of size 1 may be left unlabeled by passing None for
    its frame, which marks it as broadcastable.

    Args:
        values: The values to label. Any array following the array API is accepted by the
            eager implementation. The lazy implementation converts the values to NumPy.
        labels: One label frame (or None) per axis, in axis order. Each frame is anything
            Narwhals can wrap, such as a Polars DataFrame.
        implementation: The implementation to build. Defaults to EAGER.
        lazy_backend: The backend of the lazy frames of a LAZY or DEFERRED array, as the argument
            `backend` of `lazy` in Narwhals accepts it, such as `"duckdb"`. The default
            is the lazy frame type of the backend of the label frames. The EAGER
            implementation ignores this argument.

    Returns:
        A frame-labeled array of the requested implementation, wrapping the given values
        and labels.
    """
    label_dfs = tuple(
        nw.from_native(axis_labels) if axis_labels is not None else None
        for axis_labels in labels
    )
    match implementation:
        case FrameLabeledArrayImplementation.EAGER:
            if not is_array_api_obj(values):
                raise TypeError(
                    "The values must be an array that follows the array API, such as a "
                    f"NumPy or JAX array, but they have the type {type(values).__name__}."
                )
            return EagerFrameLabeledArray.from_values_and_labels(values, label_dfs)
        case FrameLabeledArrayImplementation.LAZY:
            return LazyFrameLabeledArray.from_values_and_labels(
                values, label_dfs, lazy_backend=lazy_backend
            )
        case FrameLabeledArrayImplementation.DEFERRED:
            if not is_array_api_obj(values):
                raise TypeError(
                    "The values must be an array that follows the array API, such as a "
                    f"NumPy or JAX array, but they have the type {type(values).__name__}."
                )
            return DeferredFrameLabeledArray.from_values_and_labels(
                values, label_dfs, lazy_backend=lazy_backend
            )
    raise NotImplementedError()


@overload
def from_frame(
    frame: nw.DataFrame[pl.DataFrame],
    *,
    value_column: str = "value",
    implementation: Literal[FrameLabeledArrayImplementation.LAZY] = ...,
    lazy_backend: Any = ...,
    array_namespace: Any = ...,
) -> LazyFrameLabeledArray[nw.DataFrame[pl.DataFrame], nw.LazyFrame[pl.LazyFrame]]: ...


@overload
def from_frame(
    frame: nw.DataFrame[IntoDataFrameT],
    *,
    value_column: str = "value",
    implementation: Literal[FrameLabeledArrayImplementation.LAZY] = ...,
    lazy_backend: Any = ...,
    array_namespace: Any = ...,
) -> LazyFrameLabeledArray[nw.DataFrame[IntoDataFrameT], Any]: ...


@overload
def from_frame(
    frame: nw.DataFrame[IntoDataFrameT],
    *,
    value_column: str = "value",
    implementation: Literal[FrameLabeledArrayImplementation.EAGER],
    array_namespace: Any = ...,
) -> EagerFrameLabeledArray[nw.DataFrame[IntoDataFrameT], Any]: ...


@overload
def from_frame(
    frame: nw.DataFrame[IntoDataFrameT],
    *,
    value_column: str = ...,
    implementation: Literal[FrameLabeledArrayImplementation.DEFERRED],
    lazy_backend: Any = ...,
    array_namespace: Any = ...,
) -> DeferredFrameLabeledArray: ...


def from_frame(
    frame: nw.DataFrame[IntoDataFrameT],
    *,
    value_column: str = "value",
    implementation: FrameLabeledArrayImplementation = LAZY,
    array_namespace: Any = np,
    lazy_backend: Any = None,
) -> FrameLabeledArray[nw.DataFrame[IntoDataFrameT], Any]:
    """Create a one-dimensional frame-labeled array from a single frame in long format.

    One column of the frame holds the values, and the remaining columns become the labels
    of the single axis. The resulting array is always one-dimensional. To obtain a
    higher-dimensional array, use `from_values_and_labels` or reshape with `pivot`.

    Args:
        frame: A Narwhals DataFrame in long format, with one row per array element.
        value_column: The name of the column holding the values. Defaults to "value".
        implementation: The implementation to build. Defaults to LAZY, since keeping the
            data in its DataFrame backend is the typical reason to start from a frame.
        array_namespace: The array API namespace of the values of an EAGER or DEFERRED
            array. The value column is converted to NumPy first and then with the
            function `asarray` of this namespace. The default is NumPy. The LAZY
            implementation ignores this argument.
        lazy_backend: The backend of the lazy frames of a LAZY array, as for
            `from_values_and_labels`.

    Returns:
        A one-dimensional frame-labeled array of the requested implementation.
    """
    match implementation:
        case FrameLabeledArrayImplementation.LAZY:
            return LazyFrameLabeledArray.from_frame(
                frame, value_column=value_column, lazy_backend=lazy_backend
            )
        case FrameLabeledArrayImplementation.EAGER:
            values = array_namespace.asarray(frame[value_column].to_numpy())
            labels = frame.drop(value_column)
            return EagerFrameLabeledArray.from_values_and_labels(values, [labels])
        case FrameLabeledArrayImplementation.DEFERRED:
            values = array_namespace.asarray(frame[value_column].to_numpy())
            labels = frame.drop(value_column)
            return DeferredFrameLabeledArray.from_values_and_labels(
                values, [labels], lazy_backend=lazy_backend
            )
    raise NotImplementedError()
