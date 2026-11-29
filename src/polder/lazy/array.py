from __future__ import annotations

import math
import operator
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from types import ModuleType
from typing import Any, Self, cast, overload

import narwhals as nw
import numpy as np

import polder.lazy.binary as binary
import polder.lazy.unary as unary
import polder.operations.align as operation_align
from polder.config import use_eager_evaluation_for_lazy_arrays
from polder.lazy.align import align
from polder.lazy.axes import swap_axes
from polder.lazy.dtypes import numpy_dtype
from polder.lazy.frames import as_lazy
from polder.lazy.pivot import pivot, unpivot
from polder.numpy_protocol.mixin import NumpyProtocolMixin
from polder.protocols.array import ArrayAxisIndices, AxisIndices, FrameLabeledArray
from polder.protocols.value_array import Scalar, ValueArray
from polder.utils.indexer import indexermethod

type AnyExternalFrame = nw.DataFrame[Any]


def _create_index_df(shape: Sequence[int], frame_ns: ModuleType):
    n_dims = len(shape)
    indices = np.indices(shape, dtype=np.uint32).reshape((n_dims), -1).T
    return nw.from_numpy(
        indices,
        schema=[f"__index{i}" for i in range(n_dims)],
        backend=frame_ns,
    )


@dataclass(frozen=True, eq=False, slots=True)
class LazyFrameLabeledArray[
    ExternalFrameT: AnyExternalFrame,
    InternalFrameT: (nw.LazyFrame[Any], nw.DataFrame[Any]),
](NumpyProtocolMixin, FrameLabeledArray[ExternalFrameT, np.ndarray]):
    """A variant of FrameLabeledArray that stores all data (labels and values)
    in a table (long) format, and resolves into an array lazily."""

    _indexed_labels: tuple[InternalFrameT | None, ...]
    """The labels for each axis in the array. These contain an additional column
    `__index` which specifies the ordering."""
    _values: InternalFrameT
    """The values for the array. These are stored in long format, with an
    index-column for each axis named `__index0`, `__index1`, etc. and a single
    `value` column."""
    _shape: InternalFrameT
    """The shape of the array. Because the values are lazily computed, this is a
    separate computation that guarantees the validity of the array. This is a
    table with two columns, `axis` and `size`."""
    _n_dims: int
    """The number of dimensions of the array."""
    _frame_ns: ModuleType
    """The native namespace used to construct Narwhals DataFrames."""

    @staticmethod
    def maybe_lazy(frame: AnyExternalFrame) -> Any:
        """Return a lazy frame, or the unchanged frame when eager evaluation is
        configured. The result type depends on that runtime setting, so the return
        type is `Any`."""
        use_lazy_frames = not use_eager_evaluation_for_lazy_arrays()

        if use_lazy_frames:
            return frame.lazy()
        return frame

    @classmethod
    def from_values_and_labels(
        cls, values: ValueArray, labels: Sequence[ExternalFrameT | None]
    ) -> LazyFrameLabeledArray[ExternalFrameT, Any]:
        """Construct a lazy array from a value array and one label frame per axis.

        The values are converted to NumPy and stored in long format, with one row per
        element. Complex-valued arrays are not supported. Prefer the
        `from_values_and_labels` function in the top-level package, passing
        `implementation=LAZY`, over constructing this class directly."""
        frame_ns = next(
            (df.implementation for df in labels if df is not None),
            nw.Implementation.POLARS,
        ).to_native_namespace()

        values = np.asarray(values)

        if np.iscomplexobj(values):
            raise NotImplementedError(
                "Lazy arrays do not support complex-valued arrays."
            )

        n_dims = len(values.shape)

        shape_frame = cls.maybe_lazy(
            nw.from_numpy(
                np.stack([np.arange(n_dims), np.array(values.shape)], axis=1),
                schema=["axis", "size"],
                backend=frame_ns,
            )
        )

        values_frame = cls.maybe_lazy(
            _create_index_df(values.shape, frame_ns).with_columns(
                value=values.reshape((-1,))
            )
        )

        indexed_labels = tuple(
            cls.maybe_lazy(axis_labels.with_row_index("__index"))
            if axis_labels is not None
            else None
            for axis_labels in labels
        )

        return LazyFrameLabeledArray(
            indexed_labels, values_frame, shape_frame, n_dims, frame_ns
        )

    @classmethod
    def from_frame(
        cls, frame: ExternalFrameT, *, value_column: str = "value"
    ) -> LazyFrameLabeledArray[ExternalFrameT, Any]:
        """Construct a one-dimensional lazy array from a single frame in long format.

        The `value_column` holds the values and the remaining columns become the labels of
        the single axis. Prefer the `from_frame` function in the top-level package over
        constructing this class directly."""
        frame_ns = frame.implementation.to_native_namespace()

        # An array created from a frame will always be 1-dimensional.
        n_dims = 1
        shape = cls.maybe_lazy(
            nw.from_dict({"axis": [0], "size": [len(frame)]}, backend=frame_ns)
        )

        # Split the frame into labels and values, addding an index to each.
        labels = (
            cls.maybe_lazy(
                frame.select(nw.exclude(value_column)).with_row_index("__index")
            ),
        )
        values = cls.maybe_lazy(
            frame
            .select(value_column)
            .rename({value_column: "value"})
            .with_row_index("__index0")
        )

        return LazyFrameLabeledArray(labels, values, shape, n_dims, frame_ns)

    @indexermethod
    def values(self, *indices: ArrayAxisIndices[np.ndarray]) -> np.ndarray:
        """Resolve the lazy computation and return the values as a NumPy array.

        The backing frames are collected and reshaped into an array of the array's shape,
        regardless of the underlying DataFrame backend. This is where pending lazy work is
        actually performed."""
        value_index = _create_index_df(self.shape(), self._frame_ns)
        index_columns = value_index.columns
        indexed_values = (
            value_index
            .lazy()
            .join(as_lazy(self._values), on=index_columns, how="left")
            .sort(index_columns)
            .collect()
        )

        if indexed_values.select(nw.col("value").is_null().any()).item():
            raise ValueError("Array has indices for which no value is stored")

        values = indexed_values["value"].to_numpy().reshape(self.shape())

        # TODO: filter on indices before converting to array.
        values = values[indices or ...]

        return values

    @overload
    def labels(self, axis: int) -> ExternalFrameT | None: ...

    @overload
    def labels(self, axis: slice | None = ...) -> Sequence[ExternalFrameT | None]: ...

    def labels(
        self, axis: int | slice | None = None
    ) -> ExternalFrameT | None | Sequence[ExternalFrameT | None]:
        """Return the label frame for a single axis, or all axes.

        The internal ordering column is dropped and the frames are collected into the
        external DataFrame backend before being returned."""
        if axis is None:
            axis = slice(None)

        selected_labels = self._indexed_labels[axis]

        def collect_labels(
            axis_labels: InternalFrameT,
        ) -> ExternalFrameT:
            # We ensure we have the right DataFrame type, but this cannot be
            # deduced by the type checker, so we do a cast.
            return cast(
                ExternalFrameT,
                axis_labels
                .lazy()
                .sort("__index")
                .drop("__index")
                .collect(backend=self._frame_ns),
            )

        if isinstance(selected_labels, tuple):
            return tuple(
                collect_labels(axis_labels) if axis_labels is not None else None
                for axis_labels in selected_labels
            )
        elif isinstance(selected_labels, (nw.DataFrame, nw.LazyFrame)):
            return collect_labels(selected_labels)

        return None

    def shape(self) -> Sequence[int]:
        """The shape of the array, as a tuple with one size per axis.

        Resolving the shape forces the separate shape computation, which also validates
        that the array is well formed."""
        return self._evaluated_shape

    @cached_property
    def _evaluated_shape(self) -> Sequence[int]:
        axes = nw.from_numpy(
            np.arange(self._n_dims, dtype=int)[:, None],
            schema=["axis"],
            backend=self._frame_ns,
        )
        shape = (
            axes
            .lazy()
            .join(as_lazy(self._shape), on="axis", how="left")
            .sort("axis")
            .collect()
        )

        is_valid_shape = (
            len(shape) == len(axes)
            and not shape.select(
                nw.any_horizontal(nw.col("size").is_null().any(), ignore_nulls=True)
            ).item()
        )

        if not is_valid_shape:
            raise ValueError("Array has invalid shape")

        return tuple(shape["size"])

    @property
    def ndim(self) -> int:
        """The number of dimensions of the array."""
        return self._n_dims

    @property
    def device(self) -> Any:
        """The device of the values, which is always `"cpu"`, because `values()` returns
        a NumPy array."""
        return "cpu"

    def size(self) -> int:
        """The number of entries of the array, which is the product of its shape.

        This collects the shape frame."""
        return math.prod(self.shape())

    def dtype(self) -> np.dtype[Any]:
        """The data type of the entries, as a NumPy data type.

        This reads the schema of the value frame, and it does not collect the values."""
        return numpy_dtype(self._values.collect_schema()["value"])

    @property
    def T(self) -> Self:
        """The transpose of an array with two dimensions."""
        if self._n_dims != 2:
            raise ValueError(
                f"`T` needs an array with 2 dimensions, but this array has "
                f"{self._n_dims}. Use `mT` to swap the last two axes."
            )
        return self.mT

    @property
    def mT(self) -> Self:
        """The array with its last two axes swapped. It needs at least two dimensions."""
        if self._n_dims < 2:
            raise ValueError(
                f"`mT` needs an array with at least 2 dimensions, but this array has "
                f"{self._n_dims}."
            )
        return swap_axes(self, self._n_dims - 2, self._n_dims - 1)

    def _scalar(self, name: str) -> Any:
        """Collect the value of an array with zero dimensions, for a conversion to a
        Python scalar of the type `name`."""
        if self._n_dims != 0:
            raise TypeError(
                f"Only an array with 0 dimensions can be converted to a Python {name}, "
                f"but this array has {self._n_dims}."
            )
        return self.values()

    def __bool__(self) -> bool:
        return bool(self._scalar("bool"))

    def __int__(self) -> int:
        return int(self._scalar("int"))

    def __float__(self) -> float:
        return float(self._scalar("float"))

    def __complex__(self) -> complex:
        return complex(self._scalar("complex"))

    def __index__(self) -> int:
        return operator.index(self._scalar("index"))

    def collect(self) -> Self:
        """Collect all LazyFrames backing this lazy array, resolving any lazy
        computations, and store the results in a new lazy array."""

        collect_frame = lambda frame: cast(
            InternalFrameT, self.maybe_lazy(frame.lazy().collect())
        )

        return type(self)(
            tuple(map(collect_frame, self._indexed_labels)),
            collect_frame(self._values),
            collect_frame(self._shape),
            self._n_dims,
            self._frame_ns,
        )

    pivot = pivot
    unpivot = unpivot

    # Arithmetic operators

    def __abs__(self, /) -> Self:
        return unary.abs_(self)

    def __pos__(self, /) -> Self:
        return unary.pos(self)

    def __neg__(self, /) -> Self:
        return unary.neg(self)

    def __add__(self, other: Self | Scalar, /) -> Self:
        return binary.add(self, other)

    def __radd__(self, other: Self | Scalar, /) -> Self:
        return binary.add(other, self)

    def __sub__(self, other: Self | Scalar, /) -> Self:
        return binary.sub(self, other)

    def __rsub__(self, other: Self | Scalar, /) -> Self:
        return binary.sub(other, self)

    def __mul__(self, other: Self | Scalar, /) -> Self:
        return binary.mul(self, other)

    def __rmul__(self, other: Self | Scalar, /) -> Self:
        return binary.mul(other, self)

    def __truediv__(self, other: Self | Scalar, /) -> Self:
        return binary.truediv(self, other)

    def __rtruediv__(self, other: Self | Scalar, /) -> Self:
        return binary.truediv(other, self)

    def __floordiv__(self, other: Self | Scalar, /) -> Self:
        return binary.floordiv(self, other)

    def __rfloordiv__(self, other: Self | Scalar, /) -> Self:
        return binary.floordiv(other, self)

    def __mod__(self, other: Self | Scalar, /) -> Self:
        return binary.mod(self, other)

    def __rmod__(self, other: Self | Scalar, /) -> Self:
        return binary.mod(other, self)

    def __pow__(self, other: Self | Scalar, /) -> Self:
        return binary.pow(self, other)

    def __rpow__(self, other: Self | Scalar, /) -> Self:
        return binary.pow(other, self)

    # Matrix multiplication

    def __matmul__(self, other: Self, /) -> Self:
        raise NotImplementedError

    def __rmatmul__(self, other: Self, /) -> Self:
        raise NotImplementedError

    # Bitwise operators

    def __invert__(self, /) -> Self:
        return unary.invert(self)

    def __and__(self, other: Self | Scalar, /) -> Self:
        return binary.and_(self, other)

    def __rand__(self, other: Self | Scalar, /) -> Self:
        return binary.and_(other, self)

    def __or__(self, other: Self | Scalar, /) -> Self:
        return binary.or_(self, other)

    def __ror__(self, other: Self | Scalar, /) -> Self:
        return binary.or_(other, self)

    def __xor__(self, other: Self | Scalar, /) -> Self:
        return binary.xor(self, other)

    def __rxor__(self, other: Self | Scalar, /) -> Self:
        return binary.xor(other, self)

    def __lshift__(self, other: Self | Scalar, /) -> Self:
        return binary.lshift(self, other)

    def __rlshift__(self, other: Self | Scalar, /) -> Self:
        return binary.lshift(other, self)

    def __rshift__(self, other: Self | Scalar, /) -> Self:
        return binary.rshift(self, other)

    def __rrshift__(self, other: Self | Scalar, /) -> Self:
        return binary.rshift(other, self)

    # Comparison operators

    def __lt__(self, other: Self | Scalar, /) -> Self:
        return binary.lt(self, other)

    def __le__(self, other: Self | Scalar, /) -> Self:
        return binary.le(self, other)

    def __gt__(self, other: Self | Scalar, /) -> Self:
        return binary.gt(self, other)

    def __ge__(self, other: Self | Scalar, /) -> Self:
        return binary.ge(self, other)

    def __eq__(self, other: Self | Scalar, /) -> Self:  # type: ignore[override]
        return binary.eq(self, other)

    def __ne__(self, other: Self | Scalar, /) -> Self:  # type: ignore[override]
        return binary.ne(self, other)

    ## Unimplemented protocol members ##

    def __getitem__(
        self,
        indices: AxisIndices[np.ndarray] | tuple[AxisIndices[np.ndarray], ...],
    ) -> Self:
        raise NotImplementedError

    def equals(self, other: Self) -> bool:
        raise NotImplementedError


type AnyLazyFrameLabeledArray = LazyFrameLabeledArray[Any, Any]

# Register the operations that dispatch on the array class.
unary.register_operations(LazyFrameLabeledArray)
binary.register_operations(LazyFrameLabeledArray)
operation_align.register(LazyFrameLabeledArray, align)
