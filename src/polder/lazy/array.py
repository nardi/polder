from __future__ import annotations

import dataclasses
import math
import operator
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property
from types import EllipsisType, ModuleType
from typing import Any, Self, cast, overload

import narwhals as nw
import numpy as np

import polder.lazy.axes as axes
import polder.lazy.binary as binary
import polder.lazy.combine as combine
import polder.lazy.data_types as data_types
import polder.lazy.difference as difference
import polder.lazy.products as products
import polder.lazy.reductions as reductions
import polder.lazy.unary as unary
import polder.operations.align as operation_align
from polder.config import use_eager_evaluation_for_lazy_arrays
from polder.lazy.align import align
from polder.lazy.axes import swap_axes
from polder.lazy.checks import raise_failed_checks
from polder.lazy.compare import equals
from polder.lazy.dtypes import numpy_dtype
from polder.lazy.frames import as_lazy, collect_frames, with_index
from polder.lazy.indexing import getitem
from polder.lazy.pivot import pivot, unpivot
from polder.numpy_protocol.mixin import NumpyProtocolMixin
from polder.protocols.array import ArrayAxisIndices, AxisIndices, FrameLabeledArray
from polder.protocols.value_array import Scalar, ValueArray
from polder.utils.indexer import indexermethod

type AnyExternalFrame = nw.DataFrame[Any]


def _create_index_df(shape: Sequence[int], frame_ns: ModuleType):
    n_dims = len(shape)
    if n_dims == 0:
        # A frame without columns has no rows, so a placeholder column gives the one row.
        return nw.from_dict({"__placeholder": [0]}, backend=frame_ns)
    indices = np.indices(shape, dtype=np.int64).reshape((n_dims), -1).T
    # The columns are passed one at a time. A square matrix has no clear orientation for
    # `from_numpy`, which happens when the number of entries equals the number of axes.
    return nw.from_dict(
        {f"__index{i}": indices[:, i] for i in range(n_dims)}, backend=frame_ns
    )


def _shape_from_frame(shape: nw.DataFrame[Any], n_dims: int) -> tuple[int, ...]:
    """Read the shape from a collected shape frame.

    Raises:
        ValueError: If an axis has no size or more than one size. That happens when an
            operation combined axes of different sizes."""
    shape = shape.sort("axis")
    axes = shape["axis"].to_list()
    sizes = shape["size"].to_list()
    if axes != list(range(n_dims)) or any(size is None for size in sizes):
        raise ValueError("Array has invalid shape")
    return tuple(sizes)


def _shape_frame(shape: Sequence[int], frame_ns: ModuleType):
    """Create the shape frame, with one row for each axis."""
    n_dims = len(shape)
    return nw.from_dict(
        {
            "axis": np.arange(n_dims, dtype=np.int64),
            "size": np.array(shape, dtype=np.int64),
        },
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
    `value` column. An array with zero dimensions has a placeholder column in the place
    of the index columns."""
    _shape: InternalFrameT
    """The shape of the array. Because the values are lazily computed, this is a
    separate computation that guarantees the validity of the array. This is a
    table with two columns, `axis` and `size`."""
    _n_dims: int
    """The number of dimensions of the array."""
    _frame_ns: ModuleType
    """The native namespace used to construct Narwhals DataFrames."""
    _checks: tuple[InternalFrameT, ...] = field(default=())
    """The conditions that depend on data, which the methods that compute the array
    evaluate. See `polder.lazy.checks`."""
    _lazy_backend: Any = field(default=None)
    """The backend of the lazy frames, or `None` for the backend of the label frames."""

    def _replace(self, **changes: Any) -> Self:
        """Return a copy with other values for some fields. An operation uses this so that
        the fields that it does not change, such as the checks, stay in the result."""
        return dataclasses.replace(self, **changes)

    @staticmethod
    def maybe_lazy(frame: AnyExternalFrame, lazy_backend: Any = None) -> Any:
        """Return a lazy frame, or the unchanged frame when eager evaluation is
        configured. The result type depends on that runtime setting, so the return
        type is `Any`.

        Args:
            frame: The frame to convert.
            lazy_backend: The backend of the lazy frame, as `frame.lazy(backend=...)`
                accepts it. `None` keeps the backend of the frame."""
        if use_eager_evaluation_for_lazy_arrays():
            return frame
        return (
            frame.lazy() if lazy_backend is None else frame.lazy(backend=lazy_backend)
        )

    def _lazy(self, frame: AnyExternalFrame) -> Any:
        """Convert a new frame to a lazy frame of the backend of this array."""
        return self.maybe_lazy(frame, self._lazy_backend)

    @classmethod
    def from_values_and_labels(
        cls,
        values: ValueArray,
        labels: Sequence[ExternalFrameT | None],
        *,
        lazy_backend: Any = None,
    ) -> LazyFrameLabeledArray[ExternalFrameT, Any]:
        """Construct a lazy array from a value array and one label frame per axis.

        The values are converted to NumPy and stored in long format, with one row per
        element. Complex-valued arrays are not supported. Prefer the
        `from_values_and_labels` function in the top-level package, passing
        `implementation=LAZY`, over constructing this class directly.

        The frames are created with the backend of the label frames and then converted with
        `lazy(backend=lazy_backend)`, so a backend that only has lazy frames can be
        selected."""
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
        shape_frame = cls.maybe_lazy(_shape_frame(values.shape, frame_ns), lazy_backend)
        values_frame = cls.maybe_lazy(
            _create_index_df(values.shape, frame_ns).with_columns(
                value=values.reshape((-1,))
            ),
            lazy_backend,
        )
        indexed_labels = tuple(
            cls.maybe_lazy(with_index(axis_labels, "__index"), lazy_backend)
            if axis_labels is not None
            else None
            for axis_labels in labels
        )

        return LazyFrameLabeledArray(
            indexed_labels,
            values_frame,
            shape_frame,
            n_dims,
            frame_ns,
            (),
            lazy_backend,
        )

    @classmethod
    def from_frame(
        cls,
        frame: ExternalFrameT,
        *,
        value_column: str = "value",
        lazy_backend: Any = None,
    ) -> LazyFrameLabeledArray[ExternalFrameT, Any]:
        """Construct a one-dimensional lazy array from a single frame in long format.

        The `value_column` holds the values and the remaining columns become the labels of
        the single axis. Prefer the `from_frame` function in the top-level package over
        constructing this class directly."""
        frame_ns = frame.implementation.to_native_namespace()

        # An array created from a frame will always be 1-dimensional.
        n_dims = 1
        shape = cls.maybe_lazy(_shape_frame((len(frame),), frame_ns), lazy_backend)

        # Split the frame into labels and values, addding an index to each.
        labels = (
            cls.maybe_lazy(
                with_index(frame.select(nw.exclude(value_column)), "__index"),
                lazy_backend,
            ),
        )
        values = cls.maybe_lazy(
            with_index(
                frame.select(value_column).rename({value_column: "value"}), "__index0"
            ),
            lazy_backend,
        )

        return LazyFrameLabeledArray(
            labels, values, shape, n_dims, frame_ns, (), lazy_backend
        )

    @cached_property
    def _validated(self) -> bool:
        """Evaluate the checks of the array one time. The result is `True` when they
        passed, and the first failed check raises its error."""
        raise_failed_checks(self._checks)
        return True

    @indexermethod
    def values(self, *indices: ArrayAxisIndices[np.ndarray]) -> np.ndarray:
        """Resolve the lazy computation and return the values as a NumPy array.

        The value frame is collected with the flat position of each entry. The positions
        and the values are placed in an array of the shape of the array, regardless of the
        underlying DataFrame backend. A subscript, as in `array.values[0]`, filters the
        value frame on the selected positions before the collect, so only the selected
        entries are collected. A subscript has at most one array as index. This is where
        pending lazy work is actually performed."""
        return self._collect_values(indices)

    def _collect_values(self, indices: tuple[Any, ...]) -> np.ndarray:
        """Collect the values, with the entries that `indices` select.

        Without an index, the value frame and the shape frame are collected together."""
        self._validated
        if self._n_dims == 0:
            collected_values, _ = collect_frames([self._values, self._shape])
            return collected_values["value"].to_numpy().reshape(())

        index_columns = [f"__index{axis}" for axis in range(self._n_dims)]
        selection = None
        if indices:
            shape = tuple(self.shape())
            selection = _Selection.create(indices, shape)
            if selection is None:
                # An index that the filter does not support selects from the whole array.
                return self._collect_values(())[indices]
            frame = as_lazy(self._values)
            for axis, positions in enumerate(selection.positions):
                if positions is not None:
                    frame = frame.filter(
                        nw.col(index_columns[axis]).is_in(positions.tolist())
                    )
            collected = frame.select(*index_columns, "value").collect()
            selected_shape = selection.selected_shape(shape)
        else:
            collected, collected_shape = collect_frames([
                as_lazy(self._values).select(*index_columns, "value"),
                self._shape,
            ])
            shape = selected_shape = _shape_from_frame(collected_shape, self._n_dims)

        flat = np.zeros(len(collected), dtype=np.int64)
        stride = 1
        for axis in reversed(range(self._n_dims)):
            index = collected[index_columns[axis]].to_numpy().astype(np.int64)
            if selection is not None and selection.positions[axis] is not None:
                # Translate the positions in the array to the positions in the selection.
                lookup = np.full(shape[axis], -1, dtype=np.int64)
                lookup[selection.positions[axis]] = np.arange(selected_shape[axis])
                index = lookup[index]
            if len(index) and (index.min() < 0 or index.max() >= selected_shape[axis]):
                raise ValueError("Array has indices outside of its shape")
            flat += index * stride
            stride *= selected_shape[axis]

        entries = collected["value"]
        total = math.prod(selected_shape)
        # An entry is missing when no row has its position, and a null value is a missing
        # entry too. A position that more than one row has is a repeated entry. A pandas
        # column has no null that differs from NaN, so a NaN value is not a missing entry.
        counts = np.bincount(flat, minlength=total)
        has_null = (
            not collected.implementation.is_pandas_like() and entries.is_null().any()
        )
        if len(collected) != total or has_null or (len(counts) and counts.max() > 1):
            raise ValueError("Array has indices for which no value is stored")
        numpy_entries = entries.to_numpy()
        values = np.empty(total, dtype=numpy_entries.dtype)
        values[flat] = numpy_entries
        values = values.reshape(selected_shape)
        return selection.apply(values) if selection is not None else values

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
        self._validated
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
        self._validated
        return self._evaluated_shape

    @cached_property
    def _evaluated_shape(self) -> Sequence[int]:
        if self._n_dims == 0:
            return ()
        return _shape_from_frame(as_lazy(self._shape).collect(), self._n_dims)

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
        computations, and store the results in a new lazy array.

        The frames are collected together when the backend can share the common parts of
        their plans. The checks of the array are evaluated first, so a failed check raises
        its error here, and the result has no checks."""
        self._validated
        labeled = [frame for frame in self._indexed_labels if frame is not None]
        collected = iter(collect_frames([*labeled, self._values, self._shape]))
        indexed_labels = tuple(
            self.maybe_lazy(next(collected), self._lazy_backend)
            if frame is not None
            else None
            for frame in self._indexed_labels
        )
        values = self.maybe_lazy(next(collected), self._lazy_backend)
        shape = self.maybe_lazy(next(collected), self._lazy_backend)
        return self._replace(
            _indexed_labels=indexed_labels, _values=values, _shape=shape, _checks=()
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
        return products.matmul(self, other)

    def __rmatmul__(self, other: Self, /) -> Self:
        return products.matmul(other, self)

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
        return getitem(self, indices)

    def equals(self, other: Self) -> bool:
        return equals(self, other)


type AnyLazyFrameLabeledArray = LazyFrameLabeledArray[Any, Any]

# Register the operations that dispatch on the array class.
unary.register_operations(LazyFrameLabeledArray)
axes.register_operations(LazyFrameLabeledArray)
combine.register_operations(LazyFrameLabeledArray)
difference.register_operations(LazyFrameLabeledArray)
binary.register_operations(LazyFrameLabeledArray)
products.register_operations(LazyFrameLabeledArray)
reductions.register_operations(LazyFrameLabeledArray)
data_types.register_operations(LazyFrameLabeledArray)
operation_align.register(LazyFrameLabeledArray, align)


@dataclass(frozen=True)
class _Selection:
    """The entries that an index of `values[...]` selects.

    An axis with positions is filtered, and the other axes stay as they are. The index
    supports integers, slices, one one-dimensional integer or boolean array, `None` and
    `...`. An array is orthogonal, and it must not repeat a position."""

    positions: list[np.ndarray | None]
    """The selected positions along each axis, in the order of the result, or `None` for
    an axis that is not filtered."""
    removed: list[int]
    """The axes that an integer index removes."""
    inserted: list[int]
    """The positions of the axes that `None` inserts in the result."""

    @staticmethod
    def create(indices: tuple[Any, ...], shape: tuple[int, ...]) -> _Selection | None:
        """Create the selection, or return `None` when the index is not supported."""
        n_axes = len(shape)
        entries = list(indices)
        if sum(entry is Ellipsis for entry in entries) > 1:
            return None
        consumed = sum(1 for e in entries if e is not None and e is not Ellipsis)
        if Ellipsis in [e for e in entries if isinstance(e, EllipsisType)]:
            at = next(i for i, e in enumerate(entries) if e is Ellipsis)
            entries[at : at + 1] = [slice(None)] * (n_axes - consumed)
        positions: list[np.ndarray | None] = [None] * n_axes
        removed: list[int] = []
        inserted: list[int] = []
        axis = 0
        output_axis = 0
        n_arrays = 0
        for entry in entries:
            if entry is None:
                inserted.append(output_axis)
                output_axis += 1
                continue
            if axis >= n_axes:
                return None
            if isinstance(entry, (int, np.integer)):
                position = int(entry)
                if not -shape[axis] <= position < shape[axis]:
                    return None
                positions[axis] = np.array([position % shape[axis]])
                removed.append(axis)
            elif isinstance(entry, slice):
                if entry != slice(None):
                    positions[axis] = np.arange(shape[axis])[entry]
                output_axis += 1
            else:
                array = np.asarray(entry)
                n_arrays += 1
                if array.ndim != 1 or n_arrays > 1:
                    return None
                selected = np.arange(shape[axis])[array]
                if len(np.unique(selected)) != len(selected):
                    return None
                positions[axis] = selected
                output_axis += 1
            axis += 1
        return _Selection(positions, removed, inserted)

    def selected_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        """The shape of the selected entries before the axes are removed or inserted."""
        return tuple(
            len(positions) if positions is not None else size
            for positions, size in zip(self.positions, shape, strict=True)
        )

    def apply(self, selected: np.ndarray) -> np.ndarray:
        """Remove the axes of integer indices and insert the axes of `None`."""
        result = selected.reshape([
            size for axis, size in enumerate(selected.shape) if axis not in self.removed
        ])
        for output_axis in self.inserted:
            result = np.expand_dims(result, output_axis)
        return result
