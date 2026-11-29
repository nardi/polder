from __future__ import annotations

import math
import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Self, cast, overload

import array_api_compat
import numpy as np
from narwhals import Expr

import polder.eager.binary as binary
import polder.eager.data_types as data_types
import polder.eager.like as like
import polder.eager.map as map_module
import polder.eager.reductions as reductions
import polder.eager.unary as unary
import polder.operations.align as operation_align
from polder.eager.align import align
from polder.eager.labels import Labels
from polder.eager.pivot import pivot, unpivot
from polder.eager.value_array import index_axis, namespace_of
from polder.exceptions import UnlabeledAxisError
from polder.numpy_protocol.mixin import NumpyProtocolMixin
from polder.protocols.array import (
    AnyDataFrame,
    ArrayAxisIndices,
    AxisIndices,
    FrameLabeledArray,
)
from polder.protocols.value_array import Scalar, ValueArray, ValueNamespace
from polder.utils.indexer import indexermethod


def _concrete_positions(index: Any) -> np.ndarray:
    """Convert an index array to a NumPy array of integer positions.

    The labels of the result depend on the positions, so the index must have concrete
    values. A boolean array selects the positions of its `True` entries. The labels of a
    traced array are not known during tracing, so such an index raises an error."""
    try:
        array = np.asarray(index)
    except TypeError as error:
        raise TypeError(
            "An index array must have concrete values, because the labels of the "
            "result depend on it. An array that is traced by `jax.jit` is not "
            "concrete."
        ) from error
    if array.ndim != 1:
        raise IndexError(
            "An index array must have one dimension, but it has "
            f"{array.ndim} dimensions."
        )
    if array.dtype == np.bool_:
        return np.flatnonzero(array)
    if not np.issubdtype(array.dtype, np.integer):
        raise TypeError(
            f"An index array must have integers or booleans, not {array.dtype}."
        )
    return array


def _contiguous_slice(positions: np.ndarray, *, increasing: bool) -> slice | None:
    """Return the slice that selects the same entries as `positions`, or `None` when no
    such slice exists.

    A slice of a NumPy array is a view and does not copy the values. The positions of a
    filter increase, so one comparison of the first and the last position is enough for
    them. Other positions need a check of each step."""
    count = len(positions)
    if count == 0:
        return slice(0, 0)
    first, last = int(positions[0]), int(positions[-1])
    if last - first + 1 != count:
        return None
    if not increasing and not np.all(np.diff(positions) == 1):
        return None
    return slice(first, last + 1)


def _expand_ellipsis(indices: tuple[Any, ...], n_axes: int) -> tuple[Any, ...]:
    """Replace an `...` in an index tuple by the `slice(None)` entries that fill the
    remaining axes."""
    positions = [i for i, index in enumerate(indices) if index is Ellipsis]
    if not positions:
        return indices
    if len(positions) > 1:
        raise IndexError("An index can have only one ellipsis.")
    n_consumed = sum(
        1 for index in indices if index is not None and index is not Ellipsis
    )
    fill = (slice(None),) * max(n_axes - n_consumed, 0)
    (position,) = positions
    return indices[:position] + fill + indices[position + 1 :]


@dataclass(frozen=True, eq=False, slots=True)
class EagerFrameLabeledArray[LabelFrameT: AnyDataFrame, ValueArrayT: ValueArray](
    NumpyProtocolMixin, FrameLabeledArray[LabelFrameT, ValueArrayT]
):
    """The array-backed implementation of the protocol, resolving every operation
    immediately.

    The values are held in a real array following the array API, with tested support for
    NumPy, JAX and `array-api-strict`, and the labels are held as Narwhals DataFrames.
    This implementation supports the full protocol. It is immutable, so every operation
    returns a new array, and it is registered as a JAX pytree so it can be traced and
    differentiated.

    Prefer the `from_values_and_labels` function in the top-level package over
    constructing this class directly.
    """

    _labels: Labels[LabelFrameT]
    _values: ValueArrayT

    @classmethod
    def from_values_and_labels(
        cls, values: ValueArrayT, labels: Sequence[LabelFrameT | None]
    ) -> Self:
        """Construct an eager array from a value array and one label frame per axis."""
        return cls(Labels(labels), values)

    def __post_init__(self):
        # Check that we have the correct label container.
        assert isinstance(self._labels, Labels)
        # Check that the value array's shape is determined.
        assert all(isinstance(n, int) for n in self._values.shape)
        # Check that the labels and values have the same shape.
        labels_shape = tuple(
            len(labels) if labels is not None else 1 for labels in self._labels
        )
        assert labels_shape == self._values.shape

    @cached_property
    def array_namespace(self) -> ValueNamespace[ValueArrayT]:
        return namespace_of(self._values)

    @overload
    def labels(self, axis: int) -> LabelFrameT | None: ...

    @overload
    def labels(self, axis: slice | None = None) -> tuple[LabelFrameT | None, ...]: ...

    def labels(
        self, axis: int | slice | None = None
    ) -> LabelFrameT | None | tuple[LabelFrameT | None, ...]:
        """Return the label frame for a single axis, or all axes.

        With an integer axis, the frame for that axis is returned, or None if the axis is
        unlabeled. With a slice or None, a tuple with one frame (or None) per axis is
        returned."""
        if axis is None:
            axis = slice(None)
        return self._labels[axis]

    @indexermethod
    def values(self, *indices: ArrayAxisIndices[ValueArrayT]) -> ValueArrayT:
        """Return the underlying value array, optionally indexed.

        Called with no arguments it returns the whole array. It can also be subscripted,
        as in `array.values[0]`, to index the values directly and possibly avoid a copy."""
        return self._values[indices or ...]

    def shape(self) -> tuple[int, ...]:
        """The shape of the array, as a tuple with one size per axis."""
        # The validity of the shape is checked during __post_init__.
        return cast(tuple[int, ...], self._values.shape)

    @property
    def ndim(self) -> int:
        """The number of dimensions of the array."""
        return len(self._labels)

    @property
    def device(self) -> Any:
        """The device of the values. Under `jax.jit`, the device of a traced array is not
        known and the value is `None`."""
        return array_api_compat.device(self._values)

    def size(self) -> int:
        """The number of entries of the array, which is the product of its shape."""
        return math.prod(self.shape())

    def dtype(self) -> Any:
        """The data type of the entries, as a data type of the array library."""
        return self._values.dtype

    @property
    def T(self) -> Self:
        """The transpose of an array with two dimensions."""
        if self.ndim != 2:
            raise ValueError(
                f"`T` needs an array with 2 dimensions, but this array has {self.ndim}. "
                "Use `mT` to swap the last two axes."
            )
        return self.mT

    @property
    def mT(self) -> Self:
        """The array with its last two axes swapped. It needs at least two dimensions."""
        if self.ndim < 2:
            raise ValueError(
                f"`mT` needs an array with at least 2 dimensions, but this array has "
                f"{self.ndim}."
            )
        *stack, second_last, last = self._labels
        values = self.array_namespace.matrix_transpose(self._values)
        return type(self)(Labels((*stack, last, second_last)), values)

    def _scalar(self, name: str) -> Any:
        """Return the values of an array with zero dimensions, for a conversion to a
        Python scalar of the type `name`. The type of the values depends on the array
        library, so the result has the type `Any`."""
        if self.ndim != 0:
            raise TypeError(
                f"Only an array with 0 dimensions can be converted to a Python {name}, "
                f"but this array has {self.ndim}."
            )
        return self._values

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

    def __getitem__(
        self, indices: AxisIndices[ValueArrayT] | tuple[AxisIndices[ValueArrayT], ...]
    ) -> Self:
        xp = self.array_namespace

        if not isinstance(indices, tuple):
            indices = (indices,)
        indices = _expand_ellipsis(indices, len(self._labels))

        labels = list(self._labels)
        values = self._values

        # Index each axis one-by-one.
        n_removed_axes = 0
        for i, idx in enumerate(indices):
            # If we have removed some axes, later ones will shift to the left,
            # so we have to compensate for this in the indexing.
            j = i - n_removed_axes
            value_idx: Any

            # If the index is None, we want to add an unlabeled axis.
            if idx is None:
                labels.insert(j, None)
                value_idx = None

            # If we are indexing with a mapping, filter the axis labels and
            # remove the filtered columns. Then use the result to index the
            # values.
            elif isinstance(idx, Mapping):
                axis_labels = labels[j]
                if axis_labels is None:
                    raise UnlabeledAxisError(
                        "Cannot index an unlabeled axis with a mapping."
                    )
                filtered_axis_labels = axis_labels.with_row_index(
                    "__value_index"
                ).filter(**idx)
                unfiltered_columns = [
                    col for col in axis_labels.columns if col not in idx
                ]
                if unfiltered_columns:
                    labels[j] = filtered_axis_labels.select(unfiltered_columns)
                    positions = filtered_axis_labels["__value_index"].to_numpy()
                    value_idx = _contiguous_slice(positions, increasing=True)
                    if value_idx is None:
                        value_idx = positions
                else:
                    # If there are no unfiltered columns left, remove the axis
                    # entirely.
                    labels.pop(j)
                    n_removed_axes += 1
                    value_idx = filtered_axis_labels["__value_index"].item()

            # If we are indexing with an Expr, filter the axis labels and then
            # use the result to index the values.
            elif isinstance(idx, Expr):
                axis_labels = labels[j]
                if axis_labels is None:
                    raise UnlabeledAxisError(
                        "Cannot index an unlabeled axis with an expression."
                    )
                filtered_axis_labels = axis_labels.with_row_index(
                    "__value_index"
                ).filter(idx)
                labels[j] = filtered_axis_labels.select(axis_labels.columns)
                positions = filtered_axis_labels["__value_index"].to_numpy()
                value_idx = _contiguous_slice(positions, increasing=True)
                if value_idx is None:
                    value_idx = positions

            # If we have a single-valued numerical indexer, indexing the values
            # will lower the array by 1 dimension, so remove the axis in the
            # labels as well.
            elif isinstance(idx, (int, np.integer)):
                labels.pop(j)
                n_removed_axes += 1
                value_idx = int(idx)

            # If we have a numerical indexer (int array or slice) we index
            # both labels and values with the indexer.
            else:
                axis_labels = labels[j]
                if axis_labels is None:
                    # For unlabeled axes, we only allow indexing with `:`.
                    idx_is_full_slice = isinstance(idx, slice) and idx == slice(None)
                    if not idx_is_full_slice:
                        raise UnlabeledAxisError(
                            "Cannot index an unlabeled axis with a multi-valued "
                            "indexer."
                        )
                    value_idx = idx
                elif isinstance(idx, slice):
                    if idx != slice(None):
                        labels[j] = axis_labels[idx, :]
                    value_idx = idx
                else:
                    # An array of positions, or a mask. The labels of the result depend
                    # on the positions, so they must be concrete.
                    positions = _concrete_positions(idx)
                    labels[j] = axis_labels[positions, :]
                    value_idx = _contiguous_slice(positions, increasing=False)
                    if value_idx is None:
                        value_idx = positions

            if not (isinstance(value_idx, slice) and value_idx == slice(None)):
                values = index_axis(xp, values, j, value_idx)

        return self.from_values_and_labels(values, labels)

    def equals(self, other: Self, /) -> bool:
        return binary.equals(self, other)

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
        return binary.matmul(self, other)

    def __rmatmul__(self, other: Self, /) -> Self:
        return binary.matmul(other, self)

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


# If JAX is installed, register as pytree.
try:
    from jax.tree_util import register_dataclass

    register_dataclass(
        EagerFrameLabeledArray, data_fields=["_values"], meta_fields=["_labels"]
    )
except ImportError:
    pass


type AnyEagerFrameLabeledArray = EagerFrameLabeledArray[Any, Any]

# Register the operations that dispatch on the array class.
unary.register_operations(EagerFrameLabeledArray)
data_types.register_operations(EagerFrameLabeledArray)
like.register_operations(EagerFrameLabeledArray)
binary.register_operations(EagerFrameLabeledArray)
map_module.register_operations(EagerFrameLabeledArray)
reductions.register_operations(EagerFrameLabeledArray)
operation_align.register(EagerFrameLabeledArray, align)
