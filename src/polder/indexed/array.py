"""An array that keeps its chunks and postpones the gathers of its values.

An `IndexedArray` follows the array API. It holds a tuple of arrays, the chunks, which
are concatenated along one axis, the chunk axis. Each axis can also have a map, which is
an array of positions that is not applied yet. A map on a non-chunk axis refers to the
positions in each chunk. A map on the chunk axis refers to the positions in the
concatenation of all chunks.

An index with slices, integers or `None` is applied to the chunks as a view. An index
with an integer array only changes a map, and two maps combine into one map, so a chain
of reorders gathers the values one time. The gather happens in `compute`, or earlier in
an operation that needs the values in order.

The module `polder.indexed` does not import other modules of polder."""

from __future__ import annotations

import math
import operator
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Self

import numpy as np
from array_api_compat import array_namespace

from polder.indexed import config

type Map = np.ndarray | None
"""The positions of an axis that are not applied yet, or `None` for all positions."""


def is_integer_array(value: Any) -> bool:
    """Whether a value is an array of integers or booleans, in any array library."""
    dtype = getattr(value, "dtype", None)
    if dtype is None or not hasattr(value, "shape"):
        return False
    return np.dtype(np.asarray(value).dtype).kind in "iub"


def to_positions(index: Any, size: int) -> np.ndarray:
    """Convert an integer array or a boolean mask to an array of non-negative positions
    along an axis of `size` entries.

    Raises:
        IndexError: If a position is outside of the axis.
    """
    array = np.asarray(index)
    if array.dtype == np.bool_:
        if array.shape != (size,):
            raise IndexError(
                f"The boolean index has the shape {array.shape}, but the axis has "
                f"{size} entries."
            )
        return np.flatnonzero(array).astype(np.int64)
    array = array.astype(np.int64)
    if array.size and (array.min() < -size or array.max() >= size):
        raise IndexError(f"An index is outside of an axis with {size} entries.")
    return np.where(array < 0, array + size, array)


def concatenate(xp: Any, arrays: Sequence[Any], axis: int) -> Any:
    """Concatenate arrays along an axis. One array is returned as it is."""
    return arrays[0] if len(arrays) == 1 else xp.concat(list(arrays), axis=axis)


def slice_axis(array: Any, axis: int, index: slice) -> Any:
    """Slice one axis of an array and keep all other axes."""
    return array[(slice(None),) * axis + (index, ...)]


class IndexedArray:
    """An array of chunks with pending gathers. See the module docstring."""

    __slots__ = ("__weakref__", "_chunk_axis", "_chunks", "_maps", "_xp")
    # NumPy defers a binary operator to an operand that has a higher priority and the
    # reflected operator, so `numpy_array + indexed_array` calls this class.
    __array_priority__ = 1000
    __hash__ = None  # type: ignore[assignment]

    def __init__(self, buffers: Sequence[Any], chunk_axis: int = 0) -> None:
        """Create an array from buffers that have the same data type and the same
        lengths on all axes except `chunk_axis`.

        The buffers are not copied. The chunks are merged into one chunk when their mean
        length is below the limit in `polder.indexed.config`."""
        buffers = tuple(buffers)
        if not buffers:
            raise ValueError("An `IndexedArray` needs at least one buffer.")
        xp = array_namespace(*buffers)
        ndim = buffers[0].ndim
        if any(buffer.ndim != ndim for buffer in buffers):
            raise ValueError("The buffers must have the same number of dimensions.")
        if any(buffer.dtype != buffers[0].dtype for buffer in buffers):
            raise ValueError("The buffers must have the same data type.")
        if ndim == 0:
            if len(buffers) != 1:
                raise ValueError("An array with zero dimensions has one buffer.")
            axis = None
        else:
            if not -ndim <= chunk_axis < ndim:
                raise IndexError(f"The chunk axis {chunk_axis} is out of range.")
            axis = chunk_axis % ndim
            others = [i for i in range(ndim) if i != axis]
            if any(
                buffer.shape[i] != buffers[0].shape[i]
                for buffer in buffers
                for i in others
            ):
                raise ValueError(
                    "The buffers must have the same lengths on all axes except the "
                    "chunk axis."
                )
        self._set(buffers, axis, (None,) * ndim, xp)
        self._merge_short_chunks()

    def _set(
        self,
        chunks: tuple[Any, ...],
        chunk_axis: int | None,
        maps: tuple[Map, ...],
        xp: Any,
    ) -> None:
        """Set the fields. A chunk with no values is removed, except when all chunks
        have no values, because each chunk adds a call to each later operation."""
        _register_jax_pytree()
        if len(chunks) > 1 and chunk_axis is not None:
            kept = tuple(chunk for chunk in chunks if chunk.shape[chunk_axis] > 0)
            chunks = kept if kept else chunks[:1]
        self._chunks = chunks
        self._chunk_axis = chunk_axis
        self._maps = maps
        self._xp = xp

    @classmethod
    def _make(
        cls,
        chunks: tuple[Any, ...],
        chunk_axis: int | None,
        maps: tuple[Map, ...],
        xp: Any,
    ) -> Self:
        """Create an array from fields without checks."""
        result = object.__new__(cls)
        result._set(chunks, chunk_axis, maps, xp)
        return result

    @classmethod
    def wrap(cls, array: Any, chunk_axis: int = 0) -> Self:
        """Create an array with one chunk from an array of a buffer library."""
        return cls._make(
            (array,),
            chunk_axis if array.ndim else None,
            (None,) * array.ndim,
            array_namespace(array),
        )

    def merge_short_chunks(self) -> Self:
        """Return an array with one chunk when the mean length of the chunks is below
        the limit in `polder.indexed.config`. An array with pending maps is returned as
        it is."""
        if len(self._chunks) > 1 and not self.has_pending_maps:
            limit = config.min_chunk_length(self._xp)
            if self.size / len(self._chunks) < limit:
                whole = concatenate(self._xp, self._chunks, self._chunk_axis or 0)
                return type(self)._make(
                    (whole,), self._chunk_axis, self._maps, self._xp
                )
        return self

    def _merge_short_chunks(self) -> None:
        merged = self.merge_short_chunks()
        self._chunks = merged._chunks

    if TYPE_CHECKING:
        # The functions `_install_operators` defines, for the type checker.
        def __add__(self, other: Any, /) -> IndexedArray: ...
        def __sub__(self, other: Any, /) -> IndexedArray: ...
        def __mul__(self, other: Any, /) -> IndexedArray: ...
        def __truediv__(self, other: Any, /) -> IndexedArray: ...
        def __floordiv__(self, other: Any, /) -> IndexedArray: ...
        def __mod__(self, other: Any, /) -> IndexedArray: ...
        def __pow__(self, other: Any, /) -> IndexedArray: ...
        def __and__(self, other: Any, /) -> IndexedArray: ...
        def __or__(self, other: Any, /) -> IndexedArray: ...
        def __xor__(self, other: Any, /) -> IndexedArray: ...
        def __lshift__(self, other: Any, /) -> IndexedArray: ...
        def __rshift__(self, other: Any, /) -> IndexedArray: ...
        def __matmul__(self, other: Any, /) -> IndexedArray: ...
        def __eq__(self, other: Any, /) -> IndexedArray: ...  # ty: ignore[incompatible-method-override]
        def __ne__(self, other: Any, /) -> IndexedArray: ...  # ty: ignore[incompatible-method-override]
        def __lt__(self, other: Any, /) -> IndexedArray: ...
        def __le__(self, other: Any, /) -> IndexedArray: ...
        def __gt__(self, other: Any, /) -> IndexedArray: ...
        def __ge__(self, other: Any, /) -> IndexedArray: ...
        def __radd__(self, other: Any, /) -> IndexedArray: ...
        def __rsub__(self, other: Any, /) -> IndexedArray: ...
        def __rmul__(self, other: Any, /) -> IndexedArray: ...
        def __rtruediv__(self, other: Any, /) -> IndexedArray: ...
        def __rfloordiv__(self, other: Any, /) -> IndexedArray: ...
        def __rmod__(self, other: Any, /) -> IndexedArray: ...
        def __rpow__(self, other: Any, /) -> IndexedArray: ...
        def __rand__(self, other: Any, /) -> IndexedArray: ...
        def __ror__(self, other: Any, /) -> IndexedArray: ...
        def __rxor__(self, other: Any, /) -> IndexedArray: ...
        def __rlshift__(self, other: Any, /) -> IndexedArray: ...
        def __rrshift__(self, other: Any, /) -> IndexedArray: ...
        def __rmatmul__(self, other: Any, /) -> IndexedArray: ...
        def __neg__(self) -> IndexedArray: ...
        def __pos__(self) -> IndexedArray: ...
        def __abs__(self) -> IndexedArray: ...
        def __invert__(self) -> IndexedArray: ...

    # Properties -----------------------------------------------------------------

    @property
    def shape(self) -> tuple[int, ...]:
        """The shape after the pending maps."""
        first = self._chunks[0]
        return tuple(
            len(positions)
            if positions is not None
            else (
                sum(chunk.shape[axis] for chunk in self._chunks)
                if axis == self._chunk_axis
                else first.shape[axis]
            )
            for axis, positions in enumerate(self._maps)
        )

    @property
    def ndim(self) -> int:
        return len(self._maps)

    @property
    def size(self) -> int:
        return math.prod(self.shape)

    @property
    def dtype(self) -> Any:
        return self._chunks[0].dtype

    @property
    def device(self) -> Any:
        return getattr(self._chunks[0], "device", "cpu")

    @property
    def chunk_axis(self) -> int | None:
        """The axis along which the chunks are concatenated. It is `None` for an array
        with zero dimensions."""
        return self._chunk_axis

    @property
    def layout(self) -> tuple[int, ...]:
        """The lengths of the chunks along the chunk axis, after the pending maps. An
        array with a map on the chunk axis has one chunk. An array with zero dimensions
        has an empty layout."""
        if self._chunk_axis is None:
            return ()
        positions = self._maps[self._chunk_axis]
        if positions is not None:
            return (len(positions),)
        return tuple(chunk.shape[self._chunk_axis] for chunk in self._chunks)

    @property
    def has_pending_maps(self) -> bool:
        """Whether a gather of the values is pending."""
        return any(positions is not None for positions in self._maps)

    @property
    def mT(self) -> IndexedArray:
        return self.__array_namespace__().matrix_transpose(self)

    @property
    def T(self) -> IndexedArray:
        if self.ndim != 2:
            raise ValueError("`T` needs an array with 2 dimensions.")
        return self.mT

    @property
    def at(self) -> _At:
        """Functional updates. `array.at[index].set(values)` returns a new array."""
        return _At(self)

    def __array_namespace__(self, /, *, api_version: str | None = None) -> Any:
        from polder.indexed.namespace import namespace_for

        return namespace_for(self._xp)

    def __len__(self) -> int:
        return self.shape[0]

    def __repr__(self) -> str:
        return (
            f"IndexedArray(shape={self.shape}, dtype={self.dtype}, "
            f"chunk_axis={self._chunk_axis}, layout={self.layout})"
        )

    # Values ---------------------------------------------------------------------

    def applied(self, axes: set[int] | None = None) -> IndexedArray:
        """Return an array with the maps on `axes` applied, or on all axes.

        A map on a non-chunk axis is a gather on each chunk. A map on the chunk axis
        needs the concatenation of the chunks, so the result has one chunk."""
        selected = [
            axis
            for axis, positions in enumerate(self._maps)
            if positions is not None and (axes is None or axis in axes)
        ]
        if not selected:
            return self
        xp = self._xp
        chunks = self._chunks
        maps = list(self._maps)
        for axis in selected:
            if axis != self._chunk_axis:
                index = xp.asarray(maps[axis])
                chunks = tuple(xp.take(chunk, index, axis=axis) for chunk in chunks)
                maps[axis] = None
        if self._chunk_axis in selected:
            whole = concatenate(xp, chunks, self._chunk_axis)
            index = xp.asarray(maps[self._chunk_axis])
            chunks = (xp.take(whole, index, axis=self._chunk_axis),)
            maps[self._chunk_axis] = None
        return IndexedArray._make(chunks, self._chunk_axis, tuple(maps), xp)

    def with_layout(self, layout: tuple[int, ...]) -> IndexedArray:
        """Return an array without maps that has chunks with the lengths in `layout`."""
        result = self.applied()
        if result.layout == layout or self._chunk_axis is None:
            return result
        axis = self._chunk_axis
        whole = concatenate(self._xp, result._chunks, axis)
        chunks = []
        start = 0
        for length in layout:
            chunks.append(slice_axis(whole, axis, slice(start, start + length)))
            start += length
        return IndexedArray._make(tuple(chunks), axis, result._maps, self._xp)

    def has_same_structure(self, other: IndexedArray) -> bool:
        """Whether two arrays have equal maps and chunks with equal shapes, so that an
        operation can combine the chunks of both arrays one by one."""
        if self._chunk_axis != other._chunk_axis or self.shape != other.shape:
            return False
        if tuple(c.shape for c in self._chunks) != tuple(
            c.shape for c in other._chunks
        ):
            return False
        return all(
            (left is None and right is None)
            or (left is not None and right is not None and np.array_equal(left, right))
            for left, right in zip(self._maps, other._maps, strict=True)
        )

    def compute(self) -> Any:
        """Return one array of the buffer library, with all maps applied."""
        result = self.applied()
        if result._chunk_axis is None:
            return result._chunks[0]
        return concatenate(self._xp, result._chunks, result._chunk_axis)

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        return np.asarray(self.compute(), dtype=dtype)

    def __dlpack__(self, *args: Any, **kwargs: Any) -> Any:
        return self.compute().__dlpack__(*args, **kwargs)

    def __dlpack_device__(self) -> Any:
        return self.compute().__dlpack_device__()

    def to_device(self, device: Any, /, *, stream: Any = None) -> IndexedArray:
        result = self.applied()
        chunks = tuple(chunk.to_device(device) for chunk in result._chunks)
        return IndexedArray._make(chunks, result._chunk_axis, result._maps, self._xp)

    def __bool__(self) -> bool:
        return bool(self.compute())

    def __int__(self) -> int:
        return int(self.compute())

    def __float__(self) -> float:
        return float(self.compute())

    def __complex__(self) -> complex:
        return complex(self.compute())

    def __index__(self) -> int:
        return operator.index(self.compute())

    # Indexing -------------------------------------------------------------------

    def __getitem__(self, key: Any, /) -> IndexedArray:
        keys = key if isinstance(key, tuple) else (key,)
        keys = tuple(
            entry.compute() if isinstance(entry, IndexedArray) else entry
            for entry in keys
        )
        if not _is_supported_key(keys, self.ndim):
            # Advanced indexing with several arrays, a mask for several axes or a
            # scalar array has rules that depend on the positions of the entries.
            return IndexedArray.wrap(self.compute()[keys])

        consumed = sum(1 for entry in keys if entry is not None and entry is not ...)
        fill = [slice(None)] * (self.ndim - consumed)
        expanded: list[Any] = []
        for entry in keys:
            expanded.extend(fill if entry is ... else [entry])
        if not any(entry is ... for entry in keys):
            expanded.extend(fill)

        result = self
        axis = 0
        for entry in expanded:
            if entry is None:
                result = result._insert_axis(axis)
                axis += 1
            elif isinstance(entry, (int, np.integer)):
                result = result._select_integer(axis, int(entry))
            elif isinstance(entry, slice):
                result = result._select_slice(axis, entry)
                axis += 1
            else:
                result = result.select_positions(axis, entry)
                axis += 1
        return result

    def __setitem__(self, key: Any, value: Any, /) -> None:
        """Set entries in place. The array computes its values into one chunk first,
        because a pending gather cannot be written through."""
        whole = self.compute()
        if isinstance(value, IndexedArray):
            value = value.compute()
        if isinstance(key, IndexedArray):
            key = key.compute()
        whole[key] = value
        self._set((whole,), 0 if whole.ndim else None, (None,) * whole.ndim, self._xp)

    def _insert_axis(self, axis: int) -> IndexedArray:
        """Insert an axis of size 1 at `axis`."""
        chunks = tuple(self._xp.expand_dims(chunk, axis=axis) for chunk in self._chunks)
        maps = (*self._maps[:axis], None, *self._maps[axis:])
        if self._chunk_axis is None:
            chunk_axis = 0
        else:
            chunk_axis = self._chunk_axis + (1 if axis <= self._chunk_axis else 0)
        return IndexedArray._make(chunks, chunk_axis, maps, self._xp)

    def _select_integer(self, axis: int, index: int) -> IndexedArray:
        """Index an axis with an integer, which removes the axis."""
        size = self.shape[axis]
        if not -size <= index < size:
            raise IndexError(
                f"The index {index} is outside of axis {axis} with {size} entries."
            )
        positions = self._maps[axis]
        physical = index % size if positions is None else int(positions[index])
        before = (slice(None),) * axis
        if axis == self._chunk_axis:
            offset = 0
            for chunk in self._chunks:
                length = chunk.shape[axis]
                if physical < offset + length:
                    chunks = (chunk[(*before, physical - offset, ...)],)
                    break
                offset += length
        else:
            chunks = tuple(chunk[(*before, physical, ...)] for chunk in self._chunks)
        maps = (*self._maps[:axis], *self._maps[axis + 1 :])
        if not maps:
            chunk_axis = None
        elif self._chunk_axis is None or axis == self._chunk_axis:
            chunk_axis = 0
        else:
            chunk_axis = self._chunk_axis - (1 if axis < self._chunk_axis else 0)
        return IndexedArray._make(chunks, chunk_axis, maps, self._xp)

    def _select_slice(self, axis: int, index: slice) -> IndexedArray:
        """Index an axis with a slice."""
        size = self.shape[axis]
        start, stop, step = index.indices(size)
        if (start, stop, step) == (0, size, 1):
            return self
        maps = list(self._maps)
        positions = maps[axis]
        if positions is not None:
            maps[axis] = positions[index]
            return IndexedArray._make(
                self._chunks, self._chunk_axis, tuple(maps), self._xp
            )
        if axis != self._chunk_axis:
            chunks = tuple(slice_axis(chunk, axis, index) for chunk in self._chunks)
            return IndexedArray._make(chunks, self._chunk_axis, tuple(maps), self._xp)
        if step != 1:
            # A step is a gather that does not keep the chunks.
            return self.select_positions(axis, np.arange(start, stop, step))

        # The slice keeps a part of each chunk that it overlaps. Each part is a view.
        chunks_out = []
        offset = 0
        for chunk in self._chunks:
            length = chunk.shape[axis]
            low, high = max(start, offset), min(stop, offset + length)
            if low < high:
                piece = slice(low - offset, high - offset)
                chunks_out.append(slice_axis(chunk, axis, piece))
            offset += length
        if not chunks_out:
            chunks_out = [slice_axis(self._chunks[0], axis, slice(0, 0))]
        return IndexedArray._make(
            tuple(chunks_out), self._chunk_axis, tuple(maps), self._xp
        )

    def select_positions(self, axis: int, index: Any) -> IndexedArray:
        """Index an axis with an integer array or a boolean mask. The result only has a
        new map for the axis, so no value is copied."""
        positions = to_positions(index, self.shape[axis])
        current = self._maps[axis]
        maps = list(self._maps)
        maps[axis] = positions if current is None else current[positions]
        return IndexedArray._make(self._chunks, self._chunk_axis, tuple(maps), self._xp)

    def _assign(self, result: IndexedArray) -> IndexedArray:
        """Replace the contents of this array by the contents of `result`. The in-place
        operators use this method."""
        self._set(result._chunks, result._chunk_axis, result._maps, result._xp)
        return self


class _At:
    """The functional update of an array, as in `array_api_extra.at`."""

    def __init__(self, array: IndexedArray, key: Any = ...) -> None:
        self._array = array
        self._key = key

    def __getitem__(self, key: Any) -> _At:
        if isinstance(key, IndexedArray):
            key = key.compute()
        return _At(self._array, key)

    def _update(self, method: str, value: Any) -> IndexedArray:
        import array_api_extra as xpx

        if isinstance(value, IndexedArray):
            value = value.compute()
        whole = self._array.compute()
        result = getattr(xpx.at(whole, self._key), method)(value)
        return IndexedArray.wrap(result)

    def set(self, value: Any) -> IndexedArray:
        return self._update("set", value)

    def add(self, value: Any) -> IndexedArray:
        return self._update("add", value)

    def subtract(self, value: Any) -> IndexedArray:
        return self._update("subtract", value)

    def multiply(self, value: Any) -> IndexedArray:
        return self._update("multiply", value)

    def divide(self, value: Any) -> IndexedArray:
        return self._update("divide", value)

    def power(self, value: Any) -> IndexedArray:
        return self._update("power", value)

    def min(self, value: Any) -> IndexedArray:
        return self._update("min", value)

    def max(self, value: Any) -> IndexedArray:
        return self._update("max", value)


def _is_supported_key(keys: tuple[Any, ...], ndim: int) -> bool:
    """Whether a key has only entries that `IndexedArray` indexes without a gather of
    the values.

    These are integers, slices, `None`, at most one `...` and at most one array with one
    dimension. An array with an integer entry is not supported."""
    arrays = 0
    integers = 0
    ellipses = 0
    consumed = 0
    for entry in keys:
        if entry is ...:
            ellipses += 1
        elif entry is None:
            continue
        elif isinstance(entry, (int, np.integer)):
            integers += 1
            consumed += 1
        elif isinstance(entry, slice):
            consumed += 1
        elif is_integer_array(entry) and np.ndim(entry) == 1:
            arrays += 1
            consumed += 1
        else:
            return False
    return (
        ellipses <= 1 and arrays <= 1 and not (arrays and integers) and consumed <= ndim
    )


# Operators ----------------------------------------------------------------------

_BINARY_OPERATORS = {
    "add": "add",
    "sub": "subtract",
    "mul": "multiply",
    "truediv": "divide",
    "floordiv": "floor_divide",
    "mod": "remainder",
    "pow": "pow",
    "and": "bitwise_and",
    "or": "bitwise_or",
    "xor": "bitwise_xor",
    "lshift": "bitwise_left_shift",
    "rshift": "bitwise_right_shift",
    "matmul": "matmul",
}
_COMPARISON_OPERATORS = {
    "eq": "equal",
    "ne": "not_equal",
    "lt": "less",
    "le": "less_equal",
    "gt": "greater",
    "ge": "greater_equal",
}
_UNARY_OPERATORS = {
    "neg": "negative",
    "pos": "positive",
    "abs": "abs",
    "invert": "bitwise_invert",
}


def _namespace_function(array: IndexedArray, name: str) -> Any:
    return getattr(array.__array_namespace__(), name)


def _install_operators() -> None:
    """Define the operators of `IndexedArray`. Each operator calls the function of the
    namespace with the same meaning."""
    for short, name in _BINARY_OPERATORS.items():

        def forward(self, other, /, name=name):
            return _namespace_function(self, name)(self, other)

        def reflected(self, other, /, name=name):
            return _namespace_function(self, name)(other, self)

        def in_place(self, other, /, name=name):
            return self._assign(_namespace_function(self, name)(self, other))

        setattr(IndexedArray, f"__{short}__", forward)
        setattr(IndexedArray, f"__r{short}__", reflected)
        setattr(IndexedArray, f"__i{short}__", in_place)
    for short, name in _COMPARISON_OPERATORS.items():

        def compare(self, other, /, name=name):
            return _namespace_function(self, name)(self, other)

        setattr(IndexedArray, f"__{short}__", compare)
    for short, name in _UNARY_OPERATORS.items():

        def unary(self, /, name=name):
            return _namespace_function(self, name)(self)

        setattr(IndexedArray, f"__{short}__", unary)


_install_operators()


# JAX pytree ---------------------------------------------------------------------


class _StaticMaps:
    """The maps of an array as static data of a pytree. The hash and the comparison use
    the bytes of the maps, so `jax.jit` compiles again when a map has other positions."""

    def __init__(self, maps: tuple[Map, ...]) -> None:
        self.maps = maps
        self._key = tuple(
            None if positions is None else (positions.shape, positions.tobytes())
            for positions in maps
        )

    def __hash__(self) -> int:
        return hash(self._key)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _StaticMaps) and self._key == other._key


_jax_registered = False


def _register_jax_pytree() -> None:
    """Register `IndexedArray` as a JAX pytree when JAX is imported. The chunks are the
    children and the maps are static data. A traced function that receives an array
    with maps therefore gathers with constant positions."""
    global _jax_registered
    if _jax_registered or "jax" not in sys.modules:
        return
    _jax_registered = True
    import jax

    def flatten(array: IndexedArray) -> tuple[tuple[Any, ...], Any]:
        return array._chunks, (array._chunk_axis, _StaticMaps(array._maps), array._xp)

    def unflatten(auxiliary: Any, children: Any) -> IndexedArray:
        chunk_axis, static_maps, xp = auxiliary
        # The children can be placeholders during tree operations, so the fields are
        # assigned without checks.
        result = object.__new__(IndexedArray)
        result._chunks = tuple(children)
        result._chunk_axis = chunk_axis
        result._maps = static_maps.maps
        result._xp = xp
        return result

    jax.tree_util.register_pytree_node(IndexedArray, flatten, unflatten)
