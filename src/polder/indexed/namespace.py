"""The array API namespace of `IndexedArray`.

A function with a rule for chunks keeps the chunks and the maps. These are the
elementwise functions, the reductions, `take`, `concat` and the functions that change
the axes. Any other function of the array API computes its operands into arrays of the
buffer library, calls the function of that library and wraps the result in one chunk.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from polder.indexed.array import IndexedArray, concatenate, is_integer_array

_UNARY = (
    "abs acos acosh asin asinh atan atanh bitwise_invert ceil conj cos cosh exp expm1 "
    "floor imag isfinite isinf isnan log log1p log2 log10 logical_not negative "
    "positive real reciprocal round sign signbit sin sinh square sqrt tan tanh trunc "
    "astype zeros_like ones_like empty_like full_like"
).split()
_ELEMENTWISE = (
    "add atan2 bitwise_and bitwise_left_shift bitwise_or bitwise_right_shift "
    "bitwise_xor copysign divide equal floor_divide greater greater_equal hypot "
    "less less_equal logaddexp logical_and logical_or logical_xor maximum minimum "
    "multiply nextafter not_equal pow remainder subtract where"
).split()
_REDUCTIONS = "sum prod max min all any".split()
_DTYPE_NAMES = frozenset(
    "bool int8 int16 int32 int64 uint8 uint16 uint32 uint64 float32 float64 "
    "complex64 complex128".split()
)
_DTYPE_FUNCTIONS = frozenset({"result_type", "can_cast", "finfo", "iinfo"})


def _is_array(value: Any) -> bool:
    return (
        hasattr(value, "shape") and hasattr(value, "dtype") and hasattr(value, "ndim")
    )


def _to_indexed(value: Any) -> IndexedArray:
    return value if isinstance(value, IndexedArray) else IndexedArray.wrap(value)


def _computed(value: Any) -> Any:
    """Replace each `IndexedArray` in a value by an array of the buffer library. Lists
    and tuples are converted element by element."""
    if isinstance(value, IndexedArray):
        return value.compute()
    if isinstance(value, (list, tuple)):
        items = [_computed(item) for item in value]
        return type(value)(*items) if hasattr(value, "_fields") else type(value)(items)
    return value


def _wrapped(value: Any) -> Any:
    """Wrap each array in a result of a function of the buffer library."""
    if isinstance(value, IndexedArray):
        return value
    if isinstance(value, np.generic):
        # NumPy returns a scalar from some functions, but the array API has arrays.
        return IndexedArray.wrap(np.asarray(value))
    if _is_array(value):
        return IndexedArray.wrap(value)
    if isinstance(value, (list, tuple)):
        items = [_wrapped(item) for item in value]
        return type(value)(*items) if hasattr(value, "_fields") else type(value)(items)
    return value


def _as_tuple(axis: int | tuple[int, ...]) -> tuple[int, ...]:
    return (axis,) if isinstance(axis, int) else tuple(axis)


def _normalized_axes(axis: Any, ndim: int) -> tuple[int, ...]:
    if axis is None:
        return tuple(range(ndim))
    axes = _as_tuple(axis)
    for entry in axes:
        if not -ndim <= entry < ndim:
            raise IndexError(f"The axis {entry} is out of range for {ndim} dimensions.")
    return tuple(sorted({entry % ndim for entry in axes}))


class IndexedNamespace:
    """The namespace of the arrays of one buffer library. Use `namespace_for`."""

    def __init__(self, buffers: Any) -> None:
        self.buffers = buffers
        self.__name__ = f"polder.indexed[{getattr(buffers, '__name__', 'buffers')}]"

    def __repr__(self) -> str:
        return f"<namespace {self.__name__}>"

    def __getattr__(self, name: str) -> Any:
        """Return an attribute of the buffer library. A function computes its operands
        and wraps its results."""
        if name == "buffers":
            raise AttributeError(name)
        attribute = getattr(self.buffers, name)
        if name in _DTYPE_NAMES or not callable(attribute):
            return attribute
        if name in _DTYPE_FUNCTIONS:
            return self._dtype_function(attribute)
        return self._fallback(attribute)

    @staticmethod
    def _fallback(function: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(function)
        def call(*args: Any, **kwargs: Any) -> Any:
            return _wrapped(
                function(
                    *[_computed(argument) for argument in args],
                    **{key: _computed(value) for key, value in kwargs.items()},
                )
            )

        return call

    @staticmethod
    def _dtype_function(function: Callable[..., Any]) -> Callable[..., Any]:
        """Wrap a function of data types. An array argument is replaced by its data
        type, so no gather happens."""

        def call(*args: Any, **kwargs: Any) -> Any:
            return function(
                *[a.dtype if isinstance(a, IndexedArray) else a for a in args], **kwargs
            )

        return call

    # Creation -------------------------------------------------------------------

    def asarray(self, obj: Any, /, *, dtype: Any = None, **kwargs: Any) -> IndexedArray:
        if isinstance(obj, IndexedArray):
            return obj if dtype is None else self.astype(obj, dtype)
        return IndexedArray.wrap(self.buffers.asarray(obj, dtype=dtype, **kwargs))

    # Elementwise ----------------------------------------------------------------

    def _elementwise(
        self,
        function: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        """Apply a function to the chunks of its array arguments.

        The arrays must have the same shape. A scalar or an array with zero dimensions
        is an argument of each call. The result has the maps of the arguments when all
        arguments have the same maps and chunks. Otherwise the arguments are computed
        and split into the layout with the fewest chunks."""
        operands = [
            _to_indexed(a) if _is_array(a) and not isinstance(a, IndexedArray) else a
            for a in args
        ]
        operands = [
            a.compute() if isinstance(a, IndexedArray) and a.ndim == 0 else a
            for a in operands
        ]
        arrays = [a for a in operands if isinstance(a, IndexedArray)]
        if not arrays:
            return _wrapped(function(*operands, **kwargs))
        first = arrays[0]
        compatible = all(
            a.shape == first.shape and a.chunk_axis == first.chunk_axis for a in arrays
        )
        if not compatible:
            computed = [_computed(a) for a in operands]
            return _wrapped(function(*computed, **kwargs))

        same_structure = all(first.has_same_structure(a) for a in arrays[1:])
        if same_structure:
            sources = arrays
            maps = first._maps
        else:
            applied = [a.applied() for a in arrays]
            target = min(applied, key=lambda a: len(a._chunks)).layout
            sources = [a.with_layout(target) for a in applied]
            maps = (None,) * first.ndim
        by_identity = dict(zip(map(id, arrays), sources, strict=True))
        chunks = tuple(
            function(
                *[
                    by_identity[id(a)]._chunks[index] if id(a) in by_identity else a
                    for a in operands
                ],
                **kwargs,
            )
            for index in range(len(sources[0]._chunks))
        )
        result = IndexedArray._make(chunks, first.chunk_axis, maps, self.buffers)
        return result if same_structure else result.merge_short_chunks()

    def clip(self, x: Any, /, min: Any = None, max: Any = None) -> Any:
        """Limit the values. The limits can be arrays."""

        def function(values: Any, lower: Any, upper: Any) -> Any:
            return self.buffers.clip(values, min=lower, max=upper)

        return self._elementwise(function, (x, min, max), {})

    # Reductions -----------------------------------------------------------------

    def _reduce(
        self,
        name: str,
        x: Any,
        /,
        *,
        axis: Any = None,
        keepdims: bool = False,
        **kwargs: Any,
    ) -> IndexedArray:
        """Reduce one or more axes.

        Each chunk gives a partial result when the reduction includes the chunk axis.
        The partial results are joined and reduced again, which is correct for the
        reductions that are associative."""
        function = getattr(self.buffers, name)
        array = _to_indexed(x)
        if array.ndim == 0:
            return _wrapped(function(array.compute(), **kwargs))
        axes = _normalized_axes(axis, array.ndim)
        # A map on a reduced axis can repeat or remove positions, so it is applied.
        array = array.applied(set(axes))
        chunk_axis = array.chunk_axis
        assert chunk_axis is not None
        kept = tuple(i for i in range(array.ndim) if i not in axes)
        maps = array._maps if keepdims else tuple(array._maps[i] for i in kept)
        if chunk_axis not in axes:
            chunks = tuple(
                function(chunk, axis=axes, keepdims=keepdims, **kwargs)
                for chunk in array._chunks
            )
            new_axis = (
                chunk_axis
                if keepdims
                else chunk_axis - sum(1 for entry in axes if entry < chunk_axis)
            )
            return IndexedArray._make(chunks, new_axis, maps, self.buffers)
        partial = [
            function(chunk, axis=axes, keepdims=True, **kwargs)
            for chunk in array._chunks
        ]
        joined = concatenate(self.buffers, partial, chunk_axis)
        result = function(joined, axis=axes, keepdims=keepdims, **kwargs)
        new_axis = chunk_axis if keepdims else (0 if kept else None)
        return IndexedArray._make((result,), new_axis, maps, self.buffers)

    def mean(
        self, x: Any, /, *, axis: Any = None, keepdims: bool = False
    ) -> IndexedArray:
        """The mean as a sum of partial sums, divided by the number of values."""
        array = _to_indexed(x)
        if array.ndim == 0:
            return _wrapped(self.buffers.mean(array.compute()))
        axes = _normalized_axes(axis, array.ndim)
        count = math.prod(array.shape[i] for i in axes)
        total = self._reduce("sum", array, axis=axes, keepdims=keepdims)
        return self.divide(total, count)

    # Indexing and axes ----------------------------------------------------------

    def take(self, x: Any, indices: Any, /, *, axis: int | None = None) -> IndexedArray:
        """Select positions along an axis. When the indices are an array with integers,
        the result has a new map and no value is copied."""
        array = _to_indexed(x)
        if isinstance(indices, IndexedArray):
            indices = indices.compute()
        if axis is None:
            if array.ndim != 1:
                raise ValueError(
                    "`axis` is needed for an array with several dimensions."
                )
            axis = 0
        if array.ndim and is_integer_array(indices) and np.ndim(indices) == 1:
            return array.select_positions(axis % array.ndim, indices)
        return IndexedArray.wrap(self.buffers.take(array.compute(), indices, axis=axis))

    def permute_dims(self, x: Any, /, axes: tuple[int, ...]) -> IndexedArray:
        array = _to_indexed(x)
        if sorted(axes) != list(range(array.ndim)):
            raise ValueError("`axes` must be a permutation of the axes.")
        chunks = tuple(
            self.buffers.permute_dims(chunk, axes) for chunk in array._chunks
        )
        maps = tuple(array._maps[i] for i in axes)
        chunk_axis = None if array.chunk_axis is None else axes.index(array.chunk_axis)
        return IndexedArray._make(chunks, chunk_axis, maps, self.buffers)

    def matrix_transpose(self, x: Any, /) -> IndexedArray:
        array = _to_indexed(x)
        if array.ndim < 2:
            raise ValueError("`matrix_transpose` needs at least 2 dimensions.")
        axes = (*range(array.ndim - 2), array.ndim - 1, array.ndim - 2)
        return self.permute_dims(array, axes)

    def moveaxis(
        self,
        x: Any,
        source: int | tuple[int, ...],
        destination: int | tuple[int, ...],
        /,
    ) -> IndexedArray:
        array = _to_indexed(x)
        sources = [entry % array.ndim for entry in _as_tuple(source)]
        destinations = [entry % array.ndim for entry in _as_tuple(destination)]
        if len(sources) != len(destinations):
            raise ValueError("`source` and `destination` need the same length.")
        order = [i for i in range(array.ndim) if i not in sources]
        for target, origin in sorted(zip(destinations, sources, strict=True)):
            order.insert(target, origin)
        return self.permute_dims(array, tuple(order))

    def expand_dims(self, x: Any, /, *, axis: int = 0) -> IndexedArray:
        array = _to_indexed(x)
        if not -array.ndim - 1 <= axis <= array.ndim:
            raise IndexError(f"The axis {axis} is out of range.")
        return array._insert_axis(axis % (array.ndim + 1))

    def squeeze(self, x: Any, /, axis: int | tuple[int, ...]) -> IndexedArray:
        array = _to_indexed(x)
        for entry in reversed(_normalized_axes(axis, array.ndim)):
            if array.shape[entry] != 1:
                raise ValueError(f"The axis {entry} does not have the length 1.")
            array = array._select_integer(entry, 0)
        return array

    def flip(
        self, x: Any, /, *, axis: int | tuple[int, ...] | None = None
    ) -> IndexedArray:
        """Reverse axes. An axis with a map has a reversed map. Another axis has
        reversed chunks."""
        array = _to_indexed(x)
        maps = list(array._maps)
        chunks = array._chunks
        for entry in _normalized_axes(axis, array.ndim):
            positions = maps[entry]
            if positions is not None:
                maps[entry] = positions[::-1]
                continue
            chunks = tuple(self.buffers.flip(chunk, axis=entry) for chunk in chunks)
            if entry == array.chunk_axis:
                chunks = chunks[::-1]
        return IndexedArray._make(chunks, array.chunk_axis, tuple(maps), self.buffers)

    def concat(
        self, arrays: Sequence[Any] | tuple[Any, ...], /, *, axis: int | None = 0
    ) -> IndexedArray:
        """Concatenate arrays. The chunks of the arguments are the chunks of the result
        when all arguments have the chunk axis `axis`."""
        operands = [_to_indexed(a) for a in arrays]
        if axis is None or not operands:
            return IndexedArray.wrap(
                self.buffers.concat(_computed(list(arrays)), axis=axis)
            )
        axis %= operands[0].ndim
        same_dtype = all(a.dtype == operands[0].dtype for a in operands)
        if same_dtype and all(a.chunk_axis == axis for a in operands):
            applied = [a.applied() for a in operands]
            chunks = tuple(chunk for a in applied for chunk in a._chunks)
            maps = (None,) * operands[0].ndim
            return IndexedArray._make(
                chunks, axis, maps, self.buffers
            ).merge_short_chunks()
        return IndexedArray.wrap(
            self.buffers.concat([a.compute() for a in operands], axis=axis)
        )


def _install_functions() -> None:
    """Define the functions of the namespace that have a rule for chunks."""

    def unary(name: str) -> Callable[..., Any]:
        def function(
            self: IndexedNamespace, x: Any, /, *args: Any, **kwargs: Any
        ) -> Any:
            # The function acts on each value alone, so the maps stay valid.
            array = _to_indexed(x)
            chunks = tuple(
                getattr(self.buffers, name)(chunk, *args, **kwargs)
                for chunk in array._chunks
            )
            return IndexedArray._make(
                chunks, array.chunk_axis, array._maps, self.buffers
            )

        function.__name__ = name
        return function

    def elementwise(name: str) -> Callable[..., Any]:
        def function(self: IndexedNamespace, *args: Any, **kwargs: Any) -> Any:
            return self._elementwise(getattr(self.buffers, name), args, kwargs)

        function.__name__ = name
        return function

    def reduction(name: str) -> Callable[..., Any]:
        def function(self: IndexedNamespace, x: Any, /, **kwargs: Any) -> Any:
            return self._reduce(name, x, **kwargs)

        function.__name__ = name
        return function

    for name in _UNARY:
        setattr(IndexedNamespace, name, unary(name))
    for name in _ELEMENTWISE:
        setattr(IndexedNamespace, name, elementwise(name))
    for name in _REDUCTIONS:
        setattr(IndexedNamespace, name, reduction(name))


_install_functions()


@functools.cache
def namespace_for(buffers: Any) -> IndexedNamespace:
    """Return the namespace of `IndexedArray` for the arrays of a buffer library."""
    return IndexedNamespace(buffers)
