"""The deferred implementation of the frame-labeled array.

A `DeferredFrameLabeledArray` holds its values in arrays of the array API, as the eager
implementation does. It holds its labels in lazy frames, as the lazy implementation does.
An operation does not compute anything. It changes the lazy frames and it records the
operation in a graph, see `polder.deferred.graph`. The methods `values`, `labels`,
`shape` and `equals` and the conversions to Python scalars compute the array.

Each labeled axis has a lazy frame with the label columns, the column `__order` and one
position column for each value array that the graph gathers. The column `__order` states
the order of the rows, because a lazy frame has no row order. A position column states,
for each row, the position of the row along the axis of the value array. When the array is
computed, the frames are collected together and each value array is gathered one time.
"""

from __future__ import annotations

import dataclasses
import math
import operator
from collections.abc import Sequence
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any, Self, cast

import array_api_compat
import narwhals as nw
import numpy as np

from polder.deferred.graph import (
    Evaluation,
    Gather,
    Node,
    first_leaf,
    new_position_name,
)
from polder.eager.array import EagerFrameLabeledArray
from polder.eager.labels import Labels
from polder.eager.value_array import namespace_of
from polder.lazy.checks import raise_failed_checks
from polder.lazy.frames import as_lazy, collect_frames, with_index
from polder.numpy_protocol.mixin import NumpyProtocolMixin
from polder.protocols.array import ArrayAxisIndices, AxisIndices, FrameLabeledArray
from polder.protocols.value_array import ValueArray
from polder.utils.indexer import indexermethod

ORDER = "__order"
"""The name of the column that states the order of the rows of an axis frame."""


def is_reserved_column(name: str) -> bool:
    """Whether a column name is one that the frames of an axis use for their own data."""
    return name == ORDER or name.startswith("__p")


@dataclass(frozen=True, eq=False, slots=True)
class Axis:
    """The lazy frame of one axis."""

    frame: nw.LazyFrame[Any] | None
    """The frame, or `None` for an unlabeled axis, which has one entry."""
    columns: tuple[str, ...]
    """The label columns of the frame, in the order of the label frame."""
    positions: tuple[str, ...]
    """The names of the position columns."""
    unique: bool = False
    """Whether the rows of the label columns are known to be unique."""


@dataclass(frozen=True, eq=False, slots=True)
class DeferredFrameLabeledArray(NumpyProtocolMixin, FrameLabeledArray[Any, Any]):
    """A frame-labeled array that records its operations and computes them when its
    values or labels are needed."""

    _axes: tuple[Axis, ...]
    """The frame of each axis."""
    _node: Node
    """The graph that computes the values."""
    _frame_namespace: ModuleType
    """The namespace of the backend of the label frames, for the frames that the array
    creates and returns."""
    _closed: tuple[Axis, ...] = ()
    """The frames of the axes that a reduction removed. The graph still gathers the
    values of these axes with their position columns."""
    _checks: tuple[nw.LazyFrame[Any], ...] = ()
    """The conditions that depend on data, which the methods that compute the array
    evaluate. See `polder.lazy.checks`."""
    _lazy_backend: Any = None
    """The backend of the lazy frames, or `None` for the backend of the label frames."""
    _cache: dict[str, Any] = field(default_factory=dict, init=False, repr=False)
    """The results that were computed. The array is immutable, so they stay valid."""

    # Creation -------------------------------------------------------------------

    @classmethod
    def from_values_and_labels(
        cls,
        values: ValueArray,
        labels: Sequence[nw.DataFrame[Any] | None],
        *,
        lazy_backend: Any = None,
    ) -> Self:
        """Create an array from a value array and one label frame for each axis.

        The value array is not copied. The frames are converted with
        `lazy(backend=lazy_backend)`, so a backend that only has lazy frames can be
        used.

        Raises:
            ValueError: If the labels do not match the shape of the values or a label
                column has a name that the frames use for their own data.
        """
        shape = tuple(values.shape)
        if len(labels) != len(shape):
            raise ValueError(
                f"The values have {len(shape)} dimensions, but there are {len(labels)} "
                "label frames."
            )
        frame_namespace = next(
            (frame.implementation for frame in labels if frame is not None),
            nw.Implementation.POLARS,
        ).to_native_namespace()

        axes: list[Axis] = []
        names: list[str | None] = []
        for axis, (size, frame) in enumerate(zip(shape, labels, strict=True)):
            if frame is None:
                if size != 1:
                    raise ValueError(
                        f"The unlabeled axis {axis} has {size} entries, but it must "
                        "have one entry."
                    )
                axes.append(Axis(None, (), ()))
                names.append(None)
                continue
            if len(frame) != size:
                raise ValueError(
                    f"The label frame of axis {axis} has {len(frame)} rows, but the "
                    f"axis has {size} entries."
                )
            if any(is_reserved_column(column) for column in frame.columns):
                raise ValueError(
                    f"The label columns cannot be named `{ORDER}` or start with `__p`."
                )
            name = new_position_name()
            indexed = with_index(frame, ORDER).with_columns(nw.col(ORDER).alias(name))
            lazy = (
                indexed.lazy()
                if lazy_backend is None
                else indexed.lazy(backend=lazy_backend)
            )
            axes.append(Axis(lazy, tuple(frame.columns), (name,)))
            names.append(name)
        return cls(
            tuple(axes),
            Gather(values, tuple(names)),
            frame_namespace,
            (),
            (),
            lazy_backend,
        )

    @classmethod
    def from_eager(
        cls, array: EagerFrameLabeledArray[Any, Any], lazy_backend: Any = None
    ) -> Self:
        """Create an array from an eager array. The result of an operation that the
        deferred implementation does not record is created this way."""
        return cls.from_values_and_labels(
            array._values, tuple(array._labels), lazy_backend=lazy_backend
        )

    def derive(self, **changes: Any) -> Self:
        """Return a copy with other values for some fields. The copy has no cached
        results."""
        return dataclasses.replace(self, **changes)

    # Computation ----------------------------------------------------------------

    def _collect(self, frames: Sequence[nw.LazyFrame[Any]]) -> list[nw.DataFrame[Any]]:
        """Collect lazy frames, in one call when the backend can share the work."""
        if all(frame.implementation.is_polars() for frame in frames):
            return collect_frames(frames)
        return [frame.collect(backend=self._frame_namespace) for frame in frames]

    def _check_and_collect(
        self, frames: Sequence[nw.LazyFrame[Any]]
    ) -> list[nw.DataFrame[Any]]:
        """Collect frames together with the checks of the array, and raise the error of
        the first check that failed."""
        if not self._checks:
            return self._collect(frames)
        combined = nw.concat([as_lazy(check) for check in self._checks])
        collected = self._collect([*frames, combined.filter(~nw.col("passed"))])
        failed = collected[-1]
        if len(failed):
            raise_failed_checks([failed])
        return collected[:-1]

    def _label_frames(self) -> tuple[nw.DataFrame[Any] | None, ...]:
        """The label frames of the axes, in the order of their rows."""
        if "labels" not in self._cache:
            labeled = [axis for axis in self._axes if axis.frame is not None]
            collected = iter(
                self._check_and_collect([
                    cast(nw.LazyFrame[Any], axis.frame)
                    .sort(ORDER)
                    .select(*axis.columns)
                    for axis in labeled
                ])
            )
            self._cache["labels"] = tuple(
                next(collected) if axis.frame is not None else None
                for axis in self._axes
            )
        return self._cache["labels"]

    def compute(self) -> EagerFrameLabeledArray[Any, Any]:
        """Collect the frames, gather the values and evaluate the graph. The result is an
        eager array. It is stored, so a second call does not compute again.

        Raises:
            LabelAlignmentError: If the labels of the operands of an operation do not
                match.
            DuplicateLabelError: If an operation needs unique labels and a label is
                repeated.
        """
        if "result" in self._cache:
            return self._cache["result"]
        labeled = [axis for axis in self._axes if axis.frame is not None]
        frames = [
            cast(nw.LazyFrame[Any], axis.frame)
            .sort(ORDER)
            .select(*axis.columns, *axis.positions)
            for axis in labeled
        ] + [
            cast(nw.LazyFrame[Any], axis.frame).sort(ORDER).select(*axis.positions)
            for axis in self._closed
        ]
        collected = self._check_and_collect(frames)
        positions: dict[str, np.ndarray] = {}
        for axis, frame in zip([*labeled, *self._closed], collected, strict=True):
            for name in axis.positions:
                positions[name] = frame[name].to_numpy().astype(np.int64)
        values = Evaluation(positions, self._frame_namespace).value(self._node)
        labels = iter(
            frame.select(*axis.columns)
            for axis, frame in zip(labeled, collected[: len(labeled)], strict=True)
        )
        label_frames = [
            next(labels) if axis.frame is not None else None for axis in self._axes
        ]
        result = EagerFrameLabeledArray(Labels(label_frames), values)
        self._cache["result"] = result
        self._cache["labels"] = tuple(label_frames)
        return result

    def collect(self) -> Self:
        """Compute the array and return a deferred array that has the results as its
        values and labels."""
        result = self.compute()
        collected = self.from_eager(result, self._lazy_backend)
        collected._cache["result"] = result
        return collected

    @indexermethod
    def values(self, *indices: ArrayAxisIndices[Any]) -> Any:
        """Compute the array and return its values. A subscript, as in
        `array.values[0]`, indexes the computed values."""
        return self.compute().values(*indices)

    @property
    def array_namespace(self) -> Any:
        """The array API namespace of the values. This never computes anything."""
        return namespace_of(first_leaf(self._node))

    def labels(self, axis: int | slice | None = None) -> Any:  # type: ignore[override]
        """Return the label frame of one axis, or a tuple with the frames of all axes.

        Only the label frames are collected, and the values are not gathered."""
        if "result" in self._cache:
            frames = self._cache["result"]._labels
        else:
            frames = self._label_frames()
        return tuple(frames)[axis if axis is not None else slice(None)]

    def shape(self) -> tuple[int, ...]:
        """The shape of the array. This collects the number of rows of each frame, and it
        does not compute the values."""
        if "shape" not in self._cache:
            if "result" in self._cache:
                shape = tuple(self._cache["result"].shape())
            else:
                labeled = [axis for axis in self._axes if axis.frame is not None]
                collected = iter(
                    self._check_and_collect([
                        cast(nw.LazyFrame[Any], axis.frame).select(nw.len())
                        for axis in labeled
                    ])
                )
                shape = tuple(
                    int(next(collected).item()) if axis.frame is not None else 1
                    for axis in self._axes
                )
            self._cache["shape"] = shape
        return self._cache["shape"]

    @property
    def ndim(self) -> int:
        """The number of dimensions of the array. This never computes anything."""
        return len(self._axes)

    @property
    def device(self) -> Any:
        """The device of the values. This never computes anything."""
        return array_api_compat.device(first_leaf(self._node))

    def size(self) -> int:
        """The number of entries of the array. This collects the number of rows of each
        frame."""
        return math.prod(self.shape())

    def dtype(self) -> Any:
        """The data type of the entries.

        The function evaluates the graph on one entry of each value array, so it does not
        collect the frames. An operation that fails on this input falls back to a
        computation of the array."""
        if "result" in self._cache:
            return self._cache["result"].dtype()
        try:
            probe = Evaluation(None, self._frame_namespace).value(self._node)
            return probe.dtype
        except Exception:
            return self.compute().dtype()

    def _scalar(self, name: str) -> Any:
        if self.ndim != 0:
            raise TypeError(
                f"Only an array with 0 dimensions can be converted to a Python {name}, "
                f"but this array has {self.ndim}."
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

    def equals(self, other: Self, /) -> bool:
        """Compute both arrays and compare their values and labels."""
        other_array: Any = other.compute() if isinstance(other, type(self)) else other
        return self.compute().equals(other_array)

    @property
    def T(self) -> Self:
        """The transpose of an array with two dimensions."""
        if self.ndim != 2:
            raise ValueError(
                f"`T` needs an array with 2 dimensions, but this array has "
                f"{self.ndim}. Use `mT` to swap the last two axes."
            )
        return self.mT

    @property
    def mT(self) -> Self:
        """The array with its last two axes swapped. It needs at least two dimensions."""
        from polder.operations.axes import matrix_transpose

        if self.ndim < 2:
            raise ValueError(
                f"`mT` needs an array with at least 2 dimensions, but this array has "
                f"{self.ndim}."
            )
        return matrix_transpose(self)

    def pivot(self, /, *, axis_labels_to_pivot: Any, fill_value: Any = ...) -> Self:
        """Compute the array and pivot it with the eager implementation. The result is a
        new deferred array."""
        arguments = {"axis_labels_to_pivot": axis_labels_to_pivot}
        if fill_value is not ...:
            arguments["fill_value"] = fill_value
        return self.from_eager(self.compute().pivot(**arguments), self._lazy_backend)

    def unpivot(self, /, *, axes_to_merge: Any) -> Self:
        """Compute the array and unpivot it with the eager implementation. The result is
        a new deferred array."""
        return self.from_eager(
            self.compute().unpivot(axes_to_merge=axes_to_merge), self._lazy_backend
        )

    def __getitem__(
        self, indices: AxisIndices[Any] | tuple[AxisIndices[Any], ...]
    ) -> Self:
        from polder.deferred.indexing import getitem

        return getitem(self, indices)


type AnyDeferredFrameLabeledArray = DeferredFrameLabeledArray

_BINARY_OPERATORS = {
    "add": "add",
    "sub": "subtract",
    "mul": "multiply",
    "truediv": "divide",
    "floordiv": "floor_divide",
    "mod": "remainder",
    "pow": "pow_",
    "and": "bitwise_and",
    "or": "bitwise_or",
    "xor": "bitwise_xor",
    "lshift": "bitwise_left_shift",
    "rshift": "bitwise_right_shift",
}
_COMPARISON_OPERATORS = {
    "eq": "equal",
    "ne": "not_equal",
    "lt": "less",
    "le": "less_equal",
    "gt": "greater",
    "ge": "greater_equal",
}
_UNARY_OPERATORS = {"neg": "neg", "pos": "pos", "abs": "abs_", "invert": "invert"}


def _is_operand(value: Any) -> bool:
    """Whether a value can be the operand of an operator next to an array."""
    return isinstance(
        value, (DeferredFrameLabeledArray, int, float, complex, np.generic)
    )


def _install_operators() -> None:
    """Define the operators of the class. Each operator calls the operation with the
    same meaning, which has a rule for deferred arrays."""
    import polder.operations.binary as binary_operations
    import polder.operations.products as product_operations
    import polder.operations.unary as unary_operations

    def forward(operation: Any) -> Any:
        def method(self: Any, other: Any, /) -> Any:
            return operation(self, other) if _is_operand(other) else NotImplemented

        return method

    def reflected(operation: Any) -> Any:
        def method(self: Any, other: Any, /) -> Any:
            return operation(other, self) if _is_operand(other) else NotImplemented

        return method

    for short, name in {**_BINARY_OPERATORS, **_COMPARISON_OPERATORS}.items():
        operation = getattr(binary_operations, name)
        setattr(DeferredFrameLabeledArray, f"__{short}__", forward(operation))
        if short in _BINARY_OPERATORS:
            setattr(DeferredFrameLabeledArray, f"__r{short}__", reflected(operation))
    matmul = product_operations.matmul
    setattr(DeferredFrameLabeledArray, "__matmul__", forward(matmul))
    setattr(DeferredFrameLabeledArray, "__rmatmul__", reflected(matmul))
    for short, name in _UNARY_OPERATORS.items():
        unary = getattr(unary_operations, name)
        setattr(
            DeferredFrameLabeledArray,
            f"__{short}__",
            lambda self, /, unary=unary: unary(self),
        )


_install_operators()

# Register the operations that dispatch on the array class.
from polder.deferred.operations import register_operations  # noqa: E402

register_operations(DeferredFrameLabeledArray)
