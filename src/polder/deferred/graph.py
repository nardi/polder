"""The graph of operations that a deferred array records.

A node is a gather of a value array, a constant or a call of an operation on other nodes.
A gather names the position columns that select the entries of its value array on each
axis. The columns are in the axis frames of the array, so the query engine can see all
label operations of a chain before any value is computed. See `polder.deferred.array`.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import narwhals as nw
import numpy as np

from polder.eager.array import EagerFrameLabeledArray
from polder.eager.labels import Labels
from polder.eager.value_array import index_axis, namespace_of

_counter = itertools.count()


def new_position_name() -> str:
    """Return a name for a position column that no other column in the process has."""
    return f"__p{next(_counter)}"


@dataclass(frozen=True, eq=False, slots=True)
class Gather:
    """The value array `leaf`, with the entries that the position columns select.

    There is one name for each axis of the array. The name is `None` for an unlabeled
    axis, which has one entry."""

    leaf: Any
    positions: tuple[str | None, ...]


@dataclass(frozen=True, eq=False, slots=True)
class Constant:
    """An argument of an operation that is not an array, such as a scalar."""

    value: Any


@dataclass(frozen=True, eq=False, slots=True)
class Apply:
    """A call of an operation on the results of other nodes.

    The operation is a function of the eager implementation, such as `polder.sin`. It
    runs on eager arrays that have the values of the nodes."""

    operation: Callable[..., Any]
    arguments: tuple[Node, ...]
    keywords: tuple[tuple[str, Node], ...] = ()


type Node = Gather | Constant | Apply


def rename_positions(node: Node, names: Mapping[str, str]) -> Node:
    """Return a node with other names for position columns."""
    if isinstance(node, Gather):
        renamed = tuple(
            names.get(name, name) if name else None for name in node.positions
        )
        return node if renamed == node.positions else Gather(node.leaf, renamed)
    if isinstance(node, Constant):
        return node
    arguments = tuple(rename_positions(argument, names) for argument in node.arguments)
    keywords = tuple(
        (key, rename_positions(value, names)) for key, value in node.keywords
    )
    return Apply(node.operation, arguments, keywords)


def first_leaf(node: Node) -> Any:
    """Return a value array of the graph. The array has the array library of the values
    that the graph computes."""
    if isinstance(node, Gather):
        return node.leaf
    if isinstance(node, Constant):
        raise ValueError("A constant is not a value array.")
    for argument in (*node.arguments, *(value for _, value in node.keywords)):
        if not isinstance(argument, Constant):
            return first_leaf(argument)
    raise ValueError("The graph has no value array.")


def _is_identity(positions: np.ndarray, size: int) -> bool:
    return len(positions) == size and bool(np.array_equal(positions, np.arange(size)))


class Evaluation:
    """The evaluation of a graph with the values of its position columns.

    The operations of the graph are functions of eager arrays. A value that an operation
    receives is therefore wrapped in an eager array that has a dummy label frame for each
    axis. The frames are of one object for each length, so that the operands of an
    operation count as aligned without a comparison of rows."""

    def __init__(
        self, positions: Mapping[str, np.ndarray] | None, frame_namespace: Any
    ) -> None:
        """Create an evaluation.

        With `positions` as `None`, each gather selects the first entry of each axis,
        which gives a small array of the right data type."""
        self._positions = positions
        self._frame_namespace = frame_namespace
        self._results: dict[int, Any] = {}
        self._dummy_frames: dict[int, Any] = {}

    def _dummy_frame(self, length: int) -> Any:
        if length not in self._dummy_frames:
            self._dummy_frames[length] = nw.from_dict(
                {"__dummy": np.arange(length, dtype=np.int64)},
                backend=self._frame_namespace,
            )
        return self._dummy_frames[length]

    def _eager(self, values: Any) -> EagerFrameLabeledArray[Any, Any]:
        labels = Labels(self._dummy_frame(length) for length in values.shape)
        return EagerFrameLabeledArray(labels, values)

    def _gather(self, node: Gather) -> Any:
        values = node.leaf
        if self._positions is None:
            return values[(slice(0, 1),) * len(node.positions) or ...]
        xp = namespace_of(values)
        for axis, name in enumerate(node.positions):
            if name is None:
                continue
            positions = self._positions[name]
            if not _is_identity(positions, values.shape[axis]):
                values = index_axis(xp, values, axis, positions)
        return values

    def value(self, node: Node) -> Any:
        """Return the value array of a node, or the scalar of a constant. The result of
        a node is computed one time."""
        if isinstance(node, Constant):
            return node.value
        key = id(node)
        if key not in self._results:
            if isinstance(node, Gather):
                self._results[key] = self._gather(node)
            else:
                self._results[key] = self._apply(node)
        return self._results[key]

    def _operand(self, node: Node) -> Any:
        value = self.value(node)
        return value if isinstance(node, Constant) else self._eager(value)

    def _apply(self, node: Apply) -> Any:
        arguments = [self._operand(argument) for argument in node.arguments]
        keywords = {key: self._operand(value) for key, value in node.keywords}
        return node.operation(*arguments, **keywords)._values
