from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import polder.operations.dispatch as dispatch
import polder.operations.products as operation_module
from polder.eager.align import align, align_operands
from polder.eager.binary import matmul as matmul_operator
from polder.eager.labels import Labels
from polder.utils.axis import normalize_axis

if TYPE_CHECKING:
    from polder.eager.array import AnyEagerFrameLabeledArray


def tensordot[ArrayT: AnyEagerFrameLabeledArray](
    x1: ArrayT,
    x2: ArrayT,
    /,
    *,
    axes: int | tuple[Sequence[int], Sequence[int]] = 2,
) -> ArrayT:
    # The array module imports this module, so the import cannot be at the top.
    from polder.eager.array import EagerFrameLabeledArray

    if not (
        isinstance(x1, EagerFrameLabeledArray)
        and isinstance(x2, EagerFrameLabeledArray)
    ):
        raise TypeError("`tensordot` needs two eager arrays.")
    ndim1, ndim2 = len(x1._labels), len(x2._labels)
    if isinstance(axes, int):
        if axes < 0 or axes > min(ndim1, ndim2):
            raise ValueError(
                f"Cannot contract {axes} axes of arrays with {ndim1} and {ndim2} dimensions."
            )
        contracted1 = list(range(ndim1 - axes, ndim1))
        contracted2 = list(range(axes))
    else:
        axes1, axes2 = axes
        if len(axes1) != len(axes2):
            raise ValueError(
                "The sequences of axes must have the same length, but they have "
                f"{len(axes1)} and {len(axes2)} entries."
            )
        contracted1 = [normalize_axis(axis, ndim1) for axis in axes1]
        contracted2 = [normalize_axis(axis, ndim2) for axis in axes2]
        if len(set(contracted1)) != len(contracted1) or len(set(contracted2)) != len(
            contracted2
        ):
            raise ValueError("The contracted axes must not repeat an axis.")

    # The pairs of contracted axes align. The other axes of the two arrays are not related.
    aligned1, aligned2 = align(x1, x2, axes=tuple(zip(contracted1, contracted2)))
    xp = aligned1.array_namespace
    values = xp.tensordot(
        aligned1._values, aligned2._values, axes=(contracted1, contracted2)
    )
    labels = [
        frame for i, frame in enumerate(aligned1._labels) if i not in contracted1
    ] + [frame for i, frame in enumerate(aligned2._labels) if i not in contracted2]
    return type(aligned1)(
        Labels.derive(labels, aligned1._labels, aligned2._labels), values
    )


def vecdot[ArrayT: AnyEagerFrameLabeledArray](
    x1: ArrayT, x2: ArrayT, /, *, axis: int = -1
) -> ArrayT:
    # The array module imports this module, so the import cannot be at the top.
    from polder.eager.array import EagerFrameLabeledArray

    if not (
        isinstance(x1, EagerFrameLabeledArray)
        and isinstance(x2, EagerFrameLabeledArray)
    ):
        raise TypeError("`vecdot` needs two eager arrays.")
    ndim = len(x1._labels)
    axis = normalize_axis(axis, ndim)
    operands = align_operands(x1, x2)
    # The array API accepts a negative axis only, because the arrays can broadcast.
    values = operands.array.array_namespace.vecdot(*operands.values, axis=axis - ndim)
    labels = [frame for i, frame in enumerate(operands.labels) if i != axis]
    return type(operands.array)(Labels.derive(labels, operands.labels), values)


def register_operations(array_class: type) -> None:
    """Register the functions for the eager array class."""
    dispatch.register(
        operation_module.matmul,
        array_class,
        dispatch.function_form("matmul", matmul_operator),
    )
    dispatch.register(operation_module.tensordot, array_class, tensordot)
    dispatch.register(operation_module.vecdot, array_class, vecdot)
