from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import polder.operations.dispatch as dispatch
import polder.operations.products as operation_module
from polder.eager.align import align, align_operands
from polder.eager.binary import matmul as matmul_operator
from polder.eager.labels import Labels
from polder.utils.axis import contracted_axes, normalize_axis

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
    contracted1, contracted2 = contracted_axes(axes, ndim1, ndim2)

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
