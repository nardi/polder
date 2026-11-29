"""Elementwise operations on several lazy arrays and scalars.

The arrays are aligned and their value frames are joined. The operation then computes the
result column from the value columns `__v0`, `__v1` and so on."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, cast

import narwhals as nw

from polder.config import auto_align
from polder.lazy.align import align
from polder.lazy.checks import merge_checks
from polder.lazy.dtypes import cast_like_numpy, numpy_dtype
from polder.protocols.value_array import Scalar
from polder.utils.scalars import is_scalar

if TYPE_CHECKING:
    from polder.lazy.array import AnyLazyFrameLabeledArray


def _value_column(position: int) -> str:
    return f"__v{position}"


def _join_values(arrays: Sequence[AnyLazyFrameLabeledArray]) -> tuple[Any, list[bool]]:
    """Join the value frames of aligned arrays.

    The value column of the array at position `k` is named `__v{k}` in the result. An axis
    that an array has without labels has size 1 and broadcasts over the labeled axes of the
    other arrays. The second result says for each axis whether an array labels it."""
    n_dims = arrays[0]._n_dims
    labeled = [False] * n_dims
    accumulated: Any = None
    for position, array in enumerate(arrays):
        frame = array._values.rename({"value": _value_column(position)})
        array_labeled = [labels is not None for labels in array._indexed_labels]
        if accumulated is None:
            accumulated, labeled = frame, array_labeled
            continue
        join_on: list[str] = []
        for axis in range(n_dims):
            column = f"__index{axis}"
            if labeled[axis] and array_labeled[axis]:
                join_on.append(column)
            elif labeled[axis]:
                frame = frame.drop(column)
            elif array_labeled[axis]:
                accumulated = accumulated.drop(column)
                labeled[axis] = True
            else:
                frame = frame.drop(column)
        if n_dims == 0:
            frame = frame.drop("__placeholder")
        accumulated = (
            accumulated.join(frame, on=join_on, how="inner")
            if join_on
            else accumulated.join(frame, how="cross")
        )
    return accumulated, labeled


def elementwise[ArrayT: AnyLazyFrameLabeledArray](
    operands: Sequence[ArrayT | Scalar],
    build: Callable[[list[nw.Expr]], nw.Expr] | None,
    numpy_function: Callable[..., Any],
    *,
    native: Callable[[Any, list[str]], Any] | None = None,
) -> ArrayT:
    """Apply an operation to arrays and scalars.

    The function `build` creates the Narwhals expression from the expressions of the
    operands. A function `native` is used instead when it is given. It takes the joined
    frame and the names of the columns of the operands, and returns the frame with a new
    column `value`. The result is cast to the data type that `numpy_function` gives, as
    that is the data type of the eager implementation.

    Raises:
        TypeError: If there is no array in the operands, or an operand has another type.
    """
    from polder.lazy.array import LazyFrameLabeledArray

    arrays = [
        operand for operand in operands if isinstance(operand, LazyFrameLabeledArray)
    ]
    if not arrays or not all(
        isinstance(operand, LazyFrameLabeledArray) or is_scalar(operand)
        for operand in operands
    ):
        return NotImplemented

    aligned = iter(align(*arrays, check_only=not auto_align()))
    aligned_operands = [
        next(aligned) if isinstance(operand, LazyFrameLabeledArray) else operand
        for operand in operands
    ]
    aligned_arrays = [
        operand
        for operand in aligned_operands
        if isinstance(operand, LazyFrameLabeledArray)
    ]
    first = aligned_arrays[0]
    n_dims = first._n_dims
    values, _ = _join_values(aligned_arrays)

    # Number the value columns by the position of the operand, so that a scalar is a column
    # with the same name pattern. A scalar has a column only for a native function.
    array_positions = iter(range(len(aligned_arrays)))
    expressions: list[nw.Expr] = []
    columns: list[str] = []
    dtypes: list[Any] = []
    for operand in aligned_operands:
        if isinstance(operand, LazyFrameLabeledArray):
            name = _value_column(next(array_positions))
            expressions.append(nw.col(name))
            columns.append(name)
            dtypes.append(numpy_dtype(operand._values.collect_schema()["value"]))
        else:
            expressions.append(_scalar_literal(operand))
            columns.append("")
            dtypes.append(operand)

    if native is not None:
        # A native function takes columns, so each scalar becomes a column.
        scalar_columns: dict[str, nw.Expr] = {}
        for position, (operand, column) in enumerate(
            zip(aligned_operands, columns, strict=True)
        ):
            if not column:
                columns[position] = f"__s{position}"
                scalar_columns[columns[position]] = _scalar_literal(
                    cast(Scalar, operand)
                )
        if scalar_columns:
            values = values.with_columns(*[
                expression.alias(name) for name, expression in scalar_columns.items()
            ])
        values = native(values, columns)
        result = nw.col("value")
    else:
        assert build is not None
        result = build(expressions)
    result = cast_like_numpy(result, numpy_function, *dtypes)

    index_columns = [f"__index{axis}" for axis in range(n_dims)] or ["__placeholder"]
    values = values.select(*index_columns, result.alias("value"))

    # The sizes of the axes are the largest sizes of the operands.
    shape = aligned_arrays[0]._shape
    for array in aligned_arrays[1:]:
        shape = shape.join(array._shape, on="axis", how="inner").select(
            "axis", nw.max_horizontal("size", "size_right").alias("size")
        )
    labels = tuple(
        next(
            (
                a._indexed_labels[axis]
                for a in aligned_arrays
                if a._indexed_labels[axis] is not None
            ),
            None,
        )
        for axis in range(n_dims)
    )
    checks = merge_checks(*(array._checks for array in aligned_arrays))
    return cast(
        ArrayT,
        first._replace(
            _indexed_labels=labels, _values=values, _shape=shape, _checks=checks
        ),
    )


def _scalar_literal(scalar: Scalar) -> nw.Expr:
    """The literal expression of a scalar."""
    if isinstance(scalar, complex):
        raise NotImplementedError("Lazy arrays do not support complex-valued scalars.")
    return nw.lit(scalar)
