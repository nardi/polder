from __future__ import annotations

from typing import TYPE_CHECKING

import narwhals as nw

if TYPE_CHECKING:
    from polder.lazy.array import AnyLazyFrameLabeledArray


def swap_axes[ArrayT: AnyLazyFrameLabeledArray](
    array: ArrayT, first: int, second: int
) -> ArrayT:
    """Swap two axes of a lazy array.

    The swap renames the index columns of the value frame, exchanges the label frames and
    changes the axis numbers in the shape frame. No cost depends on the number of
    entries."""
    labels = list(array._indexed_labels)
    labels[first], labels[second] = labels[second], labels[first]

    # The names are exchanged in three steps, because a backend can reject a rename in
    # which the new name of one column is the old name of another.
    first_column, second_column = f"__index{first}", f"__index{second}"
    values = (
        array._values
        .rename({first_column: "__index_swap"})
        .rename({second_column: first_column})
        .rename({"__index_swap": second_column})
    )

    axis_dtype = array._shape.collect_schema()["axis"]
    axis = nw.col("axis")
    # Narwhals has no chained `when`, so the second case is the `otherwise` of the first.
    shape = array._shape.with_columns(
        nw
        .when(axis == first)
        .then(nw.lit(second, axis_dtype))
        .otherwise(
            nw.when(axis == second).then(nw.lit(first, axis_dtype)).otherwise(axis)
        )
        .alias("axis")
    )
    return array._replace(_indexed_labels=tuple(labels), _values=values, _shape=shape)
