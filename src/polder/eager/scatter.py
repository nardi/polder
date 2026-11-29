"""Reduction of the entries of an array in groups.

The array API has no function that combines the entries of groups, because it has no
scatter that accumulates. The function `scatter_reduce` therefore selects the method by the
namespace of the values. NumPy and JAX have their own scatters. The padded form uses only
array API functions, so it works for each array library."""

from __future__ import annotations

from typing import Any, Literal, cast

import numpy as np
from array_api_compat import is_jax_namespace, is_numpy_namespace

from polder.eager.value_array import index_axis
from polder.protocols.value_array import ValueArray, ValueNamespace

type GroupOperation = Literal["sum", "prod", "min", "max"]

MAX_PADDING_FACTOR = 8
"""The largest ratio of the number of cells of the padded form to the number of entries."""

_NUMPY_UFUNCS = {
    "sum": np.add,
    "prod": np.multiply,
    "min": np.minimum,
    "max": np.maximum,
}
_JAX_METHODS = {"sum": "add", "prod": "multiply", "min": "min", "max": "max"}


def accumulation_dtype(xp: Any, dtype: Any, operation: GroupOperation) -> Any:
    """Return the data type of the result of a `sum` or a `prod`, as the array API defines
    it. The type of the result of `min` and `max` is the type of the values."""
    if operation in ("min", "max"):
        return dtype
    if xp.isdtype(dtype, "bool"):
        # The array API does not define a sum of booleans for every library. The result
        # is an integer of the default type.
        return xp.asarray(0).dtype
    function = xp.sum if operation == "sum" else xp.prod
    return function(xp.zeros_like(xp.asarray([0]), dtype=dtype)).dtype


def _first_positions(codes: np.ndarray, n_groups: int) -> np.ndarray:
    """Return the position of the first entry of each group."""
    first = np.empty(n_groups, dtype=np.int64)
    # A write in reverse order leaves the smallest position, because the last write wins.
    first[codes[::-1]] = np.arange(len(codes) - 1, -1, -1)
    return first


def scatter_reduce[ArrayT: ValueArray](
    xp: ValueNamespace[ArrayT],
    operation: GroupOperation,
    values: ArrayT,
    axis: int,
    codes: np.ndarray,
    n_groups: int,
) -> ArrayT:
    """Combine the entries of `values` along `axis` in groups.

    Args:
        xp: The array namespace of the values.
        operation: How to combine the entries of a group.
        values: The values. The size of `axis` is the length of `codes`.
        axis: The axis along which the entries are combined.
        codes: The group of each entry along the axis, from 0 to `n_groups - 1`. Each
            group has at least one entry.
        n_groups: The number of groups.

    Returns:
        An array with `n_groups` entries along `axis`.

    Raises:
        ValueError: If the padded form would need too many cells.
    """
    if is_numpy_namespace(xp):
        return _scatter_numpy(operation, values, axis, codes, n_groups)
    if is_jax_namespace(xp):
        return _scatter_jax(xp, operation, values, axis, codes, n_groups)
    return _padded(xp, operation, values, axis, codes, n_groups)


def _scatter_numpy[ArrayT: ValueArray](
    operation: GroupOperation,
    values: ArrayT,
    axis: int,
    codes: np.ndarray,
    n_groups: int,
) -> ArrayT:
    moved = np.moveaxis(cast(Any, values), axis, 0)
    if operation in ("min", "max"):
        # The first entry of each group is the start. The entries of the group, including
        # the first one, then change it.
        out = moved[_first_positions(codes, n_groups)]
    else:
        dtype = accumulation_dtype(np, moved.dtype, operation)
        identity = 0 if operation == "sum" else 1
        out = np.full((n_groups, *moved.shape[1:]), identity, dtype=dtype)
    _NUMPY_UFUNCS[operation].at(out, codes, moved)
    return cast(ArrayT, np.moveaxis(out, 0, axis))


def _scatter_jax[ArrayT: ValueArray](
    xp: ValueNamespace[ArrayT],
    operation: GroupOperation,
    values: ArrayT,
    axis: int,
    codes: np.ndarray,
    n_groups: int,
) -> ArrayT:
    jnp = cast(Any, xp)
    moved = jnp.moveaxis(values, axis, 0)
    if operation in ("min", "max"):
        out = jnp.take(moved, jnp.asarray(_first_positions(codes, n_groups)), axis=0)
    else:
        dtype = accumulation_dtype(xp, moved.dtype, operation)
        identity = jnp.zeros if operation == "sum" else jnp.ones
        out = identity((n_groups, *moved.shape[1:]), dtype=dtype)
    out = getattr(out.at[codes], _JAX_METHODS[operation])(moved)
    return cast(ArrayT, jnp.moveaxis(out, 0, axis))


def _group_positions(codes: np.ndarray, n_groups: int) -> tuple[np.ndarray, np.ndarray]:
    """Return a matrix of positions with one row for each group and one column for each
    member, and a mask of the columns that are real members. The positions of the other
    cells are the position of the first member."""
    order = np.argsort(codes, kind="stable")
    sizes = np.bincount(codes, minlength=n_groups)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    offset = np.arange(int(sizes.max()))[None, :]
    mask = offset < sizes[:, None]
    flat = np.where(mask, starts[:, None] + offset, starts[:, None])
    return order[flat], mask


def _padded[ArrayT: ValueArray](
    xp: ValueNamespace[ArrayT],
    operation: GroupOperation,
    values: ArrayT,
    axis: int,
    codes: np.ndarray,
    n_groups: int,
) -> ArrayT:
    positions, mask = _group_positions(codes, n_groups)
    if positions.size > MAX_PADDING_FACTOR * len(codes):
        raise ValueError(
            f"The groups are too uneven for this array library: the padded form needs "
            f"{positions.size} cells for {len(codes)} entries. Use NumPy or JAX values, "
            "or a lazy array."
        )

    ndim = len(values.shape)
    taken = xp.take(values, xp.asarray(positions.reshape(-1)), axis=axis)
    shape = (*values.shape[:axis], *positions.shape, *values.shape[axis + 1 :])
    dense = xp.reshape(taken, cast(tuple[int, ...], shape))
    mask_shape = (*(1,) * axis, *mask.shape, *(1,) * (ndim - axis - 1))
    member_mask = xp.asarray(mask.reshape(mask_shape))

    member_axis = axis + 1
    if operation in ("sum", "prod"):
        dense = xp.astype(dense, accumulation_dtype(xp, dense.dtype, operation))
        dense = xp.where(member_mask, dense, 0 if operation == "sum" else 1)
    else:
        # A padded cell holds the first member of its group, which does not change the
        # minimum or the maximum.
        first = index_axis(xp, dense, member_axis, slice(0, 1))
        dense = xp.where(member_mask, dense, first)
    return getattr(xp, operation)(dense, axis=member_axis)
