# Indexed arrays

An `IndexedArray` is a value array for the eager implementation. It follows the array
API, so you can pass it as the `values` argument of `from_values_and_labels`. It reduces
the number of copies that a chain of label operations makes. The label operations of an
eager array, such as `align`, reorder the values with an integer array. An
`IndexedArray` stores this integer array and applies it later.

## Structure

An `IndexedArray` has a tuple of arrays, the chunks. The chunks are concatenated along
one axis, the chunk axis. Each axis can also have a map, which is an array of positions.
The values of the array are the chunks after the maps are applied.

```python
import numpy as np
from polder.indexed import IndexedArray, override_min_chunk_length

# The limit of 0 keeps the short chunks of this example. See "Chunk length" below.
with override_min_chunk_length(0):
    array = IndexedArray([np.arange(6.0).reshape(3, 2), np.arange(6.0, 10.0).reshape(2, 2)])
array.shape  # (5, 2)
array.layout  # (3, 2)
```

## Pending maps

An index with an integer array only creates a map. A second index with an integer array
combines the two maps into one map. The values are copied when the array needs them in
order, for example in `compute` or in `numpy.asarray`.

```{.python continuation}
reordered = array[np.array([4, 0, 3])][np.array([2, 0])]
reordered.has_pending_maps  # True
reordered.compute()
```

An index with integers, slices or `None` does not create a map. It creates a view of the
chunks. A slice along the chunk axis removes the chunks that it does not include.

## Functions

The namespace has a rule for each function that can keep the chunks and the maps. These
are the elementwise functions, the reductions that use `sum`, `prod`, `min`, `max`,
`all`, `any` and `mean`, and the functions `take`, `concat`, `permute_dims`, `flip`,
`expand_dims` and `squeeze`. The reductions apply the maps of the reduced axes only.

Any other function computes its operands into one array of the buffer library and calls
the function of that library. Examples are `matmul`, `sort` and `cumulative_sum`. The
result of such a function has one chunk. The result is correct, but the function copies
the values.

An operation on two arrays keeps the chunks and the maps when both arrays have equal
maps and chunks with equal shapes. Otherwise the operation applies the maps of both
arrays and splits them into the layout of the array with the fewest chunks.

## Chunk length

Each chunk adds a call of the buffer library to each operation. An operation that
returns chunks with a mean length below a limit merges the chunks into one chunk. The
function `polder.indexed.min_chunk_length` returns the limit for a namespace. The block
`override_min_chunk_length` changes the limit for all namespaces.

## JAX

An `IndexedArray` is a JAX pytree. The chunks are the leaves and the maps are static
data. A function that `jax.jit` traces gathers with constant positions, so a chain of
index operations on an array adds one `gather` to the jaxpr. The function `jax.jit`
compiles again when the positions of a map change.

## Updates

The attribute `at` returns a copy with changed entries, as `array_api_extra.at` does.
Assignment with `array[key] = value` changes the array in place. It first computes the
pending maps, so it cannot write through to the original buffers of an array with maps.
