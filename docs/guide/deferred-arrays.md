# Deferred arrays

The deferred implementation, `DeferredFrameLabeledArray`, keeps the values in arrays and
the labels in Narwhals LazyFrames. An operation does not move values or collect labels.
It only records the operation. The call of `values()` collects the label frames once and
then evaluates all recorded operations on the value arrays.

The [eager implementation](eager-arrays.md) aligns the labels of each operation at the
time of the call. The [lazy implementation](lazy-arrays.md) stores one row for each
element. The deferred implementation stores one row for each label and keeps the values
in a dense array. A chain of filters and joins on the labels therefore works on label
frames only, and the values are gathered one time at the end.

## Creating a deferred array

Pass `implementation=pld.DEFERRED` to `from_values_and_labels`. The values are an array
of any buffer library, such as NumPy, JAX or [`IndexedArray`](indexed-arrays.md).

```python
import narwhals as nw
import numpy as np
import polars as pl

import polder as pld

values = np.array([
    [1.0, 2.0, 3.0],
    [4.0, 5.0, 6.0],
])
labels = [
    pl.DataFrame({"city": ["Amsterdam", "Rotterdam"]}),
    pl.DataFrame({"year": [2021, 2022, 2023]}),
]

array = pld.from_values_and_labels(values, labels, implementation=pld.DEFERRED)
```

`from_frame` is not available for the deferred implementation. Convert a lazy array
instead, or create the array from values and labels.

## Recorded operations

Operations work as for the other implementations. The label frames are not collected
when you call them.

```{.python continuation}
shifted = pld.from_values_and_labels(
    values[::-1], [labels[0][::-1], labels[1]], implementation=pld.DEFERRED
)
total = array + shifted
amsterdam = total[nw.col("city") == "Amsterdam"]
yearly = pld.sum(total, axis=1)
```

The call of `values()` collects the label frames of all pending operations together and
evaluates the operations.

```{.python continuation}
# The result is array([[2., 4., 6.]]).
amsterdam.values()
# The result is array([12., 30.]).
yearly.values()
```

The array stores the result of the first evaluation. Later calls of `values()` do not
collect again. The method `collect` evaluates the array and returns a new array that has
the stored result.

## Label checks

An alignment needs the label rows, so the operation cannot raise an error when you call
it. The array stores a check for each possible error instead. The methods `values`,
`labels`, `shape` and `collect` evaluate the checks and raise the error.

```{.python continuation}
other = pld.from_values_and_labels(
    values,
    [pl.DataFrame({"city": ["Utrecht", "Leiden"]}), labels[1]],
    implementation=pld.DEFERRED,
)
# No error is raised here.
mismatch = array + other
try:
    mismatch.values()
except pld.exceptions.LabelAlignmentError as error:
    print(error)
```

The checks are the following.

1. The label rows of the axis are unique, when the array does not know that they are.
2. Each label row of one array has a match in the other array.
3. The two arrays have the same number of label rows.

The checks have a cost. The frames of the arrays must be joined to count the rows and
the missing matches, so the query plan cannot skip the join of the full frames. See
[Measurements](#measurements).

## Conversion

`convert` changes the implementation. A conversion from a deferred array to an eager
array evaluates the array.

```{.python continuation}
eager = pld.convert(total, implementation=pld.EAGER)
deferred = pld.convert(eager, implementation=pld.DEFERRED)
```

## Operations without a recorded rule

The deferred implementation records the elementwise functions, the reductions that have
no `over` argument, `where`, `clip`, `astype`, the functions that end in `_like`,
`permute_dims`, `moveaxis`, `matrix_transpose`, and the indexing by an expression, a
slice with a positive step or an array of positions.

All other operations evaluate the array first, run the eager operation and wrap the
result. These are the operations with an `over` argument, `flip`, `roll`, the cumulative
functions, `matmul`, `concat`, `pivot`, `diff`, the indexing by an integer or a mapping,
and the slices with a negative step. A binary operation on arrays with different
dimension counts, or on a labeled and an unlabeled axis, also uses this rule. The
evaluation of these operations collects the frames at the time of the call.

## Limits

A deferred array is not a JAX pytree, so you cannot pass it to `jax.jit`. Indexing of
`values` does not use the labels, so `array.values[0]` evaluates the whole array.

## Measurements

`benchmarks/run.py` has a chain of additions and filters on four arrays with random
label order. The labels have an integer column and a string column with 100 groups.

| Entries   | Eager  | Deferred | Deferred without checks |
| --------- | ------ | -------- | ----------------------- |
| 1,000,000 | 270 ms | 340 ms   | 53 ms                   |

The deferred implementation is slower than the eager implementation with the checks. The
cost is the join of the full frames for the row count and the missing matches. The
unique check is not the main cost, and a change of the optimizer of Polars to share the
common parts of the plan has no effect on the time. Without the checks, the chain is
five times faster than the eager implementation.
