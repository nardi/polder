# Lazy arrays

The lazy implementation, `LazyFrameLabeledArray`, is backed entirely by
[Narwhals](https://narwhals-dev.github.io/narwhals/) LazyFrames and evaluates all
operations lazily. Where the [eager implementation](eager-arrays.md) stores its values in
a real array, the lazy implementation stores everything (both values and labels) in a
relational, long format, where there is one row per array element.

This is useful when you want to express your computation in an array style but do not need
any special interoperation with array libraries, and either do not care how the values are
stored or already have your data in a DataFrame format supported by Narwhals. By staying in
that format, you keep your data in the same backend it already lives in, and you let that
backend's query engine optimize large computations.

!!! note "Early development"

    The lazy implementation does not yet support the whole protocol. The
    [limits](#limits) are listed below. For the full feature set, use the eager
    implementation.

## Creating a lazy array

There are two ways to create a lazy array.

### From values and labels

You can use the same `from_values_and_labels` function as for eager arrays, but pass
`implementation=pld.LAZY`.

```python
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

array = pld.from_values_and_labels(values, labels, implementation=pld.LAZY)
```

### From a single frame

If your data already lives in a single DataFrame in long format, `from_frame` turns it
into a one-dimensional lazy array directly. One column holds the values and the remaining
columns become the labels. The value column is called `"value"` by default, which you can
override with `value_column`.

```{.python continuation}
import narwhals as nw

frame = pl.DataFrame({
    "city": ["Amsterdam", "Rotterdam", "Utrecht"],
    "value": [1.0, 2.0, 3.0],
})

array = pld.from_frame(nw.from_native(frame), value_column="value")
```

`from_frame` produces a lazy array by default, since keeping the data in its DataFrame
backend is the whole point. An array created this way is always one-dimensional. To get a
higher-dimensional array, use `from_values_and_labels`, or reshape with
[Pivoting](pivoting.md).

### Lazy engine

By default, the lazy frames have the lazy type of the backend of the label frames. For
example, Polars label frames give Polars LazyFrames. Pass `lazy_backend` to
`from_values_and_labels`, `from_frame` or `convert` to select another engine, such as
`"duckdb"`. The `labels` method still returns frames of the original backend. The tests
run the functions with Polars, pandas and PyArrow label frames, and with DuckDB as the
engine.

```{.python continuation}
array = pld.from_values_and_labels(
    values, labels, implementation=pld.LAZY, lazy_backend="duckdb"
)
```

## Resolving lazy computations

Because the implementation is lazy, an operation does not necessarily do any work when you
call it. The work happens when you extract concrete results. As a rule, you should expect a
computation to be resolved as soon as the array values are converted to an eager form, for
example when you call `array.values()`.

```{.python continuation}
result = array * 2               # no work done yet
numpy_values = result.values()   # the computation runs here
```

`values()` returns a NumPy array regardless of the underlying DataFrame backend, by
collecting the lazy frames and reshaping the result.

If you only require a subset of the values, you can also using indexing syntax on `values` directly, which may allow for skipping some calculations:

```{.python continuation}
last_value = result.values[-1]   # only needs the final value, may skip calculating the others
```

`values()` collects the value frame and the shape frame together. An operation on arrays
with different label rows cannot raise an error when you call it, because the check
needs the data. The result stores the check instead. The methods `values`, `labels`,
`shape` and `collect` evaluate the stored checks and raise `LabelAlignmentError` or
`DuplicateLabelError`. If `config.auto_align` is `False`, the check states that the
labels have the same order, and the operation does not reorder the arrays.

You can also force the underlying frames to be collected without leaving the lazy
implementation, using `collect`. This resolves the pending computations and stores the
results in a new lazy array, which is useful when you want to materialize an intermediate
result.

```{.python continuation}
materialized = result.collect()
```

## Eager evaluation for debugging

Lazy evaluation can make errors surface far from where they originate. For debugging it can
help to evaluate eagerly, using DataFrames instead of LazyFrames internally. The
[`config.use_eager_evaluation_for_lazy_arrays`](../api/config.md) setting controls this.

```{.python continuation}
with pld.config.use_eager_evaluation_for_lazy_arrays(True):
    array = pld.from_values_and_labels(values, labels, implementation=pld.LAZY)
    # Errors now surface closer to the operation that caused them.
```

Note that some errors will still only surface lazily. For example, an invalid-shape error
may only arise when the shape is extracted, not on the operation that produced it.
The checks of an operation are evaluated when the array is computed, also with this
setting.

## What is supported

The lazy implementation supports the same functions as the eager implementation, with the
exceptions in the next section. This includes decomposition (`values`, `labels`, `shape`),
[indexing](indexing.md), equality checking with `equals`, the unary and binary
[mathematical operations](math-operations.md), the reductions, the axis functions,
`concat`, `stack`, `unstack`, `diff`, matrix products, and [pivoting](pivoting.md). The
data type of the result of an operation is the data type that NumPy returns. An array with
zero dimensions is supported.

The method `equals` collects one time. It returns `False` without a collect when the
arrays differ in their number of dimensions or in their label columns.

The function `unstack` collects the shape before it returns, because it needs the number
of arrays to return. It does not collect the values.

## Limits

These functions raise `NotImplementedError` on lazy arrays. If you need one,
[convert](conversion.md) to the eager implementation first.

- `nextafter` and `map_elementwise`, because they need an array library.
- Functions on complex values, because the long format has one real column of values.
- A function that has no Narwhals expression on a backend without native expressions.
  Polars, DuckDB, pandas and PyArrow have them. This holds for `tan`, `atan2`, `prod` and
  a few more. The error names the backend.
- `cumulative_sum`, `cumulative_prod` and `diff` on PyArrow label frames, for an array with
  more than one dimension. Narwhals does not support a window function with partitions on
  a PyArrow table. An array with one dimension works.

Some results differ from the eager implementation in an edge case.

- The Python argument `correction` of `std` and `var` is cast to an integer.
- `copysign` does not use the sign of a negative zero.
- DuckDB raises its own error for `tan` of an infinite value, and for `std` of values that
  contain NaN.
- With pandas label frames, a lazy array cannot tell a null value from NaN, because a pandas
  column has one marker for both. A null value that an operation creates is returned as NaN.

Some conditions depend on the values or the labels, so a lazy array cannot check them
when you call the function. The error is raised when the array is computed instead. This holds
for an index outside of an axis, a `squeeze` of an axis that does not have size 1, a
`flip` or `roll` of an unlabeled axis with more than one entry, labels that do not align,
and unlabeled axes that have different sizes in `concat` or `stack`.
