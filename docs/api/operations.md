# Operations

Generic operations defined for any frame-labeled array. The unary functions are all
re-exported at the top level, so they are available as `pld.sin`, `pld.sqrt`, and so on.

## Unary elementwise functions

These follow the [array API](https://data-apis.org/array-api/latest/) unary set. Each takes
a single frame-labeled array and returns an array with the same labels and transformed
values, with the signature `f(arr) -> arr`. See
[Mathematical operations](../guide/math-operations.md) for an introduction. Use
`import polder as pld` and call `pld.abs` and `pld.round`, so that the functions do not
replace the Python builtins. The `polder.operations` modules define them as `abs_` and
`round_`.

Every function below is supported on [eager arrays](../guide/eager-arrays.md). The ones
marked in the *Lazy* column are also implemented for
[lazy arrays](../guide/lazy-arrays.md). The others raise `NotImplementedError` on a lazy
array until they are implemented.

The *Lazy* column says "yes" where a lazy implementation exists today.

### Sign and magnitude

| Function | Meaning | Lazy |
| --- | --- | --- |
| `pos(arr)` | Unary plus (`+arr`). | yes |
| `neg(arr)` | Negation (`-arr`). | yes |
| `abs(arr)` | Absolute value. | yes |
| `sign(arr)` | Sign of each element. | no |
| `signbit(arr)` | Whether the sign bit is set. | yes |
| `reciprocal(arr)` | Elementwise `1 / arr`. | yes |
| `square(arr)` | Elementwise `arr ** 2`. | yes |
| `sqrt(arr)` | Square root. | yes |

### Rounding

| Function | Meaning | Lazy |
| --- | --- | --- |
| `ceil(arr)` | Round up to the nearest integer. | yes |
| `floor(arr)` | Round down to the nearest integer. | yes |
| `round(arr)` | Round to the nearest integer. | yes |
| `trunc(arr)` | Round toward zero. | no |

### Exponentials and logarithms

| Function | Meaning | Lazy |
| --- | --- | --- |
| `exp(arr)` | Exponential. | yes |
| `expm1(arr)` | `exp(arr) - 1`, accurate for small values. | yes |
| `log(arr)` | Natural logarithm. | yes |
| `log1p(arr)` | `log(1 + arr)`, accurate for small values. | no |
| `log2(arr)` | Base-2 logarithm. | yes |
| `log10(arr)` | Base-10 logarithm. | yes |

### Trigonometric and hyperbolic

| Function | Meaning | Lazy |
| --- | --- | --- |
| `sin(arr)`, `cos(arr)`, `tan(arr)` | Trigonometric functions. | `sin`, `cos` |
| `asin(arr)`, `acos(arr)`, `atan(arr)` | Inverse trigonometric functions. | no |
| `sinh(arr)`, `cosh(arr)`, `tanh(arr)` | Hyperbolic functions. | no |
| `asinh(arr)`, `acosh(arr)`, `atanh(arr)` | Inverse hyperbolic functions. | no |

### Classification and complex numbers

| Function | Meaning | Lazy |
| --- | --- | --- |
| `isfinite(arr)` | Whether each element is finite. | yes |
| `isinf(arr)` | Whether each element is infinite. | no |
| `isnan(arr)` | Whether each element is NaN. | yes |
| `real(arr)` | Real part of a complex array. | no |
| `imag(arr)` | Imaginary part of a complex array. | no |
| `conj(arr)` | Complex conjugate. | no |

### Bitwise and logical

| Function | Meaning | Lazy |
| --- | --- | --- |
| `invert(arr)` | Bitwise inversion (`~arr`). | yes |
| `bitwise_invert(arr)` | Bitwise inversion, named form. | yes |
| `logical_not(arr)` | Logical NOT. | yes |

## Functions with more than one operand

Each binary operator has a function form with the name of the array API. The functions
`atan2`, `hypot`, `copysign`, `logaddexp`, `maximum`, `minimum`, `nextafter`, `logical_and`,
`logical_or` and `logical_xor` have no operator. An operand is an array or a Python scalar,
and at least one operand must be an array. The arrays are aligned as in a binary operator.
A scalar is passed to the array library as it is, so it takes the data type of the array.
The builtin `pow` has the name `pow_` in `polder.operations`, and the package exports it as
`pld.pow`.

| Function | Meaning | Operator | Lazy |
| --- | --- | --- | --- |
| `add(x1, x2)` | Sum. | `+` | yes |
| `subtract(x1, x2)` | Difference. | `-` | yes |
| `multiply(x1, x2)` | Product. | `*` | yes |
| `divide(x1, x2)` | True division. | `/` | yes |
| `floor_divide(x1, x2)` | Division rounded down. | `//` | yes |
| `remainder(x1, x2)` | Remainder of the floor division. | `%` | yes |
| `pow(x1, x2)` | Power. | `**` | yes |
| `bitwise_and(x1, x2)`, `bitwise_or(x1, x2)`, `bitwise_xor(x1, x2)` | Bitwise operations. | `&`, `\|`, `^` | no |
| `bitwise_left_shift(x1, x2)`, `bitwise_right_shift(x1, x2)` | Shifts. | `<<`, `>>` | no |
| `less(x1, x2)`, `less_equal(x1, x2)`, `greater(x1, x2)`, `greater_equal(x1, x2)` | Comparisons. | `<`, `<=`, `>`, `>=` | yes |
| `equal(x1, x2)`, `not_equal(x1, x2)` | Equality. | `==`, `!=` | yes |
| `atan2`, `hypot`, `copysign`, `logaddexp`, `nextafter` | Floating point functions. | none | no |
| `maximum`, `minimum` | Larger and smaller entry. | none | no |
| `logical_and`, `logical_or`, `logical_xor` | Logical operations. | none | no |

The function `where(condition, x1, x2)` chooses entries from two arrays, and
`clip(x, min, max)` limits the entries to a range. They align all their array operands.

```python
import numpy as np
import polars as pl

import polder as pld

x = pld.from_values_and_labels(np.array([1.0, 5.0, 9.0]), [pl.DataFrame({"i": [0, 1, 2]})])

assert pld.maximum(x, 4.0).values().tolist() == [4.0, 5.0, 9.0]
assert pld.where(x > 4.0, x, 0.0).values().tolist() == [0.0, 5.0, 9.0]
assert pld.clip(x, min=2.0, max=6.0).values().tolist() == [2.0, 5.0, 6.0]
```

## Applying a function to the values

`map_elementwise` applies a function that polder does not wrap, such as a function from
`jax.scipy.special`. The function is called one time with the aligned value arrays, and it
must act on each entry alone. polder cannot check this in general, so the labels of the
result are only correct for such a function.

```{.python continuation}
import jax.numpy as jnp

y = pld.from_values_and_labels(jnp.array([0.5, 1.0, 1.5]), [pl.DataFrame({"i": [0, 1, 2]})])
z = pld.map_elementwise(jnp.sin, y)
assert z.labels(0).columns == ["i"]
```

For a function that is not elementwise, call it on `array.values()` and create a new array
with `from_values_and_labels`. The code then states the labels.

::: polder.operations.binary.map_elementwise

::: polder.operations.binary.where

::: polder.operations.binary.clip

## Axes

These functions change the order, the number or the selection of the axes of an array. Each
one applies the same action to the labels as to the values, so a label row stays with its
entry.

| Function | Meaning |
| --- | --- |
| `permute_dims(x, axes)`, `moveaxis(x, source, destination)`, `matrix_transpose(x)` | Change the order of the axes. The label frames move with their axes. |
| `expand_dims(x, axis=0)` | Add an unlabeled axis of size 1. It is the same as an index with `None`. |
| `squeeze(x, axis)` | Remove unlabeled axes of size 1. A labeled axis raises `ValueError`, also when its size is 1. Remove it with an integer index. |
| `flip(x, axis=None)`, `roll(x, shift, axis=None)` | Reverse or shift the entries. The labels move with the entries, so only the stored order changes. |
| `take(x, indices, axis=None)` | Select entries by their positions. The indices must be concrete. |
| `sort_by_labels(x, axis, by, descending=False)` | Sort the entries of an axis by label columns. Equal rows keep their stored order. |
| `broadcast_arrays(*arrays)` | Align arrays and broadcast their unlabeled axes. The broadcast axis gets the labels of the array that has them. |

There is no function that sorts by the values of the array, because the order of the labels
would then depend on the values, and no function could work under `jax.jit` with it.
`sort_by_labels` sorts by label columns instead. To sort by values outside of `jax.jit`, index
with the positions: `array[np.argsort(array.values())]`.

```python
import numpy as np
import polars as pl

import polder as pld

array = pld.from_values_and_labels(
    np.array([3.0, 1.0, 2.0]), [pl.DataFrame({"id": [2, 0, 1]})]
)

by_label = pld.sort_by_labels(array, 0, "id")
assert by_label.values().tolist() == [1.0, 2.0, 3.0]
assert by_label.labels(0)["id"].to_list() == [0, 1, 2]
```

## Joining and splitting

`concat` joins arrays along an existing axis. The label frames of that axis are concatenated,
so they must have the same columns, and all other axes are aligned. `stack` joins arrays
along a new axis. It has a required `labels` argument with one row for each array. `unstack`
splits an array along an axis. Neither function checks the rows of the joined labels for
repeats. A check that needs unique rows, such as an alignment that joins the frames, runs
when it is needed and stores its result.

```{.python continuation}
first = pld.from_values_and_labels(np.array([1.0, 2.0]), [pl.DataFrame({"id": [0, 1]})])
second = pld.from_values_and_labels(np.array([3.0]), [pl.DataFrame({"id": [2]})])

joined = pld.concat([first, second])
assert joined.values().tolist() == [1.0, 2.0, 3.0]

both = pld.stack([first, first * 2.0], labels=pl.DataFrame({"kind": ["a", "b"]}))
assert both.shape() == (2, 2)
```

## Differences

`diff` returns the differences of neighboring entries along an axis. Each result entry
combines two entries, so the labels of the two rows combine in the same way: every label
column of the axis is differenced too. The columns must have an integer, floating point, date,
datetime or duration type, and the difference of two dates is a duration. The function sorts
the label rows by all their columns first, so the result does not depend on the stored order of
the rows.

```python
import datetime as dt

import numpy as np
import polars as pl

import polder as pld

days = pl.DataFrame({"day": [dt.date(2024, 1, 3), dt.date(2024, 1, 1), dt.date(2024, 1, 2)]})
array = pld.from_values_and_labels(np.array([30.0, 10.0, 25.0]), [days])

change = pld.diff(array)
assert change.values().tolist() == [15.0, 5.0]
assert change.labels(0)["day"].to_list() == [dt.timedelta(days=1), dt.timedelta(days=1)]
```

To difference one label column only, use `pivot` to move the other columns to another axis
first. The rows of the result labels can repeat, for example on a regular grid. Two results
with equal label frames still combine, but a join of a repeated row raises
`DuplicateLabelError`. The arguments `prepend` and `append` of the array API are not
supported. Use `concat` before the call. The lazy implementation does not support `diff` yet.

## Products

`matmul`, `tensordot` and `vecdot` contract axes. They align the contracted axes first, so the
label rows of a contracted axis must match, in any order. A contracted axis is removed from the
result. `matmul` is the function form of the `@` operator. It handles vectors and stacks of
matrices, and the stack axes are aligned and broadcast as in a binary operation. `tensordot`
contracts pairs of axes, and the result has the remaining axes of the first array followed by
the remaining axes of the second array. `vecdot` aligns the arrays along all axes and
contracts one axis. The `linalg` and `fft` extensions of the array API are not part of polder.
Apply such a function that keeps the shape with `map_elementwise` when it acts on each entry,
or call it on `array.values()` and create a new array.

```python
import numpy as np
import polars as pl

import polder as pld

left = pld.from_values_and_labels(
    np.arange(6.0).reshape(2, 3), [pl.DataFrame({"i": [0, 1]}), pl.DataFrame({"k": [0, 1, 2]})]
)
# The rows of the contracted axis "k" can be in another order.
right = pld.from_values_and_labels(
    np.array([[2.0], [1.0], [0.0]]), [pl.DataFrame({"k": [2, 1, 0]}), pl.DataFrame({"j": [0]})]
)

product = pld.matmul(left, right)
assert product.values().tolist() == [[0.0 * 0 + 1.0 * 1 + 2.0 * 2], [3.0 * 0 + 4.0 * 1 + 5.0 * 2]]
```

## Reductions

A reduction combines the entries along one or more axes. It removes the reduced axes and
their labels. With `keepdims=True`, a reduced axis stays as an unlabeled axis of size 1,
which broadcasts in a later binary operation. The argument `axis` accepts an integer, a
negative integer that counts from the last axis, a tuple of integers, or `None` for all
axes. A reduction over all axes returns an array with zero dimensions.

| Function | Meaning |
| --- | --- |
| `sum`, `prod`, `mean` | Sum, product and mean. `sum` and `prod` accept `dtype`. |
| `min`, `max` | Smallest and largest entry. |
| `std`, `var` | Standard deviation and variance. They accept `correction`. |
| `all`, `any` | Test whether all or any entry is true. |
| `count_nonzero` | The number of entries that are not zero. |
| `argmin`, `argmax` | The position of the smallest and the largest entry along one axis. |
| `cumulative_sum`, `cumulative_prod` | Cumulative sum and product along one axis. The labels do not change. |

The functions `argmin` and `argmax` return positions in the stored order of the labels of the
axis, as the array API defines them. A position is only valid for the label order of that
array. The cumulative functions accumulate in the stored order. Call `sort_by_labels` first when the order must
follow the labels.

### Reducing over label columns

The argument `over` is an alternative to `axis`. It is a mapping from an axis to the label
columns of that axis that the reduction combines. The entries that have equal values in the
other label columns form a group, and the result has one row for each group, in the order of
the first appearance of the group. This gives the result of a `pivot` of the columns followed
by a reduction along the new axis, without the dense intermediate array.

```python
import numpy as np
import polars as pl

import polder as pld

labels = pl.DataFrame({
    "city": ["Amsterdam", "Amsterdam", "Utrecht", "Utrecht", "Utrecht"],
    "district": ["a", "b", "a", "b", "c"],
})
sales = pld.from_values_and_labels(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), [labels])

per_city = pld.sum(sales, over={0: ["district"]})
assert per_city.values().tolist() == [3.0, 12.0]
assert per_city.labels(0)["city"].to_list() == ["Amsterdam", "Utrecht"]
```

NumPy and JAX arrays use a scatter of their library for the groups. Other array libraries use
a padded form that has one row for each group and one column for each member. It raises a
`ValueError` when the groups are so uneven that the padded form needs more than 8 times as
many cells as the array has entries. `argmin` and `argmax` do not accept `over`. The lazy
implementation does not support reductions yet.

## Alignment

The `align` function reorders arrays so that their labels match. See
[Alignment](../guide/alignment.md) for an introduction.

::: polder.operations.align.align

## Data types and devices

These functions keep the labels and change the values. See
[Shape, type and device](../guide/eager-arrays.md#shape-type-and-device) for an
introduction. The lazy implementation does not support them yet.

::: polder.operations.data_types.astype

::: polder.operations.data_types.to_device

## Arrays like another array

These functions create an array with the shape and the labels of another array.

::: polder.operations.like.zeros_like

::: polder.operations.like.ones_like

::: polder.operations.like.empty_like

::: polder.operations.like.full_like
