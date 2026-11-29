# NumPy functions

NumPy calls the methods `__array_ufunc__` and `__array_function__` of an argument when
the argument has them. The three implementations of `polder` define both methods. A
NumPy function or ufunc that has a `polder` function with the same meaning therefore
calls that function. The labels are aligned and kept, as for the `polder` function.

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
array = pld.from_values_and_labels(values, labels)

# Both calls return the same array.
np.sin(array)
pld.sin(array)

# The result has the labels of the first axis.
np.sum(array, axis=1)
```

JAX has no dispatch method for a custom container. A call such as `jnp.sin(array)`
raises a `TypeError`. Call the functions of `polder` for JAX values.

## Ufuncs

A ufunc with a `polder` function of the same meaning accepts labeled arrays and scalars.
A NumPy scalar and a NumPy array without dimensions are scalars. The reflected operators
of NumPy scalars also work.

```{.python continuation}
np.add(array, array)
np.float64(2) * array
```

The method `reduce` of `np.add`, `np.multiply`, `np.logical_and`, `np.logical_or`,
`np.minimum` and `np.maximum` calls `sum`, `prod`, `all`, `any`, `min` and `max`. The
arguments are `axis` and `keepdims`. As in NumPy, the default of `axis` is 0.

```{.python continuation}
np.add.reduce(array, axis=1)
```

All other methods of a ufunc, the arguments `out`, `where`, `dtype` and `casting`, and
the ufuncs without a `polder` function raise a `TypeError`.

A NumPy array with dimensions has no labels, so a ufunc with such an operand raises a
`TypeError`. Create a labeled array with `from_values_and_labels` first.

```{.python continuation}
try:
    np.ones((2, 3)) * array
except TypeError:
    print("TypeError")
```

## Functions

The functions with an adapter are the reductions, the cumulative functions, `diff`,
`concatenate`, `where`, `clip`, `transpose`, `moveaxis`, `expand_dims`, `squeeze`,
`flip`, `roll`, `take`, `tensordot`, `astype`, the `*_like` functions,
`broadcast_arrays`, `unstack`, `real`, `imag` and `round`. The adapter has the arguments
of the NumPy function. It passes `ddof` as `correction`, and it raises a `TypeError` for
an argument that `polder` does not support, such as `out`, `where` or `initial`.

A NumPy function without an adapter raises a `TypeError`. The message names an
alternative when there is one.

| NumPy function            | Alternative                           |
| ------------------------- | ------------------------------------- |
| `np.sort`                 | `sort_by_labels`                      |
| `np.argsort`              | `np.argsort(array.values())`          |
| `np.nonzero`, `np.unique` | The same function on `array.values()` |
| `np.reshape`, `np.ravel`  | The methods `pivot` and `unpivot`     |

```{.python continuation}
try:
    np.sort(array)
except TypeError as error:
    print(error)
```

## Conversion

`np.asarray(array)` and `np.array(array)` raise a `TypeError`, because a conversion
drops the labels. Use `array.values()` to get the values.
