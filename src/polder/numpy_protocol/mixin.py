from __future__ import annotations

from typing import Any, NoReturn


class NumpyProtocolMixin:
    """The NumPy protocol methods of a frame-labeled array.

    An object without these methods is a Python object for NumPy, and NumPy does not
    raise an error for it. A call such as `np.ones(3) * array` then returns an object
    array that contains polder arrays, and `np.sum(array)` returns the array without a
    sum. The methods of this class make NumPy raise an error instead."""

    __array_ufunc__ = None
    """NumPy functions on an array and the operators of a NumPy array raise a `TypeError`
    instead of treating the array as an object."""

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> NoReturn:
        """A conversion to a NumPy array would drop the labels, so it raises an error."""
        raise TypeError(
            "A frame-labeled array does not convert to a NumPy array, because the "
            "conversion drops the labels. Use `values()` to get the values."
        )
