"""Support for the protocols that NumPy uses to dispatch to other array types."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NoReturn

import numpy as np

from polder.numpy_protocol.functions import dispatch_function
from polder.numpy_protocol.ufuncs import dispatch_ufunc


class NumpyProtocolMixin:
    """The NumPy protocol methods of a frame-labeled array.

    An object without these methods is a Python object for NumPy, and NumPy does not
    raise an error for it. A call such as `np.ones(3) * array` then returns an object
    array that contains polder arrays, and `np.sum(array)` returns the array without a
    sum. The methods of this class give NumPy functions and ufuncs the semantics of the
    polder function with the same meaning. The conversion to a NumPy array is an error,
    because it drops the labels."""

    def __array_ufunc__(
        self, ufunc: np.ufunc, method: str, *inputs: Any, **kwargs: Any
    ) -> Any:
        """Call the polder function for a ufunc such as `np.sin`, or `np.add.reduce`.

        The method returns `NotImplemented` for other methods of a ufunc, for the
        arguments `out`, `where`, `dtype` and `casting`, and for a NumPy array operand
        with more than zero dimensions, because such an operand has no labels. NumPy
        then raises a `TypeError`."""
        return dispatch_ufunc(ufunc, method, inputs, kwargs)

    def __array_function__(
        self,
        func: Callable[..., Any],
        types: tuple[type, ...],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        """Call the polder function for a NumPy function such as `np.sum`.

        A NumPy function without a polder function with the same meaning raises a
        `TypeError`. The message names an alternative when there is one."""
        return dispatch_function(func, types, args, kwargs)

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> NoReturn:
        """A conversion to a NumPy array would drop the labels, so it raises an error."""
        raise TypeError(
            "A frame-labeled array does not convert to a NumPy array, because the "
            "conversion drops the labels. Use `values()` to get the values."
        )
