"""The handler for `__array_function__`, which maps NumPy functions to polder functions.

Each adapter has the parameters of the NumPy function. It rejects the arguments that
polder does not support and calls the polder function with the remaining arguments."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np


class _Unset:
    """The type of `UNSET`."""

    def __repr__(self) -> str:
        return "UNSET"


UNSET: Any = _Unset()
"""The default of an argument that the NumPy function accepts, but polder does not."""

FUNCTION_ADAPTERS: dict[Callable[..., Any], Callable[..., Any]] = {}
"""The adapter for each supported NumPy function."""

ALTERNATIVES: Mapping[str, str] = {
    "sort": "Use `sort_by_labels`.",
    "argsort": "Use `np.argsort(array.values())`.",
    "nonzero": "Use `np.nonzero(array.values())`.",
    "unique": "Use `np.unique(array.values())`.",
    "reshape": "Use the methods `pivot` and `unpivot`.",
    "ravel": "Use the methods `pivot` and `unpivot`.",
}
"""The text of the error for NumPy functions that have a different polder function."""


def _polder() -> Any:
    """The `polder` module. It is imported when a function is called, because the array
    classes import this module."""
    import polder

    return polder


def _implements(*names: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Register an adapter for each NumPy function with one of the names. A name that
    this version of NumPy does not have is ignored."""

    def register(adapter: Callable[..., Any]) -> Callable[..., Any]:
        for name in names:
            function = getattr(np, name, None)
            if function is not None:
                FUNCTION_ADAPTERS[function] = adapter
        return adapter

    return register


def _reject(function_name: str, **arguments: Any) -> None:
    """Raise a `TypeError` for each argument that is set to another value than the default
    of NumPy. The values `UNSET` and `None` are defaults, and `where=True` is as well."""
    for name, value in arguments.items():
        is_default = (
            value is UNSET or value is None or (name == "where" and value is True)
        )
        if not is_default:
            raise TypeError(
                f"The argument `{name}` of `numpy.{function_name}` is not supported "
                "for frame-labeled arrays."
            )


@_implements("sum")
def _sum(
    a: Any,
    axis: Any = None,
    dtype: Any = None,
    out: Any = None,
    keepdims: bool = False,
    initial: Any = UNSET,
    where: Any = UNSET,
) -> Any:
    _reject("sum", out=out, initial=initial, where=where)
    return _polder().sum(a, axis=axis, keepdims=keepdims, dtype=dtype)


@_implements("prod")
def _prod(
    a: Any,
    axis: Any = None,
    dtype: Any = None,
    out: Any = None,
    keepdims: bool = False,
    initial: Any = UNSET,
    where: Any = UNSET,
) -> Any:
    _reject("prod", out=out, initial=initial, where=where)
    return _polder().prod(a, axis=axis, keepdims=keepdims, dtype=dtype)


@_implements("mean")
def _mean(
    a: Any,
    axis: Any = None,
    dtype: Any = None,
    out: Any = None,
    keepdims: bool = False,
    *,
    where: Any = UNSET,
) -> Any:
    _reject("mean", dtype=dtype, out=out, where=where)
    return _polder().mean(a, axis=axis, keepdims=keepdims)


def _adapt_variation(function_name: str) -> Callable[..., Any]:
    """The adapter of `std` or `var`. The argument `ddof` and the argument `correction`
    of NumPy 2 both set the `correction` of polder."""

    def adapter(
        a: Any,
        axis: Any = None,
        dtype: Any = None,
        out: Any = None,
        ddof: float = 0,
        keepdims: bool = False,
        *,
        where: Any = UNSET,
        mean: Any = UNSET,
        correction: Any = UNSET,
    ) -> Any:
        _reject(function_name, dtype=dtype, out=out, where=where, mean=mean)
        if correction is not UNSET:
            if ddof != 0:
                raise TypeError(
                    f"`numpy.{function_name}` accepts `ddof` or `correction`, not both."
                )
            ddof = correction
        return getattr(_polder(), function_name)(
            a, axis=axis, keepdims=keepdims, correction=ddof
        )

    return adapter


_implements("std")(_adapt_variation("std"))
_implements("var")(_adapt_variation("var"))


@_implements("min", "amin")
def _min(
    a: Any,
    axis: Any = None,
    out: Any = None,
    keepdims: bool = False,
    initial: Any = UNSET,
    where: Any = UNSET,
) -> Any:
    _reject("min", out=out, initial=initial, where=where)
    return _polder().min(a, axis=axis, keepdims=keepdims)


@_implements("max", "amax")
def _max(
    a: Any,
    axis: Any = None,
    out: Any = None,
    keepdims: bool = False,
    initial: Any = UNSET,
    where: Any = UNSET,
) -> Any:
    _reject("max", out=out, initial=initial, where=where)
    return _polder().max(a, axis=axis, keepdims=keepdims)


@_implements("all")
def _all(
    a: Any,
    axis: Any = None,
    out: Any = None,
    keepdims: bool = False,
    *,
    where: Any = UNSET,
) -> Any:
    _reject("all", out=out, where=where)
    return _polder().all(a, axis=axis, keepdims=keepdims)


@_implements("any")
def _any(
    a: Any,
    axis: Any = None,
    out: Any = None,
    keepdims: bool = False,
    *,
    where: Any = UNSET,
) -> Any:
    _reject("any", out=out, where=where)
    return _polder().any(a, axis=axis, keepdims=keepdims)


@_implements("argmin")
def _argmin(
    a: Any, axis: Any = None, out: Any = None, *, keepdims: bool = False
) -> Any:
    _reject("argmin", out=out)
    return _polder().argmin(a, axis=axis, keepdims=keepdims)


@_implements("argmax")
def _argmax(
    a: Any, axis: Any = None, out: Any = None, *, keepdims: bool = False
) -> Any:
    _reject("argmax", out=out)
    return _polder().argmax(a, axis=axis, keepdims=keepdims)


@_implements("count_nonzero")
def _count_nonzero(a: Any, axis: Any = None, *, keepdims: bool = False) -> Any:
    return _polder().count_nonzero(a, axis=axis, keepdims=keepdims)


@_implements("cumsum")
def _cumsum(a: Any, axis: Any = None, dtype: Any = None, out: Any = None) -> Any:
    _reject("cumsum", out=out)
    return _polder().cumulative_sum(a, axis=axis, dtype=dtype)


@_implements("cumprod")
def _cumprod(a: Any, axis: Any = None, dtype: Any = None, out: Any = None) -> Any:
    _reject("cumprod", out=out)
    return _polder().cumulative_prod(a, axis=axis, dtype=dtype)


@_implements("cumulative_sum")
def _cumulative_sum(
    x: Any,
    /,
    *,
    axis: Any = None,
    dtype: Any = None,
    out: Any = None,
    include_initial: bool = False,
) -> Any:
    _reject("cumulative_sum", out=out)
    if include_initial:
        raise TypeError(
            "The argument `include_initial` of `numpy.cumulative_sum` is not "
            "supported for frame-labeled arrays."
        )
    return _polder().cumulative_sum(x, axis=axis, dtype=dtype)


@_implements("cumulative_prod")
def _cumulative_prod(
    x: Any,
    /,
    *,
    axis: Any = None,
    dtype: Any = None,
    out: Any = None,
    include_initial: bool = False,
) -> Any:
    _reject("cumulative_prod", out=out)
    if include_initial:
        raise TypeError(
            "The argument `include_initial` of `numpy.cumulative_prod` is not "
            "supported for frame-labeled arrays."
        )
    return _polder().cumulative_prod(x, axis=axis, dtype=dtype)


@_implements("diff")
def _diff(
    a: Any, n: int = 1, axis: int = -1, prepend: Any = UNSET, append: Any = UNSET
) -> Any:
    _reject("diff", prepend=prepend, append=append)
    return _polder().diff(a, axis=axis, n=n)


@_implements("concatenate")
def _concatenate(
    arrays: Sequence[Any],
    axis: Any = 0,
    out: Any = None,
    *,
    dtype: Any = None,
    casting: Any = UNSET,
) -> Any:
    _reject("concatenate", out=out, dtype=dtype, casting=casting)
    if axis is None:
        raise TypeError(
            "The argument `axis` of `numpy.concatenate` must be an integer for "
            "frame-labeled arrays."
        )
    return _polder().concat(list(arrays), axis=axis)


@_implements("where")
def _where(condition: Any, x: Any = UNSET, y: Any = UNSET) -> Any:
    if x is UNSET or y is UNSET:
        raise TypeError(
            "`numpy.where` needs three arguments for frame-labeled arrays. Use "
            "`np.nonzero(array.values())` for the positions."
        )
    return _polder().where(condition, x, y)


@_implements("clip")
def _clip(
    a: Any,
    a_min: Any = UNSET,
    a_max: Any = UNSET,
    out: Any = None,
    *,
    min: Any = UNSET,
    max: Any = UNSET,
    **kwargs: Any,
) -> Any:
    _reject("clip", out=out, **kwargs)
    lower = a_min if min is UNSET else min
    upper = a_max if max is UNSET else max
    return _polder().clip(
        a,
        min=None if lower is UNSET else lower,
        max=None if upper is UNSET else upper,
    )


@_implements("transpose")
def _transpose(a: Any, axes: Sequence[int] | None = None) -> Any:
    if axes is None:
        axes = tuple(reversed(range(a.ndim)))
    return _polder().permute_dims(a, tuple(axes))


@_implements("moveaxis")
def _moveaxis(a: Any, source: Any, destination: Any) -> Any:
    return _polder().moveaxis(a, source, destination)


@_implements("expand_dims")
def _expand_dims(a: Any, axis: int) -> Any:
    return _polder().expand_dims(a, axis=axis)


@_implements("squeeze")
def _squeeze(a: Any, axis: Any = None) -> Any:
    if axis is None:
        raise TypeError(
            "The argument `axis` of `numpy.squeeze` is required for frame-labeled arrays."
        )
    return _polder().squeeze(a, axis=axis)


@_implements("flip")
def _flip(m: Any, axis: Any = None) -> Any:
    return _polder().flip(m, axis=axis)


@_implements("roll")
def _roll(a: Any, shift: Any, axis: Any = None) -> Any:
    return _polder().roll(a, shift, axis=axis)


@_implements("take")
def _take(
    a: Any, indices: Any, axis: Any = None, out: Any = None, mode: str = "raise"
) -> Any:
    _reject("take", out=out)
    if mode != "raise":
        raise TypeError(
            "Only `mode='raise'` of `numpy.take` is supported for frame-labeled arrays."
        )
    return _polder().take(a, indices, axis=axis)


@_implements("tensordot")
def _tensordot(a: Any, b: Any, axes: Any = 2) -> Any:
    return _polder().tensordot(a, b, axes=axes)


@_implements("astype")
def _astype(x: Any, dtype: Any, /, *, copy: bool = True, device: Any = None) -> Any:
    _reject("astype", device=device)
    return _polder().astype(x, dtype, copy=copy)


def _adapt_like(function_name: str) -> Callable[..., Any]:
    """The adapter of `zeros_like`, `ones_like` or `empty_like`."""

    def adapter(
        a: Any,
        dtype: Any = None,
        order: str = "K",
        subok: bool = True,
        shape: Any = None,
        *,
        device: Any = None,
    ) -> Any:
        _reject(function_name, shape=shape)
        if order != "K":
            raise TypeError(
                f"The argument `order` of `numpy.{function_name}` is not supported "
                "for frame-labeled arrays."
            )
        return getattr(_polder(), function_name)(a, dtype=dtype, device=device)

    return adapter


for _name in ("zeros_like", "ones_like", "empty_like"):
    _implements(_name)(_adapt_like(_name))


@_implements("full_like")
def _full_like(
    a: Any,
    fill_value: Any,
    dtype: Any = None,
    order: str = "K",
    subok: bool = True,
    shape: Any = None,
    *,
    device: Any = None,
) -> Any:
    _reject("full_like", shape=shape)
    if order != "K":
        raise TypeError(
            "The argument `order` of `numpy.full_like` is not supported for "
            "frame-labeled arrays."
        )
    return _polder().full_like(a, fill_value, dtype=dtype, device=device)


@_implements("broadcast_arrays")
def _broadcast_arrays(*args: Any, subok: bool = False) -> Any:
    return _polder().broadcast_arrays(*args)


@_implements("unstack")
def _unstack(x: Any, /, *, axis: int = 0) -> Any:
    return _polder().unstack(x, axis=axis)


@_implements("real")
def _real(val: Any) -> Any:
    return _polder().real(val)


@_implements("imag")
def _imag(val: Any) -> Any:
    return _polder().imag(val)


@_implements("round", "around")
def _round(a: Any, decimals: int = 0, out: Any = None) -> Any:
    _reject("round", out=out)
    if decimals != 0:
        raise TypeError(
            "Only `decimals=0` of `numpy.round` is supported for frame-labeled arrays."
        )
    return _polder().round(a)


def dispatch_function(
    function: Callable[..., Any],
    types: tuple[type, ...],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    """Call the polder function for a NumPy function.

    The method returns `NotImplemented` when an argument is an instance of a type that
    is neither a frame-labeled array nor a NumPy array. A NumPy function that has no
    adapter raises a `TypeError`, with the alternative when there is one."""
    from polder.numpy_protocol.mixin import NumpyProtocolMixin

    if not all(issubclass(type_, (NumpyProtocolMixin, np.ndarray)) for type_ in types):
        return NotImplemented
    adapter = FUNCTION_ADAPTERS.get(function)
    if adapter is None:
        name = getattr(function, "__name__", repr(function))
        alternative = ALTERNATIVES.get(
            name, f"Use `np.{name}(array.values())` if the labels are not needed."
        )
        raise TypeError(
            f"`numpy.{name}` is not supported for frame-labeled arrays. {alternative}"
        )
    return adapter(*args, **kwargs)
