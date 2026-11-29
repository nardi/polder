"""Expressions that Narwhals does not have, written for the native API of a backend.

The package has one module for each backend. A module defines the functions `column` and
`with_column` for its native frame type, and one function for each expression, named as
the expression method that Narwhals would have. The function takes a native expression
and returns a native expression. The modules do not refer to other parts of polder, so
they can move into the Narwhals module of their backend.

The module of a backend is imported on first use, so importing polder imports no backend.
A backend without a module, or a module without a function, does not support the
expression."""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any

import narwhals as nw

_MODULES: dict[nw.Implementation, str] = {
    nw.Implementation.POLARS: "polder.lazy.native.polars",
    nw.Implementation.DUCKDB: "polder.lazy.native.duckdb",
    nw.Implementation.PANDAS: "polder.lazy.native.pandas",
    nw.Implementation.PYARROW: "polder.lazy.native.pyarrow",
}


def native_function(frame: Any, name: str) -> tuple[ModuleType, Any] | None:
    """Return the module and the function for an expression, or `None` when the backend of
    the frame has no such function."""
    module_name = _MODULES.get(frame.implementation)
    if module_name is None:
        return None
    module = importlib.import_module(module_name)
    function = getattr(module, name, None)
    return (module, function) if function is not None else None


def _wrap_like(frame: Any, native: Any) -> Any:
    """Wrap a native frame in the kind of Narwhals frame that `frame` has. Narwhals wraps
    the table of PyArrow and the frame of pandas as an eager frame, also when the input
    was a lazy frame."""
    wrapped = nw.from_native(native)
    if isinstance(frame, nw.LazyFrame) and isinstance(wrapped, nw.DataFrame):
        return wrapped.lazy()
    return wrapped


def apply_to_columns[FrameT: (nw.DataFrame[Any], nw.LazyFrame[Any])](
    frame: FrameT, name: str, columns: list[str], *, output: str = "value"
) -> FrameT:
    """Apply the native expression `name` to columns of a frame, and store the result in
    the column `output`.

    Raises:
        NotImplementedError: If the backend of the frame has no function for `name`.
    """
    found = native_function(frame, name)
    if found is None:
        raise NotImplementedError(
            f"The backend {frame.implementation} of the lazy array has no "
            f"implementation of `{name}`. Convert the array to the eager "
            "implementation with `convert`."
        )
    module, function = found
    expression = function(*[module.column(column) for column in columns])
    return _wrap_like(frame, module.with_column(frame.to_native(), output, expression))


def apply_to_value[FrameT: (nw.DataFrame[Any], nw.LazyFrame[Any])](
    frame: FrameT, name: str
) -> FrameT:
    """Apply the native expression `name` to the column `value` of a frame."""
    return apply_to_columns(frame, name, ["value"])


def apply_group_aggregate[FrameT: (nw.DataFrame[Any], nw.LazyFrame[Any])](
    frame: FrameT, name: str, keys: list[str], column: str = "value"
) -> FrameT:
    """Aggregate a column with the native aggregation `name`, for each group of `keys`.

    The result has the key columns and the column `value`. Without keys the result has one
    row.

    Raises:
        NotImplementedError: If the backend of the frame has no function for `name`.
    """
    found = native_function(frame, name)
    if found is None:
        raise NotImplementedError(
            f"The backend {frame.implementation} of the lazy array has no "
            f"implementation of `{name}`. Convert the array to the eager "
            "implementation with `convert`."
        )
    module, function = found
    expression = function(module.column(column))
    return _wrap_like(
        frame, module.aggregate(frame.to_native(), keys, expression, "value")
    )
