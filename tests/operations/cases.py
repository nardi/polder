"""The table of cases that the shared tests run for each public function.

Each entry names a function, its NumPy reference, the domain of its inputs and the rule
for the labels of its result. The tests in `test_cases.py` run each entry with each value
array type, with shuffled labels, under `jax.jit`, and with other values."""

from __future__ import annotations

import operator
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

import polder as pld
from polder.operations import unary as unary_module


@dataclass(frozen=True)
class Case:
    name: str
    function: Callable[..., Any]
    """The function under test. It takes frame-labeled arrays."""
    reference: Callable[..., Any]
    """The NumPy function that gives the expected values."""
    arity: int = 1
    domain: str = "any"
    """The range of the input values. See `make_values`."""
    domains: tuple[str, ...] | None = None
    """The range of the values of each input, when they differ."""
    shapes: tuple[tuple[int, ...], ...] = ((4, 3),)
    """The shape of each input."""
    axes: tuple[tuple[str | None, ...], ...] | None = None
    """The name of each axis of each input. Axes with the same name have the same labels.
    The default gives each input the names `a`, `b`, `c`, and so on."""
    result_axes: tuple[str | None, ...] | None = None
    """The name of each axis of the result, with `None` for an unlabeled axis. The default
    is the names of the first input."""
    covers: str | None = None
    """The name of the public function that the case tests, when it differs from the name
    of the case."""
    build_labels: Callable[[int], list[pl.DataFrame | None]] | None = None
    """A function that makes the label frames of an input, instead of the names in `axes`."""
    expected_labels: (
        Callable[[list[list[pl.DataFrame | None]]], list[pl.DataFrame | None]] | None
    ) = None
    """A function that makes the label frames of the result from the label frames of the
    inputs, instead of the names in `result_axes`."""
    lazy: bool = False
    """Whether the lazy implementation supports the function."""
    lazy_function: Callable[..., Any] | None = None
    """The function to call on lazy arrays, when it differs from `function`. A lazy array
    has no array namespace."""
    jit: bool = True
    """Whether the function works on JAX arrays under `jax.jit`."""
    check_values: bool = True
    """Whether the values of the result are defined and compared with the reference."""


_UNARY_REFERENCE: dict[str, Callable[..., Any]] = {
    "pos": np.positive,
    "neg": np.negative,
    "abs_": np.abs,
    "invert": np.invert,
    "round_": np.round,
}

_UNARY_DOMAIN: dict[str, str] = {
    "acos": "unit",
    "asin": "unit",
    "atanh": "unit",
    "acosh": "ge1",
    "log": "positive",
    "log1p": "positive",
    "log2": "positive",
    "log10": "positive",
    "sqrt": "positive",
    "reciprocal": "positive",
    "tan": "small",
    "invert": "integer",
    "bitwise_invert": "integer",
    "logical_not": "bool",
    "isfinite": "special",
    "isinf": "special",
    "isnan": "special",
    "conj": "complex",
    "imag": "complex",
    "real": "complex",
}


def _unary_cases() -> list[Case]:
    cases = []
    for name in unary_module.__all__:
        public_name = name.removesuffix("_")
        reference = _UNARY_REFERENCE.get(name) or getattr(np, public_name)
        cases.append(
            Case(
                name=public_name,
                function=getattr(pld, public_name),
                reference=reference,
                domain=_UNARY_DOMAIN.get(name, "any"),
                # Lazy arrays have no complex values.
                lazy=_UNARY_DOMAIN.get(name) != "complex",
            )
        )
    return cases


_BINARY_OPERATORS: dict[str, tuple[Callable[..., Any], str, bool]] = {
    "add": (operator.add, "positive", True),
    "sub": (operator.sub, "positive", True),
    "mul": (operator.mul, "positive", True),
    "truediv": (operator.truediv, "positive", True),
    "floordiv": (operator.floordiv, "positive", True),
    "mod": (operator.mod, "positive", True),
    "pow": (operator.pow, "positive", True),
    "and": (operator.and_, "integer", False),
    "or": (operator.or_, "integer", False),
    "xor": (operator.xor, "integer", False),
    "lshift": (operator.lshift, "shift", False),
    "rshift": (operator.rshift, "shift", False),
    "lt": (operator.lt, "positive", True),
    "le": (operator.le, "positive", True),
    "gt": (operator.gt, "positive", True),
    "ge": (operator.ge, "positive", True),
    "eq": (operator.eq, "positive", True),
    "ne": (operator.ne, "positive", True),
}


def _binary_cases() -> list[Case]:
    cases = [
        Case(
            name=f"operator_{name}",
            function=function,
            reference=function,
            arity=2,
            domain=domain,
            shapes=((4, 3), (4, 3)),
            lazy=lazy,
        )
        for name, (function, domain, lazy) in _BINARY_OPERATORS.items()
    ]
    matmul_shapes = {
        "matmul": (((4, 3), (3, 5)), (("r", "k"), ("k", "c")), ("r", "c")),
        "matmul_vector_matrix": (((3,), (3, 5)), (("k",), ("k", "c")), ("c",)),
        "matmul_matrix_vector": (((4, 3), (3,)), (("r", "k"), ("k",)), ("r",)),
        "matmul_vectors": (((3,), (3,)), (("k",), ("k",)), ()),
        "matmul_stacked": (
            ((2, 4, 3), (2, 3, 5)),
            (("s", "r", "k"), ("s", "k", "c")),
            ("s", "r", "c"),
        ),
        "matmul_broadcast_stack": (
            ((2, 4, 3), (3, 5)),
            (("s", "r", "k"), ("k", "c")),
            ("s", "r", "c"),
        ),
    }
    # Each product has its operator and its function form.
    cases += [
        Case(
            name=f"{prefix}{name}",
            covers="matmul",
            function=function,
            reference=np.matmul,
            arity=2,
            domain="positive",
            shapes=shapes,
            axes=axes,
            result_axes=result_axes,
            lazy=True,
        )
        for prefix, function in (
            ("operator_", operator.matmul),
            ("function_", pld.matmul),
        )
        for name, (shapes, axes, result_axes) in matmul_shapes.items()
    ]
    return cases


# The binary functions by their names in the array API, with the domain of their inputs and
# whether the lazy implementation has them.
_BINARY_FUNCTIONS: dict[str, tuple[str, bool]] = {
    "add": ("positive", True),
    "subtract": ("positive", True),
    "multiply": ("positive", True),
    "divide": ("positive", True),
    "floor_divide": ("positive", True),
    "remainder": ("positive", True),
    "pow": ("positive", True),
    "bitwise_and": ("integer", True),
    "bitwise_or": ("integer", True),
    "bitwise_xor": ("integer", True),
    "bitwise_left_shift": ("shift", True),
    "bitwise_right_shift": ("shift", True),
    "less": ("positive", True),
    "less_equal": ("positive", True),
    "greater": ("positive", True),
    "greater_equal": ("positive", True),
    "equal": ("positive", True),
    "not_equal": ("positive", True),
    "atan2": ("any", True),
    "hypot": ("any", True),
    "copysign": ("any", True),
    "logaddexp": ("small", True),
    "maximum": ("any", True),
    "minimum": ("any", True),
    "nextafter": ("any", False),
    "logical_and": ("bool", True),
    "logical_or": ("bool", True),
    "logical_xor": ("bool", True),
}


def _function_cases() -> list[Case]:
    """The binary functions, and the functions with more than two operands."""
    cases = [
        Case(
            name=name,
            function=getattr(pld, name),
            reference=getattr(np, name),
            arity=2,
            domain=domain,
            shapes=((4, 3), (4, 3)),
            lazy=lazy,
        )
        for name, (domain, lazy) in _BINARY_FUNCTIONS.items()
    ]
    cases += [
        Case(
            name="where",
            function=pld.where,
            reference=np.where,
            arity=3,
            domains=("bool", "positive", "positive"),
            shapes=((4, 3), (4, 3), (4, 3)),
            lazy=True,
        ),
        Case(
            name="clip",
            function=lambda x, low, high: pld.clip(x, low, high),
            reference=np.clip,
            arity=3,
            domains=("any", "low", "high"),
            shapes=((4, 3), (4, 3), (4, 3)),
            lazy=True,
        ),
        Case(
            name="map_elementwise",
            function=lambda a: pld.map_elementwise(a.array_namespace.sin, a),
            reference=np.sin,
        ),
    ]
    return cases


_REDUCTIONS: dict[str, tuple[str, Callable[..., Any]]] = {
    "sum": ("any", np.sum),
    "prod": ("small", np.prod),
    "mean": ("any", np.mean),
    "min": ("any", np.min),
    "max": ("any", np.max),
    "std": ("any", np.std),
    "var": ("any", np.var),
    "all": ("bool", np.all),
    "any": ("bool", np.any),
    "count_nonzero": ("integer", np.count_nonzero),
}


def _reduction_cases() -> list[Case]:
    """Each reduction with an integer axis, a negative axis, a tuple of axes, all axes and
    `keepdims`."""
    cases: list[Case] = []
    variants: dict[str, dict[str, Any]] = {
        "axis0": {"axis": 0},
        "axis_last": {"axis": -1},
        "axes": {"axis": (0, 2)},
        "all_axes": {"axis": None},
        "keepdims": {"axis": 1, "keepdims": True},
    }
    # The inputs have the axes a, b and c, so that a tuple of axes can be tested.
    for name, (domain, reference) in _REDUCTIONS.items():
        for variant, arguments in variants.items():
            axis = arguments["axis"]
            keepdims = arguments.get("keepdims", False)
            axes = (
                (0, 1, 2)
                if axis is None
                else ((axis,) if isinstance(axis, int) else axis)
            )
            kept = tuple(
                None if keepdims and i in {a % 3 for a in axes} else n
                for i, n in enumerate("abc")
                if keepdims or i not in {a % 3 for a in axes}
            )
            cases.append(
                Case(
                    name=f"{name}_{variant}",
                    covers=name,
                    function=lambda x, name=name, arguments=arguments: getattr(
                        pld, name
                    )(x, **arguments),
                    reference=lambda x, reference=reference, arguments=arguments: (
                        reference(x, **arguments)
                    ),
                    domain=domain,
                    shapes=((2, 3, 4),),
                    axes=(("a", "b", "c"),),
                    result_axes=kept,
                    lazy=True,
                )
            )
    return cases


def _position_and_cumulative_cases() -> list[Case]:
    cases: list[Case] = []
    for name, reference in (("argmin", np.argmin), ("argmax", np.argmax)):
        for variant, arguments in {
            "axis0": {"axis": 0},
            "axis_last": {"axis": -1},
            "keepdims": {"axis": 1, "keepdims": True},
        }.items():
            axis = arguments["axis"] % 3
            keepdims = arguments.get("keepdims", False)
            kept = tuple(
                None if keepdims and i == axis else n
                for i, n in enumerate("abc")
                if keepdims or i != axis
            )
            cases.append(
                Case(
                    name=f"{name}_{variant}",
                    covers=name,
                    function=lambda x, name=name, arguments=arguments: getattr(
                        pld, name
                    )(x, **arguments),
                    reference=lambda x, reference=reference, arguments=arguments: (
                        reference(x, **arguments)
                    ),
                    shapes=((2, 3, 4),),
                    axes=(("a", "b", "c"),),
                    result_axes=kept,
                    lazy=True,
                )
            )
    for name, reference, domain in (
        ("cumulative_sum", np.cumsum, "any"),
        ("cumulative_prod", np.cumprod, "small"),
    ):
        for axis in (0, -1):
            cases.append(
                Case(
                    name=f"{name}_axis{axis}",
                    covers=name,
                    function=lambda x, name=name, axis=axis: getattr(pld, name)(
                        x, axis=axis
                    ),
                    reference=lambda x, reference=reference, axis=axis: reference(
                        x, axis=axis
                    ),
                    domain=domain,
                    shapes=((2, 3, 4),),
                    axes=(("a", "b", "c"),),
                    result_axes=("a", "b", "c"),
                    lazy=True,
                )
            )
    return cases


def _axis_cases() -> list[Case]:
    """The functions that change the order, the number or the selection of the axes."""

    def rows(frame: pl.DataFrame | None, positions) -> pl.DataFrame:
        assert frame is not None
        return frame[np.asarray(positions)]

    return [
        Case(
            name="permute_dims",
            lazy=True,
            function=lambda x: pld.permute_dims(x, (2, 0, 1)),
            reference=lambda v: np.transpose(v, (2, 0, 1)),
            shapes=((2, 3, 4),),
            axes=(("a", "b", "c"),),
            result_axes=("c", "a", "b"),
        ),
        Case(
            name="moveaxis",
            lazy=True,
            function=lambda x: pld.moveaxis(x, 0, -1),
            reference=lambda v: np.moveaxis(v, 0, -1),
            shapes=((2, 3, 4),),
            axes=(("a", "b", "c"),),
            result_axes=("b", "c", "a"),
        ),
        Case(
            name="matrix_transpose",
            lazy=True,
            function=pld.matrix_transpose,
            reference=lambda v: np.swapaxes(v, -1, -2),
            shapes=((2, 3, 4),),
            axes=(("a", "b", "c"),),
            result_axes=("a", "c", "b"),
        ),
        Case(
            name="expand_dims",
            lazy=True,
            function=lambda x: pld.expand_dims(x, axis=1),
            reference=lambda v: np.expand_dims(v, 1),
            axes=(("a", "b"),),
            result_axes=("a", None, "b"),
        ),
        Case(
            name="squeeze",
            lazy=True,
            function=lambda x: pld.squeeze(x, axis=1),
            reference=lambda v: np.squeeze(v, axis=1),
            shapes=((2, 1, 3),),
            axes=(("a", None, "b"),),
            result_axes=("a", "b"),
        ),
        Case(
            name="flip",
            lazy=True,
            function=lambda x: pld.flip(x, axis=1),
            reference=lambda v: np.flip(v, axis=1),
            shapes=((2, 3, 4),),
            axes=(("a", "b", "c"),),
            expected_labels=lambda inputs: [
                inputs[0][0],
                rows(inputs[0][1], [2, 1, 0]),
                inputs[0][2],
            ],
        ),
        Case(
            name="roll",
            lazy=True,
            function=lambda x: pld.roll(x, (1, -1), axis=(0, 2)),
            reference=lambda v: np.roll(v, (1, -1), axis=(0, 2)),
            shapes=((2, 3, 4),),
            axes=(("a", "b", "c"),),
            expected_labels=lambda inputs: [
                rows(inputs[0][0], [1, 0]),
                inputs[0][1],
                rows(inputs[0][2], [1, 2, 3, 0]),
            ],
        ),
        Case(
            name="take",
            lazy=True,
            function=lambda x: pld.take(x, np.array([2, 0]), axis=1),
            reference=lambda v: np.take(v, [2, 0], axis=1),
            shapes=((2, 3, 4),),
            axes=(("a", "b", "c"),),
            expected_labels=lambda inputs: [
                inputs[0][0],
                rows(inputs[0][1], [2, 0]),
                inputs[0][2],
            ],
        ),
        Case(
            name="sort_by_labels",
            lazy=True,
            function=lambda x: pld.sort_by_labels(x, 1, "b_id", descending=True),
            reference=lambda v: np.flip(v, axis=1),
            shapes=((2, 3, 4),),
            axes=(("a", "b", "c"),),
            expected_labels=lambda inputs: [
                inputs[0][0],
                rows(inputs[0][1], [2, 1, 0]),
                inputs[0][2],
            ],
        ),
        Case(
            name="concat",
            lazy=True,
            function=lambda x, y: pld.concat([x, y], axis=0),
            reference=lambda x, y: np.concatenate([x, y], axis=0),
            arity=2,
            shapes=((2, 3), (4, 3)),
            build_labels=lambda i: [
                pl.DataFrame({
                    "a_id": np.arange(2) if i == 0 else np.arange(4) + 2,
                    "a_label": [f"a{j}" for j in (range(2) if i == 0 else range(2, 6))],
                }),
                make_axis_labels("b", 3),
            ],
            expected_labels=lambda inputs: [
                pl.concat([
                    rows(inputs[0][0], [0, 1]),
                    rows(inputs[1][0], [0, 1, 2, 3]),
                ]),
                inputs[0][1],
            ],
        ),
        Case(
            name="stack",
            lazy=True,
            function=lambda x, y: pld.stack(
                [x, y], labels=make_axis_labels("k", 2), axis=1
            ),
            reference=lambda x, y: np.stack([x, y], axis=1),
            arity=2,
            shapes=((2, 3), (2, 3)),
            axes=(("a", "b"), ("a", "b")),
            expected_labels=lambda inputs: [
                inputs[0][0],
                make_axis_labels("k", 2),
                inputs[0][1],
            ],
        ),
    ]


def _product_cases() -> list[Case]:
    """`tensordot` and `vecdot`."""
    return [
        Case(
            name="tensordot_last_axes",
            lazy=True,
            covers="tensordot",
            function=lambda x, y: pld.tensordot(x, y, axes=2),
            reference=lambda x, y: np.tensordot(x, y, axes=2),
            arity=2,
            domain="positive",
            shapes=((2, 3, 4), (3, 4, 5)),
            axes=(("a", "b", "c"), ("b", "c", "d")),
            result_axes=("a", "d"),
        ),
        Case(
            name="tensordot_pairs",
            lazy=True,
            covers="tensordot",
            function=lambda x, y: pld.tensordot(x, y, axes=((0,), (1,))),
            reference=lambda x, y: np.tensordot(x, y, axes=((0,), (1,))),
            arity=2,
            domain="positive",
            shapes=((2, 3), (4, 2)),
            axes=(("a", "b"), ("c", "a")),
            result_axes=("b", "c"),
        ),
        Case(
            name="tensordot_outer_product",
            lazy=True,
            covers="tensordot",
            function=lambda x, y: pld.tensordot(x, y, axes=0),
            reference=lambda x, y: np.tensordot(x, y, axes=0),
            arity=2,
            domain="positive",
            shapes=((2, 3), (4,)),
            axes=(("a", "b"), ("c",)),
            result_axes=("a", "b", "c"),
        ),
        Case(
            name="vecdot_last_axis",
            lazy=True,
            covers="vecdot",
            function=pld.vecdot,
            reference=np.vecdot,
            arity=2,
            domain="positive",
            shapes=((2, 3, 4), (2, 3, 4)),
            axes=(("a", "b", "c"), ("a", "b", "c")),
            result_axes=("a", "b"),
        ),
        Case(
            name="vecdot_first_axis",
            lazy=True,
            covers="vecdot",
            function=lambda x, y: pld.vecdot(x, y, axis=0),
            reference=lambda x, y: np.vecdot(x, y, axis=0),  # ty: ignore[no-matching-overload]
            arity=2,
            domain="positive",
            shapes=((2, 3, 4), (2, 3, 4)),
            axes=(("a", "b", "c"), ("a", "b", "c")),
            result_axes=("b", "c"),
        ),
    ]


def _diff_cases() -> list[Case]:
    """`diff` needs label columns that have a difference, so the axis that is differenced
    has integer columns only."""
    ids = np.array([0, 1, 3, 7])

    def labels_with(frame: pl.DataFrame):
        return lambda i: [frame, make_axis_labels("b", 3)]

    two_columns = pl.DataFrame({"x": [0, 0, 1, 1], "y": [0, 1, 0, 1]})
    return [
        Case(
            name="diff_one_column",
            lazy=True,
            covers="diff",
            function=lambda x: pld.diff(x, axis=0),
            reference=lambda v: np.diff(v, axis=0),
            shapes=((4, 3),),
            build_labels=labels_with(pl.DataFrame({"a_id": ids})),
            expected_labels=lambda inputs: [
                pl.DataFrame({"a_id": np.diff(ids)}),
                inputs[0][1],
            ],
        ),
        Case(
            name="diff_second_order",
            lazy=True,
            covers="diff",
            function=lambda x: pld.diff(x, axis=0, n=2),
            reference=lambda v: np.diff(v, axis=0, n=2),
            shapes=((4, 3),),
            build_labels=labels_with(pl.DataFrame({"a_id": ids})),
            expected_labels=lambda inputs: [
                pl.DataFrame({"a_id": np.diff(ids, n=2)}),
                inputs[0][1],
            ],
        ),
        Case(
            name="diff_two_columns",
            lazy=True,
            covers="diff",
            function=lambda x: pld.diff(x, axis=0),
            reference=lambda v: np.diff(v, axis=0),
            shapes=((4, 3),),
            build_labels=labels_with(two_columns),
            expected_labels=lambda inputs: [
                pl.DataFrame({
                    "x": np.diff(two_columns["x"].to_numpy()),
                    "y": np.diff(two_columns["y"].to_numpy()),
                }),
                inputs[0][1],
            ],
        ),
    ]


def _accessor_cases() -> list[Case]:
    """The functions of stage 2, which create an array from one array."""
    return [
        Case(
            name="astype",
            function=lambda a: pld.astype(a, a.array_namespace.float32),
            lazy_function=lambda a: pld.astype(a, np.float32),
            reference=lambda x: x.astype(np.float32),
            lazy=True,
        ),
        Case(
            name="zeros_like",
            function=pld.zeros_like,
            reference=np.zeros_like,
            lazy=True,
        ),
        Case(
            name="ones_like",
            function=pld.ones_like,
            reference=np.ones_like,
            lazy=True,
        ),
        Case(
            name="full_like",
            function=lambda a: pld.full_like(a, 2.5),
            reference=lambda x: np.full_like(x, 2.5),
            lazy=True,
        ),
        Case(
            name="empty_like",
            function=pld.empty_like,
            reference=np.empty_like,
            check_values=False,
            lazy=True,
        ),
        Case(
            name="to_device",
            function=lambda a: pld.to_device(a, a.device),
            reference=lambda x: x,
            lazy=True,
        ),
        Case(
            name="T",
            function=lambda a: a.T,
            reference=lambda x: x.T,
            axes=(("a", "b"),),
            result_axes=("b", "a"),
        ),
        Case(
            name="mT",
            function=lambda a: a.mT,
            reference=lambda x: np.swapaxes(x, -1, -2),
            shapes=((2, 4, 3),),
            axes=(("a", "b", "c"),),
            result_axes=("a", "c", "b"),
        ),
    ]


CASES: list[Case] = (
    _unary_cases()
    + _binary_cases()
    + _function_cases()
    + _accessor_cases()
    + _axis_cases()
    + _diff_cases()
    + _product_cases()
    + _reduction_cases()
    + _position_and_cumulative_cases()
)

# Public names that have no entry in the table, each with the reason.
LAZY_BACKEND_LIMITS: dict[str, tuple[str, ...]] = {
    "pyarrow": ("cumulative_sum", "cumulative_prod", "diff"),
}
"""The lazy functions that raise `NotImplementedError` for a type of label frames, by the
prefixes of the case names. Narwhals does not support a window function with partitions
on PyArrow tables. A window function on one axis only (a one-dimensional array) works."""

EXCLUDED: dict[str, str] = {
    "config": "A module with settings.",
    "exceptions": "A module with the error types.",
    "EagerFrameLabeledArray": "A class.",
    "LazyFrameLabeledArray": "A class.",
    "DeferredFrameLabeledArray": "A class.",
    "FrameLabeledArray": "A protocol.",
    "FrameLabeledArrayImplementation": "An enum.",
    "EAGER": "A constant.",
    "LAZY": "A constant.",
    "DEFERRED": "A constant.",
    "from_frame": "Tested in `test_creation.py`.",
    "from_values_and_labels": "Tested in `test_creation.py`.",
    "convert": "Tested in `test_conversion.py`.",
    "align": "Tested in `test_align.py`.",
    "unstack": "Returns a tuple of arrays. Tested in `test_axes.py`.",
    "broadcast_arrays": "Returns a tuple of arrays. Tested in `test_axes.py`.",
}


def make_values(
    domain: str, shape: tuple[int, ...], seed: int = 0, *, binary_index: int = 0
) -> np.ndarray:
    """Make the NumPy values of one input from the name of a domain."""
    rng = np.random.default_rng(seed + 1000 * binary_index)
    size = int(np.prod(shape, dtype=int))
    match domain:
        case "any":
            values = rng.uniform(-3.0, 3.0, size)
        case "small":
            values = rng.uniform(-1.2, 1.2, size)
        case "unit":
            values = rng.uniform(-0.9, 0.9, size)
        case "ge1":
            values = rng.uniform(1.1, 4.0, size)
        case "positive":
            values = rng.uniform(0.5, 4.0, size)
        case "low":
            values = rng.uniform(-3.0, -1.0, size)
        case "high":
            values = rng.uniform(1.0, 3.0, size)
        case "integer":
            values = rng.integers(0, 8, size).astype(np.int32)
        case "shift":
            values = rng.integers(0, 3, size).astype(np.int32)
        case "bool":
            values = rng.integers(0, 2, size).astype(bool)
        case "special":
            values = rng.uniform(-3.0, 3.0, size)
            values[0], values[-1] = np.nan, np.inf
        case "complex":
            values = rng.uniform(-3.0, 3.0, size) + 1j * rng.uniform(-3.0, 3.0, size)
        case _:
            raise ValueError(f"Unknown domain {domain}.")
    return values.reshape(shape)


AXIS_NAMES = ("a", "b", "c", "d")


def input_axes(case: Case) -> tuple[tuple[str | None, ...], ...]:
    """The names of the axes of each input of a case."""
    if case.axes is not None:
        return case.axes
    return tuple(AXIS_NAMES[: len(shape)] for shape in case.shapes)


def result_axis_names(case: Case) -> tuple[str | None, ...]:
    """The names of the axes of the result of a case."""
    return case.result_axes if case.result_axes is not None else input_axes(case)[0]


def axis_sizes(case: Case) -> dict[str, int]:
    """The size of each named axis of the inputs of a case."""
    sizes: dict[str, int] = {}
    for names, shape in zip(input_axes(case), case.shapes, strict=True):
        for name, size in zip(names, shape, strict=True):
            if name is not None:
                sizes[name] = size
    return sizes


def make_axis_labels(name: str, size: int) -> pl.DataFrame:
    """Make the label frame of an axis, with an integer column and a string column. The
    rows are unique."""
    return pl.DataFrame({
        f"{name}_id": np.arange(size),
        f"{name}_label": [f"{name}{j}" for j in range(size)],
    })


def make_labels(case: Case, input_index: int) -> list[pl.DataFrame | None]:
    """Make one label frame per axis of an input of a case."""
    if case.build_labels is not None:
        return case.build_labels(input_index)
    sizes = axis_sizes(case)
    return [
        make_axis_labels(name, sizes[name]) if name is not None else None
        for name in input_axes(case)[input_index]
    ]


def make_result_labels(case: Case) -> list[pl.DataFrame | None]:
    """Make the label frames that the result of a case has."""
    if case.expected_labels is not None:
        return case.expected_labels([
            make_labels(case, i) for i in range(len(case.shapes))
        ])
    sizes = axis_sizes(case)
    return [
        make_axis_labels(name, sizes[name]) if name is not None else None
        for name in result_axis_names(case)
    ]
