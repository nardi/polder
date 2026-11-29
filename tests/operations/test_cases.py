"""Shared tests for the functions in the case table."""

from __future__ import annotations

import jax
import numpy as np
import pytest

import polder as pld
from polder.eager.labels import Labels
from polder.protocols.implementations import DEFERRED, EAGER, LAZY

from ..utils import ValueArrayType, cast_value_array
from .cases import (
    CASES,
    EXCLUDED,
    LAZY_BACKEND_LIMITS,
    Case,
    make_labels,
    make_result_labels,
    make_values,
)


def _domain(case: Case, input_index: int) -> str:
    """The domain of the values of one input of a case."""
    return case.domains[input_index] if case.domains else case.domain


def _build_inputs(
    case: Case, value_array_type: ValueArrayType = ValueArrayType.NUMPY, seed: int = 0
):
    """Make the NumPy values and the frame-labeled arrays that a case calls its
    function with."""
    numpy_values = [
        make_values(_domain(case, i), shape, seed, binary_index=i)
        for i, shape in enumerate(case.shapes)
    ]
    arrays = [
        pld.from_values_and_labels(
            cast_value_array(values, value_array_type), make_labels(case, i)
        )
        for i, values in enumerate(numpy_values)
    ]
    return numpy_values, arrays


def _assert_values_close(actual, expected):
    np.testing.assert_allclose(np.asarray(actual), expected, rtol=1e-4, atol=1e-5)


def _assert_labels_equal(result, expected_frames):
    shape = [len(frame) if frame is not None else 1 for frame in expected_frames]
    assert Labels(result.labels()) == Labels(
        pld.from_values_and_labels(np.zeros(shape), expected_frames).labels()
    )


def _label_contents(array) -> list[dict[str, list] | None]:
    """The label columns of each axis as lists, or `None` for an unlabeled axis."""
    return [
        None if frame is None else frame.to_dict(as_series=False)
        for frame in array.labels()
    ]


def _case_id(case: Case) -> str:
    return case.name


@pytest.mark.parametrize("case", CASES, ids=_case_id)
def test_reference(case: Case, value_array_type):
    """The values of the result are equal to the NumPy function on the bare values, and
    the labels follow the rule of the function."""
    numpy_values, arrays = _build_inputs(case, value_array_type)
    result = case.function(*arrays)
    if case.check_values:
        _assert_values_close(result.values(), case.reference(*numpy_values))
    else:
        assert result.shape() == case.reference(*numpy_values).shape
    assert isinstance(result.values(), value_array_type.value)
    _assert_labels_equal(result, make_result_labels(case))


@pytest.mark.parametrize("case", CASES, ids=_case_id)
def test_reference_label_frames(case: Case, frame_backend):
    """The eager implementation gives the same values and labels for each type of label
    frame."""
    if frame_backend.lazy_backend is not None:
        pytest.skip("The lazy engine does not apply to eager arrays.")
    numpy_values = [
        make_values(_domain(case, i), shape, 0, binary_index=i)
        for i, shape in enumerate(case.shapes)
    ]
    arrays = [
        pld.from_values_and_labels(values, frame_backend.labels(make_labels(case, i)))
        for i, values in enumerate(numpy_values)
    ]
    result = case.function(*arrays)
    if case.check_values:
        _assert_values_close(result.values(), case.reference(*numpy_values))
    else:
        assert result.shape() == case.reference(*numpy_values).shape
    expected = make_result_labels(case)
    assert _label_contents(result) == [
        None if frame is None else frame.to_dict(as_series=False) for frame in expected
    ]


@pytest.mark.parametrize("case", [c for c in CASES if c.lazy], ids=_case_id)
@pytest.mark.parametrize(
    "eager_frames", [False, True], ids=["lazy-frames", "eager-frames"]
)
def test_reference_lazy(case: Case, frame_backend, eager_frames):
    """The lazy implementation gives the same values and labels, for each type of label
    frame, each lazy engine, and with the plans evaluated at each step or at the end."""
    with pld.config.use_eager_evaluation_for_lazy_arrays(eager_frames):
        _check_lazy_reference(case, frame_backend)


def _check_lazy_reference(case: Case, frame_backend):
    numpy_values = [
        make_values(_domain(case, i), shape, 0, binary_index=i)
        for i, shape in enumerate(case.shapes)
    ]
    arrays = [
        pld.from_values_and_labels(
            values,
            frame_backend.labels(make_labels(case, i)),
            implementation=LAZY,
            **frame_backend.lazy_arguments(),
        )
        for i, values in enumerate(numpy_values)
    ]
    limits = LAZY_BACKEND_LIMITS.get(frame_backend.label_type, ())
    if case.name.startswith(limits):
        with pytest.raises(NotImplementedError, match="PyArrow"):
            (case.lazy_function or case.function)(*arrays).values()
        return
    result = (case.lazy_function or case.function)(*arrays)
    if case.check_values:
        _assert_values_close(result.values(), case.reference(*numpy_values))
    else:
        assert result.shape() == case.reference(*numpy_values).shape
    eager_arrays = [pld.convert(array, implementation=EAGER) for array in arrays]
    expected = case.function(*eager_arrays)
    # The label frames can have another type than the frames of the eager result, so the
    # comparison uses their contents.
    assert _label_contents(result) == _label_contents(expected)
    # The data type is the data type of the eager implementation.
    assert result.values().dtype == expected.values().dtype


def _check_deferred_reference(case: Case, frame_backend, value_array_type):
    numpy_values = [
        make_values(_domain(case, i), shape, 0, binary_index=i)
        for i, shape in enumerate(case.shapes)
    ]
    arrays = [
        pld.from_values_and_labels(
            cast_value_array(values, value_array_type),
            frame_backend.labels(make_labels(case, i)),
            implementation=DEFERRED,
            **frame_backend.lazy_arguments(),
        )
        for i, values in enumerate(numpy_values)
    ]
    result = case.function(*arrays)
    if case.check_values:
        _assert_values_close(result.values(), case.reference(*numpy_values))
    else:
        assert result.shape() == case.reference(*numpy_values).shape
    eager_arrays = [pld.convert(array, implementation=EAGER) for array in arrays]
    expected = case.function(*eager_arrays)
    assert _label_contents(result) == _label_contents(expected)
    assert result.values().dtype == expected.values().dtype


@pytest.mark.parametrize("case", CASES, ids=_case_id)
def test_reference_deferred(case: Case, frame_backend):
    """The deferred implementation gives the same values and labels as the eager
    implementation, for each type of label frame and each lazy engine."""
    _check_deferred_reference(case, frame_backend, ValueArrayType.NUMPY)


@pytest.mark.parametrize("case", CASES, ids=_case_id)
def test_reference_deferred_values(case: Case, value_array_type):
    """The deferred implementation keeps the type of the value array."""
    numpy_values, arrays = _build_inputs(case, value_array_type)
    deferred = [pld.convert(array, implementation=DEFERRED) for array in arrays]
    result = case.function(*deferred)
    if case.check_values:
        _assert_values_close(result.values(), case.reference(*numpy_values))
    assert isinstance(result.values(), value_array_type.value)
    _assert_labels_equal(result, make_result_labels(case))


@pytest.mark.parametrize("case", [c for c in CASES if c.arity >= 2], ids=_case_id)
def test_shuffled_labels(case: Case, value_array_type):
    """The result does not change when the labels of an operand are in another order,
    because the operands are aligned."""
    _, arrays = _build_inputs(case, value_array_type)
    expected = case.function(*arrays)

    # Change the order of the entries along the axes of each operand after the first, in
    # another way for each operand. The labels move with the entries.
    shuffled = [arrays[0]]
    for position, other in enumerate(arrays[1:], start=1):
        order = tuple(
            np.roll(np.arange(size)[::-1], position) for size in other.shape()
        )
        shuffled.append(other[order] if order else other)
    result = case.function(*shuffled)

    # The order of the entries of the result can differ, so compare after alignment.
    aligned_result, aligned_expected = pld.align(result, expected)
    _assert_values_close(aligned_result.values(), np.asarray(aligned_expected.values()))
    assert Labels(aligned_result.labels()) == Labels(aligned_expected.labels())


@pytest.mark.parametrize("case", CASES, ids=_case_id)
def test_label_independence(case: Case):
    """The labels of the result do not depend on the values of the inputs."""
    _, first = _build_inputs(case, seed=1)
    _, second = _build_inputs(case, seed=2)
    result_first = case.function(*first)
    result_second = case.function(*second)
    assert Labels(result_first.labels()) == Labels(result_second.labels())


@pytest.mark.parametrize(
    "case",
    [c for c in CASES if c.domain != "complex" and c.jit],
    ids=_case_id,
)
def test_jit(case: Case):
    """The function works under `jax.jit`, and a call with new arrays that have equal
    labels does not trace the function again."""
    _, arrays = _build_inputs(case, ValueArrayType.JAX)
    expected = case.function(*arrays)
    trace_count = 0

    def traced(*args):
        nonlocal trace_count
        trace_count += 1
        return case.function(*args)

    jitted = jax.jit(traced)
    result = jitted(*arrays)
    if case.check_values:
        _assert_values_close(result.values(), np.asarray(expected.values()))
    assert Labels(result.labels()) == Labels(expected.labels())
    assert trace_count == 1

    # New arrays, with new label frames that have the same rows.
    _, new_arrays = _build_inputs(case, ValueArrayType.JAX, seed=3)
    jitted(*new_arrays)
    assert trace_count == 1


def test_all_public_functions_have_a_case():
    """Each public name has an entry in the table or a reason to be excluded."""
    tested = {case.covers or case.name for case in CASES} | set(EXCLUDED)
    missing = [name for name in pld.__all__ if name not in tested]
    assert not missing, f"Public names without a case or a reason: {missing}"
