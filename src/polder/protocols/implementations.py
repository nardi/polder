from enum import StrEnum, auto


class FrameLabeledArrayImplementation(StrEnum):
    """Selects which implementation of the protocol to build or convert to."""

    EAGER = auto()
    """The array-backed implementation that resolves every operation immediately."""
    LAZY = auto()
    """The DataFrame-backed implementation that evaluates operations lazily."""
    DEFERRED = auto()
    """The implementation that has lazy label frames and array values. It records its
    operations and computes them when the values or the labels are needed."""


EAGER = FrameLabeledArrayImplementation.EAGER
"""Shorthand for `FrameLabeledArrayImplementation.EAGER`."""
LAZY = FrameLabeledArrayImplementation.LAZY
"""Shorthand for `FrameLabeledArrayImplementation.LAZY`."""
DEFERRED = FrameLabeledArrayImplementation.DEFERRED
"""Shorthand for `FrameLabeledArrayImplementation.DEFERRED`."""
