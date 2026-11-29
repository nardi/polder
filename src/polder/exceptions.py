"""The errors that polder raises, so that user code can catch them separately."""


class LabelAlignmentError(ValueError):
    """Label frames have different columns or rows, or they are not aligned while
    `auto_align` is off."""


class DuplicateLabelError(ValueError):
    """A label frame has a repeated row where the rows must be unique."""


class UnlabeledAxisError(ValueError):
    """An operation needs labels on an axis that has none."""
