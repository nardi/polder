from typing import TypeGuard

import numpy as np

from polder.protocols.value_array import Scalar


def is_scalar(operand: object) -> TypeGuard[Scalar]:
    """Whether an operand is a Python scalar or a NumPy scalar of any type.

    The guard states that the operand has the type `Scalar`. A NumPy scalar of a type such
    as `np.int8` is not a subclass of a Python scalar type, but the array libraries accept
    it in the same way."""
    return isinstance(operand, (*Scalar.__args__, np.number, np.bool_))
