# Errors

The errors that `polder` raises have their own types, so that user code can catch them
separately. Each one has a standard base class. Code that catches `ValueError` therefore
catches them as well.

```python
import numpy as np
import polars as pl

import polder as pld
from polder.exceptions import LabelAlignmentError

first = pld.from_values_and_labels(np.arange(3.0), [pl.DataFrame({"id": [0, 1, 2]})])
other = pld.from_values_and_labels(np.arange(3.0), [pl.DataFrame({"id": [0, 1, 5]})])

try:
    first + other
except LabelAlignmentError as error:
    assert isinstance(error, ValueError)
```

::: polder.exceptions.LabelAlignmentError

::: polder.exceptions.DuplicateLabelError

::: polder.exceptions.UnlabeledAxisError
