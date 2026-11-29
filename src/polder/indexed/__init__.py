"""An array of chunks with pending gathers, for the values of a `LabeledArray`."""

from polder.indexed.array import IndexedArray
from polder.indexed.config import min_chunk_length, override_min_chunk_length

__all__ = ["IndexedArray", "min_chunk_length", "override_min_chunk_length"]
