from dataclasses import dataclass

import narwhals as nw
import pytest

from polder.indexed import override_min_chunk_length

from .utils import ValueArrayType


@pytest.fixture(
    params=[
        ValueArrayType.NUMPY,
        ValueArrayType.JAX,
        ValueArrayType.STRICT,
        ValueArrayType.INDEXED,
    ],
    scope="package",
)
def value_array_type(request):
    """Fixture that is parametrized on all array types."""
    return request.param


@pytest.fixture(autouse=True)
def keep_short_chunks():
    """Keep the chunks of `IndexedArray` in small test arrays."""
    with override_min_chunk_length(0):
        yield


@dataclass(frozen=True)
class FrameBackend:
    """A way to store the label frames of an array and to evaluate its lazy plans."""

    name: str
    label_type: str
    """The type of the label frames: `polars`, `pandas` or `pyarrow`."""
    lazy_backend: str | None = None
    """The backend of the lazy frames, or `None` for the backend of the label frames."""

    def labels(self, frames):
        """Convert Polars label frames to the type of this backend. `None` stays `None`."""
        converted = []
        for frame in frames:
            if frame is None or self.label_type == "polars":
                converted.append(frame)
                continue
            wrapped = nw.from_native(frame, eager_only=True)
            converted.append(
                wrapped.to_pandas()
                if self.label_type == "pandas"
                else wrapped.to_arrow()
            )
        return converted

    def lazy_arguments(self) -> dict[str, str]:
        """The keyword arguments of `from_values_and_labels` for the lazy implementation."""
        return {"lazy_backend": self.lazy_backend} if self.lazy_backend else {}


_FRAME_BACKENDS = [
    FrameBackend("polars", "polars"),
    FrameBackend("pandas", "pandas"),
    FrameBackend("pyarrow", "pyarrow"),
    FrameBackend("duckdb", "polars", lazy_backend="duckdb"),
]


@pytest.fixture(params=_FRAME_BACKENDS, ids=lambda backend: backend.name)
def frame_backend(request) -> FrameBackend:
    """The label frame type and the lazy engine of a test."""
    backend = request.param
    if backend.label_type != "polars":
        pytest.importorskip(backend.label_type)
    if backend.lazy_backend:
        pytest.importorskip(backend.lazy_backend)
    return backend
