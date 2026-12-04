"""Structural contracts for the web application and its inference adapters."""
from typing import Any, Callable, Iterator, Protocol, TypeVar

T = TypeVar("T")


class RuntimeService(Protocol):
    device: Any
    dtype: Any
    attn_implementation: str | None
    checkpoint_path: Any
    audio_tokenizer_path: Any

    def get_model(self) -> Any: ...
    def warmup(self) -> dict[str, Any]: ...
    def split_voice_clone_text(self, **kwargs: Any) -> list[str]: ...
    def synthesize(self, **kwargs: Any) -> dict[str, Any]: ...
    def synthesize_stream(self, **kwargs: Any) -> Iterator[dict[str, Any]]: ...


class RuntimeManager(Protocol):
    default_cpu_threads: int

    def is_cpu_runtime_loaded(self) -> bool: ...
    def call_with_runtime(self, *, requested_execution_device: str | None,
                          cpu_threads: int | None, callback: Callable[[RuntimeService], T]) -> tuple[T, str, int | None]: ...
    def iter_with_runtime(self, *, requested_execution_device: str | None,
                          cpu_threads: int | None, factory: Callable[[RuntimeService], Iterator[T]]) -> Iterator[tuple[T, str, int | None]]: ...
