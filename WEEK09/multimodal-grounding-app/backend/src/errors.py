from __future__ import annotations


class ProviderError(RuntimeError):
    """Upstream model/API failure with a message that is safe to show end users."""

    def __init__(self, public_message: str, *, retryable: bool = False) -> None:
        super().__init__(public_message)
        self.public_message = public_message
        self.retryable = retryable
