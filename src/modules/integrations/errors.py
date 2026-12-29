"""Errors raised by integration tool execution."""


class RetryableToolError(RuntimeError):
    """A tool failure safe for bounded retries on READ-only tools."""

    def __init__(
        self,
        message: str,
        *,
        category: str = "transient",
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.retry_after_seconds = retry_after_seconds
