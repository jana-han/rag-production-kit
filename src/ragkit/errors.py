"""Every error the library raises on purpose derives from RagError."""


class RagError(Exception):
    pass


class ConfigError(RagError, ValueError):
    pass


class UnsupportedDocument(RagError, ValueError):
    pass


class AccessDenied(RagError, PermissionError):
    pass


class QuotaExceeded(RagError):
    """A tenant sent too many requests."""


class BudgetExceeded(RagError):
    pass


class ProviderError(RagError):
    """A model provider failed. `retryable` means another attempt or provider may work."""

    def __init__(self, message: str, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


class RateLimitError(ProviderError):
    def __init__(self, message: str):
        super().__init__(message, retryable=True)
