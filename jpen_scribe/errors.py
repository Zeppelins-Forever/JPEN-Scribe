"""Error types. Anything the user can act on is a ScribeError with a plain-English hint."""


class ScribeError(Exception):
    def __init__(self, message: str, hint: str = ""):
        super().__init__(message)
        self.message = message
        self.hint = hint

    def __str__(self) -> str:
        return f"{self.message}\n{self.hint}" if self.hint else self.message


class Cancelled(Exception):
    """Raised when the user cancels a running job."""
