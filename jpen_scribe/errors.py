"""Error types. Anything the user can act on is a ScribeError with a plain-English hint."""


class ScribeError(Exception):
    def __init__(self, message: str, hint: str = "", fatal: bool = False):
        super().__init__(message)
        self.message = message
        self.hint = hint
        self.fatal = fatal  # would stop every other file too (e.g. a rejected API key), so end a batch right away

    def __str__(self) -> str:
        return f"{self.message}\n{self.hint}" if self.hint else self.message


class NoSpeech(ScribeError):
    """Nothing to subtitle, e.g. an instrumental track. Expected now and then when processing a folder."""


class Cancelled(Exception):
    """Raised when the user cancels a running job."""
