"""Exception categories shared by the whole engine."""


class WinprobError(Exception):
    """Root of every error this project raises deliberately."""


class InputRejected(WinprobError):
    """The match data cannot be used, and the caller is who can fix it."""


class EngineError(WinprobError):
    """An invariant the engine guarantees was violated."""


class ArtifactError(WinprobError):
    """A stored model, scaler or its metadata cannot be used as saved."""
