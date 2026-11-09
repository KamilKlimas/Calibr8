class WinprobError(Exception):
    pass


class InputRejected(WinprobError):
    pass


class EngineError(WinprobError):
    pass


class ArtifactError(WinprobError):
    pass


class UpstreamUnavailable(WinprobError):
    pass
