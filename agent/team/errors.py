"""Exceptions shared across the team runtime (reviews v0.7 R03, v0.8 N2).

`Terminal` marks conditions that must end the attempt immediately:
    Stop             an exhausted or expired budget
    WorkerAborted    a killed or lost model worker
    ProvenanceError  model assets that are missing or changed since the job was approved (a changed model is never an
                     ordinary "the tool could not read this chart" failure)
Tool code and the executor re-raise them; they never become an ordinary failed observation with a fallback. The
worker sends the exception class name across the process boundary so the parent can re-raise the right type.
"""


class Terminal(RuntimeError):
    pass


class Stop(Terminal):
    pass


class WorkerAborted(Terminal):
    pass


class ProvenanceError(Terminal):
    pass


TERMINAL_BY_NAME = {'ProvenanceError': ProvenanceError, 'ModelAssetError': ProvenanceError}
