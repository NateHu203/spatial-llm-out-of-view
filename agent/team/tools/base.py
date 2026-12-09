"""Common helpers for tools. Every tool module defines:

    NAME, VERSION                      e.g. 'chart_table', 'chart_table-v1'
    BACKENDS = {backend: {'production': bool, 'needs': [model roles]}}
    run(request: ToolRequest, inputs: PolicyInput, host) -> ToolObservation

`host` gives access to models (host.call(op, **kwargs)); in real runs it lives inside the killable worker process.
A tool never receives labels: it gets a PolicyInput (schema.project) and the model's own action arguments.
"""
from ..schema import ToolObservation


def fail(status, reason, backend='', version='', production=True, **evidence):
    return ToolObservation(status=status, evidence=evidence, reason=reason, backend=backend, tool_version=version,
                           production=production)


def check_backend(mod, backend):
    if backend not in mod.BACKENDS:
        raise ValueError(f'{mod.NAME}: unknown backend {backend!r}; available {sorted(mod.BACKENDS)}')
    return mod.BACKENDS[backend]
