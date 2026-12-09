"""Domain tools. A FIXED allowlist maps names to modules; only the selected module is imported (review v0.4 F4).
Adding a new tool means editing this map, which is a shared file (YiTong's review). Every module listed here is in
the execution inventory (configs/team/runtime_inventory.json lists the whole agent/team/ folder).
"""
import importlib

TOOL_MODULES = {
    'timeline': 'agent.team.tools.timeline',        # D1 (owner: nate)
    'spatial': 'agent.team.tools.spatial',          # D2 (owner: nate)
    'chart_table': 'agent.team.tools.chart_table',  # D3 (owner: elaine)
    'crop': 'agent.team.tools.crop',                # D4 (owner: yitong)
}
_LOADED = {}


def get_tool(name):
    if name not in TOOL_MODULES:
        raise KeyError(f'unknown tool {name!r}; allowed: {sorted(TOOL_MODULES)}')
    if name not in _LOADED:
        mod = importlib.import_module(TOOL_MODULES[name])
        if getattr(mod, 'NAME', None) != name:
            raise RuntimeError(f'{TOOL_MODULES[name]} declares NAME={getattr(mod, "NAME", None)!r}, expected {name!r}')
        for attr in ('VERSION', 'BACKENDS', 'NEEDS_ARGUMENTS', 'run'):
            if not hasattr(mod, attr):
                raise RuntimeError(f'tool module {name} lacks {attr}')
        _LOADED[name] = mod
    return _LOADED[name]
