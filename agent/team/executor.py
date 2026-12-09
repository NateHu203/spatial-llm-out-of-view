"""Zero-or-one tool call with at most one charged fallback (INSTRUCTIONS_v2 section 5.3; review v0.4 F5).

Plain: the helper's choice must be clean JSON naming "skip" or the domain's tool. Anything malformed or cut off means
no tool is called. The tool runs at most once; if it fails or answers "unknown", the helper falls back once to its
ordinary note, and both the failed call and the fallback are counted in the cost.
"""
import json

from .errors import Terminal
from .schema import ToolObservation, ToolRequest
from .tools import get_tool


def parse_action(text, tool_name):
    """-> (action dict or None, reason). Accepts exactly {"action": "skip"} or {"action": tool, "arguments": {...}}."""
    if not isinstance(text, str):
        return None, 'no text'
    start = text.find('{')
    if start < 0:
        return None, 'no JSON object'
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError as e:
        return None, f'malformed or truncated JSON ({e.msg})'
    if not isinstance(obj, dict):
        return None, 'JSON is not an object'
    a = obj.get('action')
    if a == 'skip':
        return dict(action='skip', arguments={}), ''
    if a != tool_name:
        return None, f'action {a!r} is not allowed (allowed: skip, {tool_name})'
    args = obj.get('arguments', {})
    if not isinstance(args, dict):
        return None, 'arguments must be an object'
    return dict(action=a, arguments=args), ''


def call_tool_once(tool_name, backend, arguments, inputs, host, budget, item_id):
    """Exactly one tool call. Exceptions become a 'failed' observation (never retried)."""
    mod = get_tool(tool_name)
    req = ToolRequest(item_id=item_id, tool=tool_name, tool_version=mod.VERSION, arguments=arguments,
                      budget=dict(budget, backend=backend))
    try:
        obs = mod.run(req, inputs, host)
    except Terminal:
        raise                # budget exhausted / worker killed: end the attempt, never a fallback (v0.7 R03)
    except Exception as e:   # noqa: BLE001 - any other tool error is recorded, never retried
        obs = ToolObservation(status='failed', evidence={}, reason=f'{type(e).__name__}: {e}'[:500], backend=backend,
                              tool_version=mod.VERSION, production=mod.BACKENDS.get(backend, {}).get('production', False))
    return obs


def needs_fallback(obs):
    return obs is None or obs.status != 'ok'
