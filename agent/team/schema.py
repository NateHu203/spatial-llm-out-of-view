"""Records and their validation (pure; no third-party imports).

Plain: a question ("item") is stored apart from its answer ("label"). Models and tools only ever receive a
PolicyInput, a copy of the item with nothing that could reveal the answer: no reference answer, no gold box, no gold
data table. Every result row is keyed by (run_id, item_id, route, arm).
"""
import math
import os
from dataclasses import asdict, dataclass, field

DOMAINS = ('d1', 'd2', 'd3', 'd4')
KINDS = ('yn', 'mc', 'open')
SPLITS = ('train', 'dev', 'confirm')
ROUTES = ('focused',)
ARMS = ('3b_direct', '7b_direct', 'note_skip', 'note_shuffled', 'note_forced_tool', 'note_selective',
        'd1_7b_facts_then_7b_answer')
TOOL_ARMS = ('note_forced_tool', 'note_selective')
ORACLE_ARMS = ('table_note_gold', 'crop_gold')
TOOL_STATUSES = ('ok', 'unknown', 'invalid', 'failed')
ROW_STATUSES = ('ok', 'failed', 'aborted')
CODE_STATUSES = ('candidate', 'production', 'development')
EVIDENCE = ('deployable', 'oracle')
ARM_AVAILABILITY = ('applicable', 'tool', 'not_applicable')
# keys that may hold an answer or privileged evidence; never allowed in an item or a policy input
FORBIDDEN_KEYS = frozenset({'label', 'labels', 'answer', 'answers', 'reference', 'references', 'gold', 'gold_box',
                            'gold_table', 'bbox', 'bboxs', 'table', 'source_table', 'target', 'correct'})


class SchemaError(ValueError):
    pass


def finite(x, what='value'):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise SchemaError(f'{what} must be a finite number, got {x!r}')
    return x


def safe_relpath(root, rel):
    """Resolve a media path inside root; rejects absolute paths, '..' and symlink escapes."""
    if not isinstance(rel, str) or not rel or os.path.isabs(rel) or rel.startswith(('/', '\\')) or ':' in rel:
        raise SchemaError(f'media path must be relative: {rel!r}')
    if '..' in rel.replace('\\', '/').split('/'):
        raise SchemaError(f'media path may not contain "..": {rel!r}')
    root_r = os.path.realpath(root)
    full = os.path.realpath(os.path.join(root_r, rel))
    if os.path.commonpath([root_r, full]) != root_r:
        raise SchemaError(f'media path escapes the bundle: {rel!r}')
    return full


@dataclass(frozen=True)
class Media:
    id: str
    path: str
    sha256: str
    timestamp_ms: float = None     # video frames only

    def __post_init__(self):
        if not self.id or not self.path or len(self.sha256 or '') != 64:
            raise SchemaError(f'media needs id, path and a sha256: {self}')
        if self.timestamp_ms is not None:
            finite(self.timestamp_ms, 'timestamp_ms')


@dataclass(frozen=True)
class Item:
    """A question with its public inputs only. Labels live in a separate file (data.py)."""
    item_id: str
    group_id: str
    domain: str
    split: str
    kind: str
    question: str
    media: tuple
    options: tuple = ()
    source_revision: str = ''
    cutoff_ms: float = None        # video: frames after this time are never given to a model or tool

    def __post_init__(self):
        if self.domain not in DOMAINS or self.split not in SPLITS or self.kind not in KINDS:
            raise SchemaError(f'bad domain/split/kind in item {self.item_id}')
        if not self.item_id or not self.group_id or not self.question:
            raise SchemaError('item needs item_id, group_id and question')
        if self.kind == 'mc' and len(self.options) < 2:
            raise SchemaError(f'mc item {self.item_id} needs options')
        if not self.media:
            raise SchemaError(f'item {self.item_id} has no media')

    @staticmethod
    def from_row(row):
        bad = FORBIDDEN_KEYS & set(row)
        if bad:
            raise SchemaError(f'item row {row.get("item_id")} carries label-like keys {sorted(bad)}; labels are separate')
        r = dict(row)
        r['media'] = tuple(Media(**m) for m in r.get('media', []))
        r['options'] = tuple(r.get('options') or ())
        known = {f for f in Item.__dataclass_fields__}
        extra = set(r) - known
        if extra:
            raise SchemaError(f'unknown item fields {sorted(extra)}')
        return Item(**r)


@dataclass(frozen=True)
class Label:
    item_id: str
    answer: object                 # str for open/yn text, int index for mc/yn
    extra: dict = field(default_factory=dict)   # scorer-only: gold_box, gold_table, ...


@dataclass(frozen=True)
class PolicyInput:
    """Everything a model or tool may see about an item."""
    item_id: str
    domain: str
    kind: str
    question: str
    options: tuple
    media_paths: tuple
    cutoff_ms: float = None


def project(item, bundle_root):
    """The only way to build model-facing input: from an Item (which cannot hold labels), with checked paths."""
    if not isinstance(item, Item):
        raise SchemaError('project() takes an Item, never a raw row')
    paths = tuple(safe_relpath(bundle_root, m.path) for m in item.media
                  if item.cutoff_ms is None or m.timestamp_ms is None or m.timestamp_ms <= item.cutoff_ms)
    return PolicyInput(item.item_id, item.domain, item.kind, item.question, item.options, paths, item.cutoff_ms)


def row_key(run_id, item_id, route, arm):
    if route not in ROUTES or (arm not in ARMS and arm not in ORACLE_ARMS):
        raise SchemaError(f'bad route/arm {route}/{arm}')
    return (run_id, item_id, route, arm)


ROW_FIELDS = ('run_id', 'item_id', 'group_id', 'split', 'route', 'arm', 'status', 'pred', 'evidence')


def validate_row(r):
    miss = [k for k in ROW_FIELDS if k not in r]
    if miss:
        raise SchemaError(f'row missing {miss}')
    row_key(r['run_id'], r['item_id'], r['route'], r['arm'])
    if r['status'] not in ROW_STATUSES or r['evidence'] not in EVIDENCE or r['split'] not in SPLITS:
        raise SchemaError(f'bad status/evidence/split in row {r["item_id"]}/{r["arm"]}')
    if r['arm'] in ORACLE_ARMS and r['evidence'] != 'oracle':
        raise SchemaError('oracle arms must carry evidence=oracle')
    for k, v in r.items():
        if isinstance(v, float):
            finite(v, k)
    return r


@dataclass
class ToolRequest:
    item_id: str
    tool: str
    tool_version: str
    arguments: dict
    budget: dict

    def to_dict(self):
        return asdict(self)


@dataclass
class ToolObservation:
    status: str
    evidence: dict
    text: str = ''
    backend: str = ''
    tool_version: str = ''
    reason: str = ''
    timings_ms: dict = field(default_factory=dict)
    production: bool = True

    def __post_init__(self):
        if self.status not in TOOL_STATUSES:
            raise SchemaError(f'tool status must be one of {TOOL_STATUSES}, got {self.status!r}')
        if self.status != 'ok' and not self.reason:
            raise SchemaError('a non-ok tool observation needs a reason')

    def to_dict(self):
        return asdict(self)
