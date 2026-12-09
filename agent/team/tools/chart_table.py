"""D3 chart-table tool (owner: Elaine; written centrally, INSTRUCTIONS_v2 section 2.3).

Method: DePlot (Liu et al., Findings of ACL 2023): step 1 turns the chart image into a data table, step 2 a language
model reasons over it. Here step 1 is this tool; step 2 is our 7B helper writing a short note from the table.

Backends:
    deplot       google/deplot (Pix2Struct, Apache-2.0), prompt "Generate underlying data table of the figure below:".
                 Output format, observed on 2026-12-07 with revision 6e76d62: rows separated by " <0x0A> ", cells by
                 " | ", missing cells as "nan"; the first row is the header.
    vlm_readout  the frozen 7B helper transcribes the table itself (no extra model; labelled, never called DePlot).
                 Visual budget: the domain's max_pixels (D3: 802,816), enforced by the processor (review v1.1 U1).
                 DePlot keeps its own native budget: Pix2Struct max_patches = 2,048 patches of 16 x 16 px, from its
                 pinned (hashed) preprocessor_config.json; recorded per call. Not comparable to Qwen pixels.

Plain: the tool reads the numbers off the chart into a small table. The table may contain mistakes, so the note
writer is told so. If the output cannot be read as a table, the tool says "unknown" and the helper writes its
ordinary note instead (one charged fallback). The tool never sees the chart's true table.
"""
import math
import re
import sys

from ..schema import ToolObservation
from .base import check_backend, fail

NAME = 'chart_table'
VERSION = 'chart_table-v1'
NEEDS_ARGUMENTS = False   # forced arm: dispatch directly with {} (v0.7 R09)
BACKENDS = {'deplot': dict(production=True, needs=['chart_table']),
            'vlm_readout': dict(production=True, needs=['helper'])}
DEPLOT_PROMPT = 'Generate underlying data table of the figure below:'
READOUT_PROMPT = ('Transcribe the data table underlying this chart. Write one row per line with cells separated by " | ". '
                  'The first line is the header (the label column, then one column per series). Write numbers exactly as '
                  'shown, without units. Write nothing else.')
MAX_ROWS, MAX_COLS = 60, 12
NUM_RE = re.compile(r'[-+]?(\d+(\.\d*)?|\.\d+)')


def parse_number(cell):
    """'1,234.5' -> 1234.5; '45%' -> 45.0; '$3' -> 3.0; '(3)' -> -3.0; 'nan'/'' -> None; text -> None."""
    s = str(cell).strip()
    if s.lower() in ('', 'nan', 'none', '-', 'n/a'):
        return None
    neg = s.startswith('(') and s.endswith(')')
    t = s.strip('()').replace('$', '').replace(',', '').replace('%', '').replace(' ', '')
    if not NUM_RE.fullmatch(t):
        return None
    v = float(t)
    if not math.isfinite(v):
        return None
    return -abs(v) if neg else v


def parse_table(text):
    """Linearized table -> (header, rows) or None if it is not a table. Accepts DePlot's ' <0x0A> ' row separator
    or real newlines; cells split on '|'."""
    if not text or not text.strip():
        return None
    t = text.replace('<0x0A>', '\n').replace('\r\n', '\n')
    lines = [ln.strip().strip('|').strip() for ln in t.split('\n') if ln.strip()]
    lines = [ln for ln in lines if set(ln) - set('-|: ')]          # drop markdown separator rows like |---|---|
    rows = [[c.strip() for c in ln.split('|')] for ln in lines if '|' in ln]
    if len(rows) < 2:
        return None
    width = len(rows[0])
    if width < 2 or width > MAX_COLS:
        return None
    body = [r for r in rows[1:MAX_ROWS + 1] if len(r) == width]
    if not body or len(body) < 0.5 * (len(rows) - 1):
        return None
    return rows[0], body


def render(header, body):
    return '\n'.join(' | '.join(r) for r in [header] + body)


def run(request, inputs, host):
    backend = request.budget.get('backend', 'vlm_readout')
    spec = check_backend(sys.modules[__name__], backend)
    if len(inputs.media_paths) != 1:
        return fail('invalid', 'chart_table needs exactly one chart image', backend, VERSION)
    img = inputs.media_paths[0]
    if backend == 'deplot':
        raw = host.call('deplot_table', image=img, prompt=DEPLOT_PROMPT, max_new=request.budget.get('table_max_new', 512))
    else:
        # the helper reads the chart under the SAME pixel budget as every other D3 helper/student call (review v1.1
        # U1): before, max_pixels was not forwarded and the processor default (12,845,056 px) applied. The caller must
        # state the budget, so a missing key is an error, not a silent default.
        if 'model_max_pixels' not in request.budget:
            raise ValueError('vlm_readout needs budget["model_max_pixels"] (the domain pixel budget)')
        raw = host.call('generate', role='helper', images=[img], prompt=READOUT_PROMPT,
                        max_new=request.budget.get('table_max_new', 512), max_pixels=request.budget['model_max_pixels'])
    text = raw['text'] if isinstance(raw, dict) else str(raw)
    parsed = parse_table(text)
    if parsed is None:
        return fail('unknown', 'output could not be read as a table', backend, VERSION, spec['production'], raw=text[:2000])
    header, body = parsed
    return ToolObservation(status='ok', evidence=dict(header=header, rows=body, n_rows=len(body)), text=render(header, body),
                           backend=backend, tool_version=VERSION, production=spec['production'])


# ------------------------------------------------------------------------------------------------ fidelity (scorer side)
def _close(g, v):
    return (abs(v - g) <= 0.05 * abs(g)) if g != 0 else v == 0


def max_matching(gold, pred):
    """Size of a maximum one-to-one matching between gold and predicted numbers, with an edge when _close(g, v).
    Augmenting paths (Kuhn's algorithm): O(G * E), small for chart tables (tens of cells)."""
    adj = [[j for j, v in enumerate(pred) if _close(g, v)] for g in gold]
    owner = [-1] * len(pred)                              # pred index -> gold index currently matched to it

    def augment(i, seen):
        for j in adj[i]:
            if not seen[j]:
                seen[j] = True
                if owner[j] < 0 or augment(owner[j], seen):
                    owner[j] = i
                    return True
        return False
    import sys
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 4 * len(gold) + 100))
    return sum(1 for i in range(len(gold)) if augment(i, [False] * len(pred)))


def fidelity(pred_text, gold_csv):
    """Compare an extracted table with the gold CSV (scorer-only; the gold table never reaches the tool).
    -> dict(parsed, numeric_cells, matched_5pct, match_rate, header_match).

    matched_5pct is the MAXIMUM number of one-to-one pairs (gold cell, extracted cell) whose values agree within 5% of
    the gold value (exactly, when the gold value is 0) (review v1.0 T1). Each extracted value is used at most once, so
    duplicates count only as often as they occur. Because it is a maximum matching, the score does not depend on the
    order of rows or cells in either table. It ignores which row/series a value sits in: a crude, backend-neutral
    diagnostic, not a measure of correctly aligned tables. Unparsable output scores 0; a gold table with no numeric
    cell gives match_rate None."""
    import csv
    import io
    gold = list(csv.reader(io.StringIO(gold_csv)))
    gnum = [v for r in gold[1:] for c in r[1:] for v in [parse_number(c)] if v is not None]
    p = parse_table(pred_text)
    if p is None:
        return dict(parsed=False, numeric_cells=len(gnum), matched_5pct=0, match_rate=0.0 if gnum else None, header_match=0.0)
    header, body = p
    pnum = [v for r in body for c in r[1:] for v in [parse_number(c)] if v is not None]
    hit = max_matching(gnum, pnum)
    gh = [h.strip().lower() for h in (gold[0][1:] if gold else [])]
    ph = [h.strip().lower() for h in header[1:]]
    hm = (sum(1 for h in gh if h in ph) / len(gh)) if gh else None
    return dict(parsed=True, numeric_cells=len(gnum), matched_5pct=hit, match_rate=(hit / len(gnum)) if gnum else None,
                header_match=hm)
