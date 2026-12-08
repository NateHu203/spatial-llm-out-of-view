"""chart_table tool (owner: elaine). Parser on DePlot-style and 7B-style text, fidelity, gold-table blindness."""
import inspect
import os
from pathlib import Path

import pytest

from team_fixtures import REPO, make_bundle
from agent.team import schema
from agent.team.data import load_bundle
from agent.team.fake_model import FakeHost
from agent.team.schema import ToolRequest
from agent.team.tools import chart_table as ct

FIX = REPO / 'tests' / 'fixtures' / 'team' / 'chart_table'


def test_parse_deplot_style_and_numbers():
    h, rows = ct.parse_table((FIX / 'deplot_style.txt').read_text(encoding='utf-8'))
    assert h == ['Year', 'Series A', 'Series B'] and len(rows) == 3
    assert [ct.parse_number(c) for c in rows[1]] == [2020.0, 12.0, None]          # 'nan' -> missing
    assert ct.parse_number(rows[2][1]) == -3.0 and ct.parse_number(rows[2][2]) == 25.0
    assert ct.parse_number('(4.5)') == -4.5 and ct.parse_number('$1,200') == 1200.0 and ct.parse_number('1e5') is None


def test_parse_markdown_and_rejects_non_tables():
    md = '| Year | A |\n|---|---|\n| 2019 | 10 |\n| 2020 | 11 |'
    assert ct.parse_table(md) == (['Year', 'A'], [['2019', '10'], ['2020', '11']])
    for bad in ('', 'The chart shows growth.', 'A | B', 'x | ' + ' | '.join(['c'] * 20) + '\n1 | 2'):
        assert ct.parse_table(bad) is None


def test_fidelity_against_gold_csv():
    gold = 'Year,Series A,Series B\n2019,10,20.5\n2020,12,22\n2021,-3,25'
    f = ct.fidelity((FIX / 'deplot_style.txt').read_text(encoding='utf-8'), gold)
    assert f['parsed'] and f['numeric_cells'] == 6 and f['matched_5pct'] == 5 and f['header_match'] == 1.0
    assert ct.fidelity('not a table', gold)['parsed'] is False


def test_run_both_backends_and_unknown(tmp_path):
    b = make_bundle(tmp_path / 'b')
    it = load_bundle(b).items['dev'][0]
    pin = schema.project(it, b)
    host = FakeHost()
    for backend in ('deplot', 'vlm_readout'):
        obs = ct.run(ToolRequest(it.item_id, 'chart_table', ct.VERSION, {}, dict(backend=backend, model_max_pixels=802816)), pin, host)
        assert obs.status == 'ok' and obs.evidence['n_rows'] == 2 and obs.backend == backend
    garbage = FakeHost(dict(table_text='I cannot read this chart.'))
    obs = ct.run(ToolRequest(it.item_id, 'chart_table', ct.VERSION, {}, dict(backend='deplot')), pin, garbage)
    assert obs.status == 'unknown' and obs.reason
    with pytest.raises(ValueError):
        ct.run(ToolRequest(it.item_id, 'chart_table', ct.VERSION, {}, dict(backend='ocr')), pin, host)


def test_gold_table_unreachable_from_the_tool(tmp_path):
    """The tool's only data input is the PolicyInput; the bundle's gold table lives in labels_dev.jsonl."""
    b = make_bundle(tmp_path / 'b', gold_table=True)
    pin = schema.project(load_bundle(b).items['dev'][0], b)
    assert not any('gold' in f or 'table' in f for f in pin.__dataclass_fields__)
    src = inspect.getsource(ct.run)
    assert 'labels' not in src and 'gold' not in src
    assert os.path.exists(os.path.join(b, 'labels_dev.jsonl'))
