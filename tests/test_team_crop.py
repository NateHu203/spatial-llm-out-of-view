"""crop tool (owner: yitong). Coordinate contract against the installed Qwen2-VL processor rule; geometry cases."""
import inspect
import math

import pytest
from PIL import Image

from team_fixtures import make_bundle
from agent.team import schema
from agent.team.data import load_bundle
from agent.team.fake_model import FakeHost
from agent.team.schema import ToolRequest
from agent.team.tools import crop


def test_smart_resize_matches_installed_transformers():
    tm = pytest.importorskip('transformers.models.qwen2_vl.image_processing_qwen2_vl')
    for h, w in ((428, 640), (480, 640), (1080, 1920), (333, 1200), (2000, 300), (56, 56), (100, 4000)):
        for mp in (802816, 200704, 14 * 14 * 4 * 1280):
            assert crop.smart_resize(h, w, max_pixels=mp) == tuple(tm.smart_resize(h, w, factor=28, min_pixels=56 * 56, max_pixels=mp)), (h, w, mp)


def test_box_mapping_and_validation():
    box, _ = crop.to_original_box([28, 14, 56, 42], (644, 420), (640, 428))           # resized -> original
    assert all(math.isclose(a, b, rel_tol=1e-9) for a, b in zip(box, [28 * 640 / 644, 14 * 428 / 420, 56 * 640 / 644, 42 * 428 / 420]))
    assert crop.to_original_box([56, 42, 28, 14], (644, 420), (640, 428))[0] == box   # swapped corners are sorted
    for bad, why in (([1, 2, 3], 'four'), ([0, 0, float('nan'), 5], 'NaN'), ([5, 5, 5, 9], 'empty'),
                     ([700, 500, 800, 600], 'outside'), (['a', 1, 2, 3], 'numeric'), (None, 'four')):
        b, reason = crop.to_original_box(bad, (644, 420), (640, 428))
        assert b is None and why in reason


def test_expand_clamp_and_size():
    px = crop.expand_box([0, 0, 10, 10], (640, 428))
    assert px[0] == 0 and px[1] == 0 and px[2] - px[0] >= 56 and px[3] - px[1] >= 56          # min side, clamped
    px = crop.expand_box([600, 400, 640, 428], (640, 428))
    assert px[2] == 640 and px[3] == 428
    tw, th = crop.target_size(100, 50, 802816)
    assert tw * th <= 802816 and abs(tw / th - 2.0) < 0.05 and tw <= 400                     # max upscale 4x


def test_run_writes_a_crop_within_budget_and_never_reads_gold(tmp_path):
    b = make_bundle(tmp_path / 'b', domain='d4')
    it = load_bundle(b).items['dev'][0]
    pin = schema.project(it, b)
    req = ToolRequest(it.item_id, 'crop', crop.VERSION, {'bbox_2d': [5, 5, 30, 30]},
                      dict(scratch_dir=str(tmp_path / 's'), crop_max_pixels=20000))
    obs = crop.run(req, pin, FakeHost())
    assert obs.status == 'ok'
    im = Image.open(obs.evidence['crop_path'])
    assert im.width * im.height <= 20000
    bad = crop.run(ToolRequest(it.item_id, 'crop', crop.VERSION, {'bbox_2d': [1, 1, 1, 1]}, dict(scratch_dir=str(tmp_path / 's'))), pin, FakeHost())
    assert bad.status == 'invalid'
    assert 'gold' not in inspect.getsource(crop.run)
