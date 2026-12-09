"""D3 exporter on a synthetic mini-ChartQA (no real data): splits, historical exclusion, label custody, checksums."""
import io
import json
import os
import zipfile

import pytest

from team_fixtures import REPO  # noqa: F401  (puts the repo on sys.path)
from agent.team import data
from tools import prepare_team_data as ptd


def _png(c, s=0):
    from PIL import Image
    b = io.BytesIO(); Image.new('RGB', (30, 20), (c, s, 0)).save(b, format='PNG'); return b.getvalue()


@pytest.fixture
def root(tmp_path):
    pd = pytest.importorskip('pandas')
    d = tmp_path / 'data'; (d / 'chartqa' / 'data').mkdir(parents=True)
    zf = zipfile.ZipFile(d / 'chartqa' / 'ChartQA Dataset.zip', 'w')
    for split, n in (('train', 5), ('val', 4), ('test', 3)):
        rows = []
        for g in range(n):
            name = f'{split}{g}.png'
            for q in range(2):
                rows.append(dict(imgname=name, query=f'q{q} about {name}?', label=str(g + q), type='human',
                                 image=dict(bytes=_png(g * 10, {'train': 0, 'val': 50, 'test': 100}[split]), path=None)))
            rows.append(dict(imgname=name, query='machine q?', label='x', type='augmented', image=dict(bytes=_png(1), path=None)))
            zf.writestr(f'ChartQA Dataset/{split}/tables/{split}{g}.csv', f'Year,V\n2020,{g}\n')
        pd.DataFrame(rows).to_parquet(d / 'chartqa' / 'data' / f'{split}-00000-of-00001.parquet')
    zf.close()
    return d


def test_export_d3(root, tmp_path):
    excl = tmp_path / 'hist.json'; json.dump([dict(imgname='val0.png')], open(excl, 'w'))
    out = tmp_path / 'bundle'
    meta = ptd.export_d3(str(root), str(out), n_train=6, n_dev=4, exclude=str(excl))
    assert data.verify_bundle(str(out)) == []
    b = data.load_bundle(str(out), with_labels=True)
    assert len(b.items['train']) == 6 and len(b.items['dev']) == 4
    assert not any('val0.png' in it.group_id for it in b.items['dev'])              # historical chart excluded
    assert all(it.question != 'machine q?' for it in b.all_items())                  # human questions only
    lab = b.labels[b.items['dev'][0].item_id]
    assert 'gold_table' in lab.extra                                                 # scorer side only
    assert 'gold_table' not in open(out / 'items_dev.jsonl').read()
    assert meta['counts']['dev']['groups'] == 2
    with pytest.raises(SystemExit):
        ptd.export_d3(str(root), str(out), 1, 1)                                     # bundles are immutable


def test_confirm_only_central(root, tmp_path):
    assert ptd.main(['d3', '--out', str(tmp_path / 'x'), '--data-root', str(root), '--confirm', '2']) == 2
    with pytest.raises(SystemExit, match='exclude'):
        ptd.export_d3(str(root), str(tmp_path / 'z'), 2, 2)                         # dev without an exclusion list
    excl = tmp_path / 'h.json'; json.dump([dict(imgname='val0.png')], open(excl, 'w'))
    ptd.export_d3(str(root), str(tmp_path / 'c'), 2, 2, n_confirm=2, role='central', exclude=str(excl))
    assert os.path.exists(tmp_path / 'c' / 'labels_confirm.jsonl')
    ptd.export_d3(str(root), str(tmp_path / 'm'), 2, 2, n_confirm=2, role='member', allow_no_exclusion=True)
    assert json.load(open(tmp_path / 'm' / 'bundle.json'))['historical_exclusion'].startswith('NONE')
    assert not os.path.exists(tmp_path / 'm' / 'labels_confirm.jsonl')
    assert ptd.main(['d2', '--out', str(tmp_path / 'y')]) == 2                      # D2 goes through an allocation
    with pytest.raises(SystemExit, match='train.jsonl missing'):                    # and needs VSR train
        ptd.allocate('d2', str(tmp_path / 'nodata'), str(excl), dict(dev=1), 'supported')


# ------------------------------------------------------------------------------------------------ D1 / D2 / D4 (review v1.3)
def _jpg(c, s=0, size=(40, 30)):
    from PIL import Image
    b = io.BytesIO(); Image.new('RGB', size, (c, s, 90)).save(b, format='JPEG', quality=95); return b.getvalue()


def _mp4(n_frames, shade):
    av = pytest.importorskip('av'); np = pytest.importorskip('numpy')
    b = io.BytesIO(); c = av.open(b, 'w', format='mp4'); s = c.add_stream('mpeg4', rate=10)
    s.width, s.height, s.pix_fmt = 64, 48, 'yuv420p'
    for i in range(n_frames):
        frame = np.zeros((48, 64, 3), np.uint8); frame[..., 0] = shade; frame[..., 1] = (i * 7) % 256
        for p in s.encode(av.VideoFrame.from_ndarray(frame, format='rgb24')):
            c.mux(p)
    for p in s.encode():
        c.mux(p)
    c.close()
    return b.getvalue()


def _hist(tmp_path, name, rows):
    p = tmp_path / name; json.dump(rows, open(p, 'w')); return str(p)


def _alloc(domain, root, hist, tmp_path, name='a.json', population=None, **req):
    A = ptd.allocate(domain, str(root), hist, dict(dev=req.get('dev', 0), confirm=req.get('confirm', 0),
                                                   train=req.get('train', 0)), population)
    p = tmp_path / name; p.write_bytes(ptd.allocation_bytes(A)); return str(p), A


def _groups(out, split):
    b = data.load_bundle(str(out))
    return {it.group_id for it in b.items.get(split, [])}


@pytest.fixture
def pt_root(tmp_path):
    """Mini Perception Test: 6 train videos, 4 valid videos (one a cup game with a cut). video_t5 is a byte-identical
    copy of video_t4 under another name (an alias)."""
    pytest.importorskip('av')
    d = tmp_path / 'data' / 'perception_test'; d.mkdir(parents=True)
    for split, vids in (('train', [f'video_t{i}' for i in range(6)]), ('valid', [f'video_v{i}' for i in range(4)])):
        ann, cut = {}, {}
        with zipfile.ZipFile(d / f'{split}_videos.zip', 'w') as zv:
            for k, v in enumerate(vids):
                shade = 40 * (4 if v == 'video_t5' else k) + (0 if split == 'train' else 20)
                zv.writestr(f'videos/{v}.mp4', _mp4(40, shade))
                qs = [dict(id=q, question=f'Where is the ball in {v} ({q})?', options=['a', 'b', 'c'], answer_id=q % 3,
                           area='physics', reasoning='predictive', tag=['object permanence'] if q < 2 else ['action counting'])
                      for q in range(3)]
                ann[v] = dict(metadata=dict(split=split, video_id=v, frame_rate=10.0, num_frames=40, is_cup_game=int(k == 0)),
                              mc_question=qs)
                cut[v] = 20 if (split == 'valid' and k == 0) else -1
        with zipfile.ZipFile(d / f'mc_question_{split}_annotations.zip', 'w') as za:
            za.writestr(f'mc_question_{split}.json', json.dumps(ann))
        json.dump(cut, open(d / f'cut_frame_mapping_{split}.json', 'w'))
    return tmp_path / 'data'


def test_x1_history_covering_all_valid_videos_leaves_no_fresh_capacity(pt_root, tmp_path):
    """The E6b situation: every valid video already used -> dev/confirm only from fresh train videos; a request beyond
    the fresh pool is refused with a capacity report, never filled with used videos."""
    hist = _hist(tmp_path, 'h1.json', [dict(video=f'video_v{i}') for i in range(4)] + [dict(video='video_t0')])
    rep = ptd.allocate('d1', str(pt_root), hist, dict(dev=4, confirm=0, train=0), report_only=True)
    cap = rep['capacity']
    assert cap['fresh_questions'] == 10 and cap['fresh_groups'] == 4 and rep['shortfall'] == []   # t1-t3, {t4, t5}
    with pytest.raises(SystemExit, match='insufficient capacity') as e:
        ptd.allocate('d1', str(pt_root), hist, dict(dev=12, confirm=0, train=0))
    assert '"fresh_questions": 10' in str(e.value)
    path, A = _alloc('d1', pt_root, hist, tmp_path, dev=4, train=4)
    dev_names = {n for g in A['splits']['dev'] for n in g['names']}
    assert not dev_names & {'video_v0', 'video_v1', 'video_v2', 'video_v3', 'video_t0'}  # used videos never in dev
    assert all(g['fresh'] for g in A['splits']['dev'])
    every = [g for s in A['splits'].values() for g in s]
    assert all(g['names'] == ['video_t4', 'video_t5'] for g in every if 'video_t5' in g['names'])   # aliases together


def test_x1_e6b_video_absent_from_e6a_is_rejected(pt_root, tmp_path):
    e6a_only = _hist(tmp_path, 'e6a.json', [dict(video='video_t0')])
    consolidated = _hist(tmp_path, 'all.json', [dict(video='video_t0'), dict(video='video_v2')])
    _, A1 = _alloc('d1', pt_root, e6a_only, tmp_path, 'a1.json', dev=8)
    _, A2 = _alloc('d1', pt_root, consolidated, tmp_path, 'a2.json', dev=6)
    assert 'video_v2' in {n for g in A1['splits']['dev'] for n in g['names']}       # incomplete history lets it in
    assert 'video_v2' not in {n for g in A2['splits']['dev'] for n in g['names']}   # the consolidated one does not


def test_x1_d1_export_frames_cut_and_membership(pt_root, tmp_path):
    hist = _hist(tmp_path, 'h.json', [dict(video='video_v1')])
    path, A = _alloc('d1', pt_root, hist, tmp_path, dev=4, confirm=2, train=4)
    out = tmp_path / 'b1'
    meta = ptd.export_allocation(path, str(pt_root), str(out), ['train', 'dev', 'confirm'], role='central',
                                 n_frames=8, long_side=56)
    assert data.verify_bundle(str(out)) == []
    b = data.load_bundle(str(out), with_labels=True)
    assert [len(b.items[s]) for s in ('train', 'dev', 'confirm')] == [4, 4, 2]
    assert meta['allocation_sha256'] == ptd._sha(open(path, 'rb').read())
    for it in b.all_items():
        assert it.kind == 'mc' and len(it.media) == 8
        ts = [m.timestamp_ms for m in it.media]
        assert ts == sorted(ts) and max(ts) <= it.cutoff_ms                              # nothing after the cut
    assert all('action counting' not in str(b.labels[it.item_id].extra['tags']) for it in b.all_items())


@pytest.fixture
def vsr_root(tmp_path):
    d = tmp_path / 'data'; (d / 'vsr').mkdir(parents=True); (d / 'coco2017').mkdir()
    rows = []
    rels = ['left of', 'behind', 'above', 'inside', 'under', 'right of']
    with zipfile.ZipFile(d / 'coco2017' / 'train2017.zip', 'w') as zc:
        for i in range(16):
            img = f'{i:012d}.jpg'
            zc.writestr(f'train2017/{img}', _jpg(200 if i == 15 else i * 12, 7))       # 15 = alias of nothing
            link = f'http://images.cocodataset.org/train2017/{img}'
            rel = rels[i % len(rels)]
            rows.append(dict(image=img, image_link=link, caption=f'The cat is {rel} the dog {i}.', label=i % 2, relation=rel))
            rows.append(dict(image=img, image_link=link, caption=f'The cat is close to the dog {i}.', label=1, relation='close to'))
        zc.writestr('train2017/alias_of_3.jpg', _jpg(3 * 12, 7))                         # same bytes as photo 3
        rows.append(dict(image='alias_of_3.jpg', image_link='http://images.cocodataset.org/train2017/alias_of_3.jpg',
                         caption='The cup is left of the plate.', label=1, relation='left of'))
    (d / 'vsr' / 'train.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return d


def test_x2_separate_exports_from_one_allocation_are_disjoint_and_consistent(vsr_root, tmp_path):
    hist = _hist(tmp_path, 'h2.json', [dict(image='000000000000.jpg')])
    path, A = _alloc('d2', vsr_root, hist, tmp_path, population='broad', dev=3, confirm=2, train=4)
    e = {}
    for name, splits, role in (('dev', ['dev'], 'member'), ('conf', ['confirm'], 'central'), ('train', ['train'], 'member'),
                               ('all', ['train', 'dev', 'confirm'], 'central')):
        ptd.export_allocation(path, str(vsr_root), str(tmp_path / name), splits, role=role)
        assert data.verify_bundle(str(tmp_path / name)) == []
        e[name] = tmp_path / name
    dev, conf, train = _groups(e['dev'], 'dev'), _groups(e['conf'], 'confirm'), _groups(e['train'], 'train')
    assert not (dev & conf) and not (dev & train) and not (conf & train)              # separate calls stay disjoint
    assert dev == _groups(e['all'], 'dev') and conf == _groups(e['all'], 'confirm') and train == _groups(e['all'], 'train')
    bs = [data.load_bundle(str(e[k])) for k in ('dev', 'conf', 'train')]
    assert data.media_overlap(bs) == {}                                                 # no shared image content


def test_x2_requested_sizes_take_a_prefix_and_never_move_groups(vsr_root, tmp_path):
    hist = _hist(tmp_path, 'h2.json', [dict(image='000000000000.jpg')])
    path, A = _alloc('d2', vsr_root, hist, tmp_path, population='broad', dev=4, train=4)
    ptd.export_allocation(path, str(vsr_root), str(tmp_path / 'small'), ['dev'], n=dict(dev=2))
    ptd.export_allocation(path, str(vsr_root), str(tmp_path / 'full'), ['dev'])
    small = [it.item_id for it in data.load_bundle(str(tmp_path / 'small')).items['dev']]
    full = [it.item_id for it in data.load_bundle(str(tmp_path / 'full')).items['dev']]
    assert small == full[:2]                                                            # a prefix of the same split
    with pytest.raises(SystemExit, match='new, reviewed allocation'):
        ptd.export_allocation(path, str(vsr_root), str(tmp_path / 'big'), ['dev'], n=dict(dev=99))
    with pytest.raises(SystemExit, match='central'):
        ptd.export_allocation(path, str(vsr_root), str(tmp_path / 'c'), ['confirm'])


def test_x2_aliases_stay_together_and_history_matches_content(vsr_root, tmp_path):
    hist = _hist(tmp_path, 'h2.json', [dict(image='000000000003.jpg')])               # its alias must go too
    _, A = _alloc('d2', vsr_root, hist, tmp_path, population='broad', dev=6, train=6)
    dev_names = {n for g in A['splits']['dev'] for n in g['names']}
    assert '000000000003.jpg' not in dev_names and 'alias_of_3.jpg' not in dev_names
    every = [g for s in A['splits'].values() for g in s]
    merged = [g for g in every if 'alias_of_3.jpg' in g['names']]
    assert not merged or merged[0]['names'] == ['000000000003.jpg', 'alias_of_3.jpg']   # one group, one split


def test_x2_tampered_membership_and_unfrozen_allocation_are_refused(vsr_root, tmp_path, capsys):
    hist = _hist(tmp_path, 'h2.json', [dict(image='000000000000.jpg')])
    path, A = _alloc('d2', vsr_root, hist, tmp_path, population='broad', dev=3, train=3)
    out = tmp_path / 'b'
    ptd.export_allocation(path, str(vsr_root), str(out), ['train', 'dev'])
    # move one dev item into train inside the bundle, re-hash the files: the allocation still says dev
    rows = [json.loads(x) for x in (out / 'items_dev.jsonl').read_text().splitlines()]
    moved = dict(rows[0], split='train')
    (out / 'items_dev.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows[1:]))
    (out / 'items_train.jsonl').write_text((out / 'items_train.jsonl').read_text() + json.dumps(moved) + '\n')
    import hashlib
    lines = [f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out).as_posix()}\n'
             for p in sorted(out.rglob('*')) if p.is_file() and p.name != 'checksums.sha256']
    (out / 'checksums.sha256').write_text(''.join(lines))
    assert any('allocated to dev, not train' in p for p in data.verify_bundle(str(out)))


def test_x2_eligibility_and_preflight_need_a_frozen_allocation(vsr_root, tmp_path, capsys):
    from agent.team import submission
    from team_fixtures import release_fixture, scientific_meta
    proto = json.load(open(REPO / 'configs/team/protocol_v1.json'))
    assert set(proto['allocation_required']) == {'d1', 'd2', 'd4'}
    ctx, make_manifest = release_fixture(protocol=dict(proto, allocations=dict(proto['allocations'], d3=[])))
    M = make_manifest(domain='d3')
    meta = scientific_meta()
    assert submission.eligibility(M, meta, [dict(evidence='deployable')], ctx)['eligible']   # d3 needs none
    # a d2 bundle with no allocation, or an unfrozen one, is refused by the claim gate
    p2 = dict(proto, allocations=dict(proto['allocations'], d2=['f' * 64]))
    ctx2, mk2 = release_fixture(protocol=p2)
    r = submission.eligibility(mk2(domain='d2'), dict(meta, allocation_sha256='0' * 64), [dict(evidence='deployable')], ctx2)
    assert any('split allocation frozen' in x for x in r['reasons'])
    # preflight: a real (non-fake) d2 job on a bundle without an allocation stops before any model time
    b = make_d2_plain_bundle(tmp_path)
    code = _cli_team('smoke', '--config', 'configs/team/d2_vsr.json', '--bundle', b, '--member', 'nate', '--candidate',
                     '--n', '1', '--dry-run', '--work', str(tmp_path / 'w'))
    assert code == 2 and 'split allocation' in _last_json(capsys)['error']


def make_d2_plain_bundle(tmp_path):
    from team_fixtures import make_bundle
    return make_bundle(tmp_path / 'plain', domain='d2', n_groups=2, q_per_group=1, kind='open')


def _cli_team(*args):
    from tools import team_run
    try:
        return team_run.main(list(args))
    except SystemExit as e:
        return e.code


def _last_json(capsys):
    return json.loads([x for x in capsys.readouterr().out.strip().splitlines() if x.startswith('{')][-1])


def test_x3_d2_population_is_explicit_and_counted(vsr_root, tmp_path):
    hist = _hist(tmp_path, 'h2.json', [dict(image='000000000000.jpg')])
    with pytest.raises(SystemExit, match='population'):
        ptd.allocate('d2', str(vsr_root), hist, dict(dev=1, confirm=0, train=0), None)
    _, sup = _alloc('d2', vsr_root, hist, tmp_path, 's.json', population='supported', dev=4, train=2)
    _, brd = _alloc('d2', vsr_root, hist, tmp_path, 'b.json', population='broad', dev=4, train=2)
    U = ptd.universe_d2(str(vsr_root), 'supported')
    assert all(c['label']['extra']['support'] == 'supported' for c in U['candidates'])
    assert not any(r in ('behind', 'inside') for r in sup['policy']['relations'])
    assert {'behind', 'inside'} <= set(brd['policy']['relations'])                     # only under the broad policy
    assert set(brd['source_counts']['candidates_by_support']) == {'supported', 'depth', 'containment'}
    assert 'fresh_questions_by_support' in brd['capacity']
    path = tmp_path / 's.json'
    ptd.export_allocation(str(path), str(vsr_root), str(tmp_path / 'sb'), ['dev'])
    b = data.load_bundle(str(tmp_path / 'sb'), with_labels=True)
    assert all(b.labels[it.item_id].extra['tool_relation'] in ('left_of', 'right_of', 'above', 'below') for it in b.all_items())
    assert 'support' not in (tmp_path / 'sb' / 'items_dev.jsonl').read_text()           # scorer side only


def test_d2_relations_match_the_photo_packets():
    pytest.importorskip('numpy')
    from agent.photo_packets import REL
    assert set(REL) == set(ptd.D2_RELATIONS)
    from agent.team.tools.spatial import RELATIONS
    assert set(ptd.D2_SUPPORTED.values()) == set(RELATIONS)                             # supported = the tool's scope


@pytest.fixture
def gqa_root(tmp_path):
    d = tmp_path / 'data'; (d / 'visual_cot' / 'metadata').mkdir(parents=True); (d / 'gqa').mkdir()
    rows = []
    with zipfile.ZipFile(d / 'gqa' / 'images.zip', 'w') as zg:
        for i in range(10):
            img = f'{2300000 + i}.jpg'
            zg.writestr(f'images/{img}', _jpg(i * 25, 3, size=(500, 400)))
            rows.append(dict(question=f'What colour is the tiny sign {i}?', answer=f'red{i}', image=img, width=500,
                             height=400, bboxs=[[10, 10, 40, 40]], dataset='gqa', split='train'))
            rows.append(dict(question=f'Big box {i}?', answer='y', image=img, width=500, height=400,
                             bboxs=[[0, 0, 400, 300]], dataset='gqa', split='train'))     # 60%: not a small detail
        bad = {'2400001.jpg': [[21, 63, 21, 63]], '2400002.jpg': [[40, 40, 10, 10]], '2400003.jpg': [[480, 10, 520, 30]],
               '2400004.jpg': [[float('nan'), 1, 2, 3]], '2400005.jpg': [[-5, 10, 20, 30]]}
        for img, box in bad.items():
            zg.writestr(f'images/{img}', _jpg(7, 7, size=(500, 400)))
            rows.append(dict(question=f'Bad box {img}?', answer='z', image=img, width=500, height=400, bboxs=box))
        zg.writestr('images/2400009.jpg', _jpg(9, 9, size=(320, 240)))                 # metadata says 500 x 400
        rows.append(dict(question='Size mismatch?', answer='w', image='2400009.jpg', width=500, height=400, bboxs=[[1, 1, 9, 9]]))
    (d / 'visual_cot' / 'metadata' / 'gqa_cot_train.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return d


def test_x4_d4_geometry_is_validated_and_counted(gqa_root, tmp_path):
    hist = _hist(tmp_path, 'h4.json', [dict(image='2300003.jpg')])
    U = ptd.universe_d4(str(gqa_root))
    assert U['counts']['rejected_boxes'] == {'degenerate_or_reversed': 2, 'out_of_bounds': 2, 'nonfinite': 1}
    assert not any(c['name'].startswith('24000') and c['name'] != '2400009.jpg' for c in U['candidates'])
    path, A = _alloc('d4', gqa_root, hist, tmp_path, dev=3, train=6)
    every = {n for s in A['splits'].values() for g in s for n in g['names']}
    assert '2400009.jpg' not in every                                                   # size mismatch never allocated
    assert '2300003.jpg' not in {n for g in A['splits']['dev'] for n in g['names']}
    out = tmp_path / 'b4'
    ptd.export_allocation(path, str(gqa_root), str(out), ['train', 'dev'])
    assert data.verify_bundle(str(out)) == []
    b = data.load_bundle(str(out), with_labels=True)
    lab = b.labels[b.items['dev'][0].item_id]
    assert lab.extra['gold_box'] == [10.0, 10.0, 40.0, 40.0] and 'gold_box' not in (out / 'items_dev.jsonl').read_text()
    from PIL import Image
    assert Image.open(out / b.items['dev'][0].media[0].path).size == (500, 400)        # full resolution kept


@pytest.mark.parametrize('dom', ['d1', 'd2', 'd4'])
def test_direct_domain_exports_point_to_the_allocation(dom, tmp_path, capsys):
    assert ptd.main([dom, '--out', str(tmp_path / 'x')]) == 2
    assert 'allocation' in _last_json(capsys)['error']


def test_protocol_freezes_a_historical_list_for_every_domain():
    proto = json.load(open(REPO / 'configs/team/protocol_v1.json'))
    for d in ('d1', 'd2', 'd3', 'd4'):
        hs = proto['historical_exclusions'][d]
        assert hs and all(len(h) == 64 for h in hs)
    assert proto['historical_exclusions']['d1'] != ['f9f9a7c6d57a6023ebd4ea58f5516c8cb5f3b895a1dbf492c855b0c2a23d20c9']  # not E6a-only
