"""Real model host (runs only inside worker.py's child process). Pinned revisions from the RESOLVED protocol.

NOT YET EXERCISED ON A GPU: R0 stops for code review before the first (separately approved) smoke. The Qwen calls
mirror src/e6a.py's VLM class (option-token logits for yes/no and multiple choice, greedy generation otherwise).

Model identity (reviews v0.7 R05, v0.8 N2): `verify_role` builds a COMPLETE content manifest of every file a role
loads (weights, model config, processor, tokenizer, chat template, generation config), WITHOUT network access:
    local models (DePlot, Grounding DINO)  every file in the pinned folder except docs and the unused pickle weights;
                                           the required files must exist; declared weight hashes must match
    cached Hub models (Qwen)               every file of the pinned revision snapshot except docs; the required files
                                           and every shard named in the weight index must exist
Each file is identified by its SHA-256 (content, not size). Hashes are cached in <data_root>/.team_hash_cache.json,
keyed by real path and invalidated when size or modification time changes, so the 16 GB 7B is not re-read every run.
The parent runs it in the preflight and binds the identities to the approved job; the worker runs it again right
before each load and compares. Any missing or changed asset raises ModelAssetError, a TERMINAL ProvenanceError:
the attempt stops; there is no fallback. Loading uses local_files_only=True.

Residency: at most one LARGE model (student 3B, helper 7B) is in GPU memory; loading one unloads the other, and every
load or switch is timed and returned with the call (load_ms, switch) so the runner can charge and report it. Small
models (DePlot 0.3B, Grounding DINO tiny) load on first use and stay.
"""
import gc
import json
import os
import time

from .errors import ProvenanceError

LETTERS = 'ABCDEFGHIJ'
HF_REQUIRED = ('config.json', 'model.safetensors.index.json', 'preprocessor_config.json', 'tokenizer_config.json',
               'tokenizer.json', 'generation_config.json')
LOCAL_REQUIRED = ('config.json', 'preprocessor_config.json', 'tokenizer_config.json', 'model.safetensors')
IGNORED = ('README.md', 'LICENSE', '.gitattributes', 'pytorch_model.bin')   # never loaded (safetensors preferred)
HASH_CACHE = '.team_hash_cache.json'


class ModelAssetError(ProvenanceError):
    pass


def _sha256(path, chunk=1 << 22):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


class _HashCache:
    """sha256 per real path, reused only while (size, mtime_ns) are unchanged. An optimisation, never an authority."""

    def __init__(self, data_root):
        self.path = os.path.join(data_root, HASH_CACHE)
        try:
            self.d = json.load(open(self.path, encoding='utf-8'))
        except (OSError, ValueError):
            self.d = {}
        self.dirty = False

    def sha(self, p):
        rp = os.path.realpath(p)
        st = os.stat(rp)
        e = self.d.get(rp)
        if e and e['size'] == st.st_size and e['mtime_ns'] == st.st_mtime_ns:
            return e['sha256']
        h = _sha256(rp)
        self.d[rp] = dict(size=st.st_size, mtime_ns=st.st_mtime_ns, sha256=h); self.dirty = True
        return h

    def save(self):
        if self.dirty:
            try:
                tmp = f'{self.path}.tmp-{os.getpid()}'
                json.dump(self.d, open(tmp, 'w', encoding='utf-8'))
                os.replace(tmp, self.path)
            except OSError:
                pass


def _manifest(d, required, cache):
    names = sorted(f for f in os.listdir(d) if os.path.isfile(os.path.join(d, f)) and f not in IGNORED
                   and not f.startswith('.'))
    miss = [f for f in required if f not in names]
    return {f: cache.sha(os.path.join(d, f)) for f in names}, miss


def verify_role(proto, role, data_root, full_hash=True):
    """-> identity {role, repo, revision, files: {name: sha256}} for EVERY file the role loads; raises ModelAssetError."""
    s = proto['models'][role]
    hint = f'(fetch with: python -m tools.team_models fetch --roles {role} --approved, after YiTong approves the download)'
    cache = _HashCache(data_root)
    try:
        if 'local_dir' in s:
            d = os.path.join(data_root, s['local_dir'])
            if not os.path.isdir(d):
                raise ModelAssetError(f'{role}: {d} missing {hint}')
            files, miss = _manifest(d, LOCAL_REQUIRED, cache)
            if miss:
                raise ModelAssetError(f'{role}: required files missing {miss} {hint}')
            pinned = s.get('sha256') or {}
            if not pinned:
                raise ModelAssetError(f'{role}: no pinned weight hash in the protocol')
            for f, want in pinned.items():
                if files.get(f) != want:
                    raise ModelAssetError(f'{role}: {f} sha256 {str(files.get(f))[:12]} != pinned {want[:12]}')
            return dict(role=role, repo=s['repo'], revision=s.get('revision'), files=files)
        try:
            from huggingface_hub import try_to_load_from_cache
        except ImportError as e:
            raise ModelAssetError(f'{role}: huggingface_hub unavailable ({e})')
        p = try_to_load_from_cache(s['repo'], 'config.json', revision=s['revision'])
        if not isinstance(p, str) or not os.path.exists(p):
            raise ModelAssetError(f'{role}: {s["repo"]}@{s["revision"][:12]} not in the local cache {hint}')
        d = os.path.dirname(p)
        idx_path = os.path.join(d, 'model.safetensors.index.json')
        shards = sorted(set(json.load(open(idx_path, encoding='utf-8'))['weight_map'].values())) if os.path.exists(idx_path) else []
        files, miss = _manifest(d, list(HF_REQUIRED) + shards, cache)
        if miss:
            raise ModelAssetError(f'{role}: snapshot lacks {miss} {hint}')
        return dict(role=role, repo=s['repo'], revision=s['revision'], files=files)
    finally:
        cache.save()


def roles_for(cfg, arms, backend):
    """Model roles a job needs (used for the preflight)."""
    roles = set()
    if any(a for a in arms if a not in ('7b_direct', 'd1_7b_facts_then_7b_answer')):
        roles.add('student')
    if any(a != '3b_direct' for a in arms):
        roles.add('helper')
    if any(a in ('note_forced_tool', 'note_selective') for a in arms):
        if backend == 'deplot':
            roles.add('chart_table')
        if cfg.get('tool') == 'spatial':
            roles.add('detector')
    return sorted(roles)


def image_size_kwargs(proc, max_pixels):
    """Processor-level pixel cap (review v1.1 U1). The PIL pre-resize in RealHost._images alone is not a cap: the
    processor's own resize rounds each side to a multiple of 28 and can round upward. Passing the cap as the image
    processor's size makes smart_resize enforce it after that rounding. None = the processor's defaults (d1 video)."""
    if not max_pixels:
        return {}
    return dict(size={'shortest_edge': proc.image_processor.size['shortest_edge'], 'longest_edge': int(max_pixels)})


def encode_inputs(proc, ims, prompt, as_video=False, prefill='', max_pixels=None):
    """Chat template + processor call, on the CPU. Images get the processor-level cap; video keeps its own sampler."""
    import numpy as np
    content = ([{'type': 'video'}] if as_video else [{'type': 'image'} for _ in ims]) + [{'type': 'text', 'text': prompt}]
    text = proc.apply_chat_template([{'role': 'user', 'content': content}], add_generation_prompt=True, tokenize=False) + prefill
    kw = dict(text=[text], return_tensors='pt')
    if as_video:
        kw['videos'] = [np.stack([np.asarray(i) for i in ims])]
        kw['videos_kwargs'] = dict(do_sample_frames=False)
    elif ims:
        kw['images'] = ims
        size = image_size_kwargs(proc, max_pixels)
        if size:
            kw['images_kwargs'] = size
    return proc(**kw)


def visual_input(x, merge=2):
    """What the model actually received: the processor grids [t, h, w] (patches of 14 px) and the visual tokens after
    the 2x2 spatial merge. Recorded per call so a run shows its real visual budget (review v1.1 U1)."""
    key = 'image_grid_thw' if 'image_grid_thw' in x else 'video_grid_thw' if 'video_grid_thw' in x else None
    if key is None:
        return dict(visual_grid=[], visual_tokens=0, processed_pixels=0)
    grids = [[int(v) for v in g] for g in x[key].tolist()]
    return dict(visual_grid=grids, visual_tokens=sum(t * h * w for t, h, w in grids) // (merge * merge),
                processed_pixels=sum(h * w for _, h, w in grids) * 14 * 14)


class RealHost:
    def __init__(self, protocol, data_root, roles=None):
        self.proto = protocol if isinstance(protocol, dict) else json.load(open(protocol, encoding='utf-8'))
        self.data_root = data_root
        self.expected = roles or {}          # role -> identity recorded in the job (checked again before each load)
        self.large = None            # (role, model, processor)
        self.small = {}
        self.processor_cache = {}

    # ---------------------------------------------------------------- loading
    def _spec(self, role):
        return self.proto['models'][role]

    def _load_qwen(self, role):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        s = self._spec(role)
        self._check(role)
        m = AutoModelForImageTextToText.from_pretrained(s['repo'], revision=s['revision'], dtype=torch.bfloat16,
                                                        device_map='cuda', local_files_only=True).eval()
        p = AutoProcessor.from_pretrained(s['repo'], revision=s['revision'], local_files_only=True)
        return m, p

    def _check(self, role):
        ident = verify_role(self.proto, role, self.data_root, full_hash=True)
        if role in self.expected and self.expected[role] != ident:
            raise ModelAssetError(f'{role}: assets changed since the job was approved')
        return ident

    def _use_large(self, role):
        import torch
        if self.large and self.large[0] == role:
            return dict(load_ms=0.0, switch=False)
        t0 = time.perf_counter(); switch = self.large is not None
        if self.large:
            self.large = None; gc.collect(); torch.cuda.empty_cache()
        m, p = self._load_qwen(role)
        self.large = (role, m, p)
        return dict(load_ms=1000.0 * (time.perf_counter() - t0), switch=switch)

    def _processor(self, role='helper'):
        if role not in self.processor_cache:
            from transformers import AutoProcessor
            s = self._spec(role)
            self._check(role)
            self.processor_cache[role] = AutoProcessor.from_pretrained(s['repo'], revision=s['revision'], local_files_only=True)
        return self.processor_cache[role]

    # ---------------------------------------------------------------- inputs
    @staticmethod
    def _images(paths, max_pixels=None):
        from PIL import Image
        ims = []
        for p in paths:
            im = Image.open(p).convert('RGB')
            if max_pixels and im.width * im.height > max_pixels:
                s = (max_pixels / (im.width * im.height)) ** 0.5
                im = im.resize((max(28, int(im.width * s)), max(28, int(im.height * s))))
            ims.append(im)
        return ims

    def _enc(self, proc, images, prompt, as_video=False, prefill='', max_pixels=None):
        x = encode_inputs(proc, self._images(images, max_pixels), prompt, as_video, prefill, max_pixels)
        return {k: v.to('cuda') for k, v in x.items()}

    # ---------------------------------------------------------------- ops
    def call(self, op, **kw):
        fn = getattr(self, f'op_{op}', None)
        if fn is None:
            raise ValueError(f'unknown op {op!r}')
        r = fn(**kw)
        r.setdefault('production', True)
        return r

    def op_generate(self, role, images, prompt, max_new, prefill='', as_video=False, max_pixels=None):
        import torch
        res = self._use_large(role)
        _, m, p = self.large
        e = self._enc(p, images, prompt, as_video, prefill, max_pixels)
        with torch.no_grad():
            g = m.generate(**e, max_new_tokens=max_new, do_sample=False)
        new = g[0, e['input_ids'].shape[1]:]
        text = (prefill + p.tokenizer.decode(new, skip_special_tokens=True)).strip()
        return dict(text=text, n_tok=int(len(new)), cap_hit=int(len(new)) >= max_new, max_pixels=max_pixels,
                    **visual_input(e), **res)

    def op_answer(self, role, kind, images, prompt, n_options=0, as_video=False, max_pixels=None):
        import torch
        res = self._use_large(role)
        _, m, p = self.large
        e = self._enc(p, images, prompt, as_video, '', max_pixels)
        tok = p.tokenizer
        with torch.no_grad():
            if kind in ('yn', 'mc'):
                keys = ['No', 'Yes'] if kind == 'yn' else list(LETTERS[:n_options])
                ids = [tok.encode(w, add_special_tokens=False)[0] for w in keys]
                lg = m(**e, logits_to_keep=1).logits[0, -1].float()
                pr = torch.softmax(lg[ids], 0)
                return dict(pred=int(pr.argmax()), conf=float(pr.max()), max_pixels=max_pixels, **visual_input(e), **res)
            g = m.generate(**e, max_new_tokens=self.proto['generation']['answer_open_max_new'], do_sample=False)
            new = g[0, e['input_ids'].shape[1]:]
            return dict(pred=tok.decode(new, skip_special_tokens=True).strip(), conf=None, max_pixels=max_pixels,
                        **visual_input(e), **res)

    def op_deplot_table(self, image, prompt, max_new):
        import torch
        from PIL import Image
        t0 = time.perf_counter(); load = 0.0
        if 'chart_table' not in self.small:
            from transformers import Pix2StructForConditionalGeneration, Pix2StructProcessor
            s = self._spec('chart_table'); d = os.path.join(self.data_root, s['local_dir']); self._check('chart_table')
            proc = Pix2StructProcessor.from_pretrained(d)
            mod = Pix2StructForConditionalGeneration.from_pretrained(d, dtype=torch.bfloat16).to('cuda').eval()
            self.small['chart_table'] = (mod, proc); load = 1000.0 * (time.perf_counter() - t0)
        mod, proc = self.small['chart_table']
        x = proc(images=Image.open(image).convert('RGB'), text=prompt, return_tensors='pt').to('cuda')
        x['flattened_patches'] = x['flattened_patches'].to(torch.bfloat16)
        with torch.no_grad():
            out = mod.generate(**x, max_new_tokens=max_new, max_length=None)
        # DePlot's visual budget is its own processor's max_patches (Pix2Struct patches, not Qwen pixels); it is pinned
        # by the hashed preprocessor_config.json of the model files and recorded per call (review v1.1 U1)
        return dict(text=proc.decode(out[0], skip_special_tokens=True), max_patches=int(proc.image_processor.max_patches),
                    load_ms=load, switch=False)

    def op_detect(self, image, labels, threshold=0.3):
        import torch
        from PIL import Image
        t0 = time.perf_counter(); load = 0.0
        if 'detector' not in self.small:
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
            d = os.path.join(self.data_root, self._spec('detector')['local_dir']); self._check('detector')
            self.small['detector'] = (AutoModelForZeroShotObjectDetection.from_pretrained(d).to('cuda').eval(),
                                      AutoProcessor.from_pretrained(d))
            load = 1000.0 * (time.perf_counter() - t0)
        mod, proc = self.small['detector']
        im = Image.open(image).convert('RGB')
        text = '. '.join(lab.lower().strip() for lab in labels) + '.'
        x = proc(images=im, text=text, return_tensors='pt').to('cuda')
        with torch.no_grad():
            out = mod(**x)
        r = proc.post_process_grounded_object_detection(out, x['input_ids'], threshold=threshold, text_threshold=threshold,
                                                       target_sizes=[im.size[::-1]])[0]
        boxes = {lab: [] for lab in labels}
        for sc, box, name in zip(r['scores'].tolist(), r['boxes'].tolist(), r.get('text_labels', r.get('labels', []))):
            for lab in labels:
                if lab.lower().strip() in str(name):
                    boxes[lab].append((float(sc), [float(v) for v in box]))
        return dict(boxes=boxes, image_wh=list(im.size), load_ms=load, switch=False)

    def op_image_geometry(self, image, max_pixels=None):
        """The resized size the helper's processor actually uses (image_grid_thw x patch size 14)."""
        p = self._processor('helper')
        ims = self._images([image], max_pixels)
        x = p.image_processor(images=ims, return_tensors='pt', **image_size_kwargs(p, max_pixels))   # same cap as _enc
        _, gh, gw = [int(v) for v in x['image_grid_thw'][0]]
        return dict(orig_wh=list(ims[0].size), resized_wh=[gw * 14, gh * 14], load_ms=0.0, switch=False)

    def op_timeline_fixture(self, item_id):
        raise RuntimeError('the timeline fixture backend is not available on the real host (never production)')
