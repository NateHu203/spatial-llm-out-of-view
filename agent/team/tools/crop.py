"""D4 predicted-crop tool (owner: YiTong; INSTRUCTIONS_v2 section 2.5). A pure CPU image transform.

Pattern (Visual CoT, NeurIPS 2024): the helper names the region that answers the question; the tool crops that region
from the full-resolution image and enlarges it; the helper then looks at the original and the crop and writes its note.

Coordinates: Qwen2.5-VL outputs boxes in absolute pixels of the image AFTER its processor resized it (smart_resize,
patch 14 x merge 2 = factor 28). The resized size is taken from the processor itself (host op 'image_geometry',
which reads image_grid_thw); tests/test_team_crop.py checks `smart_resize` below against the installed transformers.

Plain: the big model points at a box on its own (resized) view of the photo. We convert that box back to the real
photo, add a margin, cut it out and enlarge it, so the big model can take a closer look before writing its hint.
"""
import math
import os

from ..schema import ToolObservation
from .base import fail

NAME = 'crop'
VERSION = 'crop-v1'
NEEDS_ARGUMENTS = True   # forced arm: arguments come from the helper; invalid ones are a recorded intervention failure (v0.7 R09)
BACKENDS = {'predicted_box': dict(production=True, needs=['helper'])}
MARGIN = 0.20            # expand 20% of the box size on each side
MIN_SIDE = 56            # pixels of the original image
MAX_UPSCALE = 4.0


def smart_resize(height, width, factor=28, min_pixels=56 * 56, max_pixels=14 * 14 * 4 * 1280):
    """Copy of Qwen2-VL/Qwen2.5-VL's resize rule (dimensions divisible by factor, pixel count within bounds)."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError('aspect ratio over 200')
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def to_original_box(bbox, resized_wh, orig_wh):
    """bbox [x1, y1, x2, y2] in resized pixels -> sorted, clamped box in original pixels, or (None, reason)."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None, 'bbox_2d must be four numbers'
    try:
        x1, y1, x2, y2 = (float(v) for v in bbox)
    except (TypeError, ValueError):
        return None, 'bbox_2d must be numeric'
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return None, 'bbox_2d has NaN or infinity'
    x1, x2 = sorted((x1, x2)); y1, y2 = sorted((y1, y2))
    rw, rh = resized_wh; ow, oh = orig_wh
    if x2 <= 0 or y2 <= 0 or x1 >= rw or y1 >= rh:
        return None, 'bbox_2d lies outside the image'
    if x2 - x1 <= 0 or y2 - y1 <= 0:
        return None, 'bbox_2d is empty'
    sx, sy = ow / rw, oh / rh
    return [x1 * sx, y1 * sy, x2 * sx, y2 * sy], ''


def expand_box(box, orig_wh, margin=MARGIN, min_side=MIN_SIDE):
    """Add a margin, enforce a minimum side, clamp to the image; integer pixel box (left, top, right, bottom)."""
    ow, oh = orig_wh
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    x1 -= margin * w; x2 += margin * w; y1 -= margin * h; y2 += margin * h
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = max(x2 - x1, min(min_side, ow)), max(y2 - y1, min(min_side, oh))
    x1, x2 = cx - w / 2, cx + w / 2; y1, y2 = cy - h / 2, cy + h / 2
    if x1 < 0:
        x2 -= x1; x1 = 0
    if y1 < 0:
        y2 -= y1; y1 = 0
    if x2 > ow:
        x1 -= x2 - ow; x2 = ow
    if y2 > oh:
        y1 -= y2 - oh; y2 = oh
    return [int(max(0, math.floor(x1))), int(max(0, math.floor(y1))), int(min(ow, math.ceil(x2))), int(min(oh, math.ceil(y2)))]


def target_size(w, h, max_pixels, max_upscale=MAX_UPSCALE):
    """Enlarge (or shrink) the crop so that it fills the pixel budget, keeping the aspect ratio."""
    s = min(math.sqrt(max_pixels / float(w * h)), max_upscale)
    return max(1, int(w * s)), max(1, int(h * s))


def run(request, inputs, host):
    from PIL import Image
    if len(inputs.media_paths) != 1:
        return fail('invalid', 'crop needs exactly one image', 'predicted_box', VERSION)
    img_path = inputs.media_paths[0]
    geo = host.call('image_geometry', image=img_path, max_pixels=request.budget.get('model_max_pixels'))
    im = Image.open(img_path).convert('RGB')
    box, why = to_original_box((request.arguments or {}).get('bbox_2d'), geo['resized_wh'], im.size)
    if box is None:
        return fail('invalid', why, 'predicted_box', VERSION)
    px = expand_box(box, im.size)
    crop = im.crop(tuple(px))
    tw, th = target_size(crop.width, crop.height, request.budget.get('crop_max_pixels', 802816))
    crop = crop.resize((tw, th), Image.BICUBIC)
    # immutable, content-addressed artifact (v0.7 R07): <item>__<arm tag>__<sha256 of the PNG>.png, never overwritten
    import hashlib
    import io
    buf = io.BytesIO(); crop.save(buf, format='PNG'); png = buf.getvalue()
    digest = hashlib.sha256(png).hexdigest()
    out_dir = request.budget['scratch_dir']
    os.makedirs(out_dir, exist_ok=True)
    safe = lambda s: ''.join(c if c.isalnum() or c in '-_.' else '_' for c in str(s))  # noqa: E731
    out = os.path.join(out_dir, f'{safe(request.item_id)}__{safe(request.budget.get("artifact_tag", "x"))}__{digest[:16]}.png')
    if not os.path.exists(out):
        tmp = f'{out}.tmp-{os.getpid()}'
        with open(tmp, 'wb') as f:
            f.write(png)
        os.replace(tmp, out)
    return ToolObservation(status='ok', evidence=dict(box_original=px, resized_wh=list(geo['resized_wh']),
                                                      crop_path=out, crop_sha256=digest, crop_size=[tw, th]),
                           text='', backend='predicted_box', tool_version=VERSION, production=True)
