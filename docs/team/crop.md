# D4 crop tool: contract

Owner: YiTong (domain D4). Code: `agent/team/tools/crop.py`; tests: `tests/test_team_crop.py`.

**Status in `team-v1`: not released.** The D4 data exporter exists (`prepare_team_data d4`: Visual CoT GQA questions
whose answer box covers < 5% of the image, one per image, full-resolution images, the gold box in the labels only).
The `inspect-crops` overlay check is unavailable, and no D4 smoke has run yet. This page fixes the contract the code
already implements.

## What the tool does

**Plain version.** The 7B points at the part of the photo that answers the question. The tool turns that box back
into the coordinates of the real photo, adds a margin, cuts it out and enlarges it. The 7B then looks at both the whole
photo and the close-up before writing its note. If the box is nonsense (empty, outside the photo, not numbers), the
tool reports "invalid", and the 7B writes its ordinary note instead, the arm's one backup step.

**Technical version.**

| Step | Specification |
|---|---|
| Box request | the 7B returns JSON `{"bbox_2d": [x1, y1, x2, y2]}` (`NEEDS_ARGUMENTS = True`) |
| Coordinate frame | Qwen2.5-VL returns absolute pixels of its **internally resized** image (`smart_resize`, factor 28). The resized size is read from the processor's own output (`image_grid_thw × 14`, host op `image_geometry`), under the same pixel cap as the model calls. `tests/test_team_crop.py` checks the copy of `smart_resize` against the installed transformers. Mapping back: `scale = original / resized` per axis |
| Validation | sort so x1 ≤ x2 and y1 ≤ y2; NaN, empty or wholly outside the image → `invalid` |
| Geometry | expand 20% per side; minimum side 56 px of the original; clamp to the image; crop from the original full-resolution image; upscale at most 4× with PIL bicubic, within `crop_max_pixels` = 802,816 |
| Second look | the 7B sees **original + crop** (Visual CoT's pattern) and writes the ≤ 48-token note |
| Evidence | the crop file and its SHA-256 are recorded per arm; the note stage refuses a crop file that changed |
| Cost | the crop is a CPU transform; both 7B calls are charged to the helper |
| Oracle | `crop_gold` (Visual CoT gold box) is central-only, `evidence: oracle`, and never eligible for claims |

Before D4's tool is released: a D4 bundle, `inspect-crops --n 20` (predicted and gold boxes drawn for a visual check),
a candidate smoke, and a readiness entry in the release descriptor.
