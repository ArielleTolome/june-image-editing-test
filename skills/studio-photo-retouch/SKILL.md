---
name: studio-photo-retouch
description: Commercial studio product & jewelry photo retouching for drag-and-drop images. Handles multi-shot focus stacks (ECC alignment + Laplacian pyramid merge), surgical dust/lint removal on paper and metal without smudging reflections, studio rig/strobe removal, and Lab tone/clarity/sharpening matched to professional studio references. Use whenever the user drags and drops product or jewelry photos and asks to retouch, clean up, focus-stack, or match a studio before/after reference.
---

# Studio Photo Retouch (Drag-and-Drop)

Retouch studio product and jewelry photography at full camera resolution (`5300×7900+`, preserving ICC profiles and EXIF metadata) using the deterministic Python/OpenCV pipelines in this repository.

## Workflow When a User Drops Images

### 1. Inspect the Dropped Files
Check dimensions, count, EXIF timestamps, and downscaled previews before choosing a mode:
- **Multiple shots of the same item** (e.g., 3–7 focus-bracketed frames taken seconds apart) → **Focus-Stack + Studio Retouch** (`retouch_cli.py --mode stack` / `retouch_pipeline.py`).
- **Before + After reference pair** (e.g., `3692.jpg` + `3692F.jpg`) → Run `fit.py` / `blobs.py` first to measure the target Lab tone curve, sharpness ratio, and any fill-card mask, then apply to the new batch.
- **Single product photo on neutral/cream studio paper** → **Single-Frame Studio Retouch** (`retouch_cli.py --mode single`).
- **Single product photo on colored/saturated backdrop** (e.g., yellow/pink paper with leather/gold) → Adapt `retouch_30318.py` (Lab+Sobel masking so colored leather/straps stay crisp while backdrop scuffs/dust heal cleanly).
- **Single studio photo with visible rigging** (overhead strobe/snoot, sawhorses, table edge clamps) → Adapt `retouch_24267.py` (degree-3 2D polynomial wall reconstruction + Cholesky-correlated grain + seamless foreground sweep preserving contact shadows).

### 2. Run the Retouching Pipeline
Activate or call the repo's `.venv/bin/python`:

```bash
# Auto-detects stack (>=2 images) vs single (1 image), outputs <stem>F.<ext>
.venv/bin/python -u retouch_cli.py "/path/to/photo_1.jpg" ["/path/to/photo_2.jpg" ...]
```

Output conventions:
- Save the final retouched file alongside the input with `F` appended before the extension (e.g., `B4JR4918_GD_BACK_5261.jpg` → `B4JR4918_GD_BACK_5261F.jpg`).
- Always preserve `icc_profile` and `exif` at `quality=96, subsampling=0`.

### 3. Mandatory 100% Visual Audit
Never deliver an uninspected render. Always open and inspect the generated before/after verification crops (`work/cli_verify/verify_full.jpg` and `work/cli_verify/verify_100pct.jpg`, plus custom 100% crops of shadow loops, metallic reflections, and edges):
- **Dust & lint**: Confirm paper, shadow loops, and smooth metal surfaces are clean with zero `INPAINT_TELEA` edge rings.
- **Contact shadows**: Confirm shadows directly under the product were not smudged by median background fills.
- **Metallic reflections & leather grain**: Confirm brushed-metal streaks and pebbled textures remain sharp and un-smudged.
- **Focus stack seams**: Confirm zero halos or ghosting where sharp front and back planes meet.

### 4. Optional: Product Showcase Video
If the user asks to turn a retouched still into a vertical product-showcase reel (`9:16`), use HyperFrames (`work/hf_30318/index.html` pattern): macro texture hook → whip-glide across key details at native sensor resolution (`>= 1:1` pixels) → pull-back hero reveal.
