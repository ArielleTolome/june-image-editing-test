# Studio Product & Jewelry Retouching Pipeline

Automated, deterministic Python/OpenCV pipelines for commercial studio product & jewelry retouching — reverse-engineered from real before/after studio reference stacks and applied to new product photography at full camera resolution (`5300×7900+`, preserving ICC profiles and EXIF metadata).

---

## Reverse-Engineered Studio Workflow (`B4JB0226_GD_FRONT_3692`–`3697` → `3692F`)

Analyzing the `B4JB0226` reference stack (`3692`–`3697`) against the final retouched `3692F` revealed four distinct stages:

1. **Focus-Bracketed Stack (`3692`–`3696`)**:
   - Five shots stepping focus from the front toggle/chain (`3692`) up to the top baguette crystals (`3696`), with monotonic `~0.10–0.15%` magnification focus breathing per frame.
2. **Reflector / Fill-Card Blend (`3697`)**:
   - A dedicated brighter fill-card shot masked onto the crystal facets in `3692F` for crisp white specular reflections.
3. **Dust & Blemish Cleanup**:
   - Isolated dust/lint specks healed on both the studio paper backdrop and metallic surfaces without blurring paper grain or brushed-metal reflection streaks.
4. **Studio Color, Tone & Finishing Sharpening**:
   - Subtle Lab luminance curve (`L` `-0.7` to `-1.2` in midtones/background for richer contrast), warm gold chroma lift, subject micro-contrast/clarity, and `~1.04×` finishing luminance sharpening.

---

## Pipelines

### 1. Multi-Frame Focus-Stack + Jewelry Retouch (`retouch_pipeline.py`)
Applied to **`B4JR4918_GD_BACK_5261`–`5265`** → **`B4JR4918_GD_BACK_5261F.jpg`** (`5458×5458` RGB):
- **Sub-pixel alignment**: `MOTION_AFFINE` ECC on the subject bounding box (`cc = 0.993–0.9995`), compensating for `+0.15%/step` focus breathing.
- **7-level Laplacian pyramid focus merge**: Combines sharp front butterfly wings (`5261`–`5262`) with sharp rear stem/clasp (`5264`–`5265`) inside the subject+shadow mask while preserving `5261` paper grain on the background.
- **Surgical dust healing**:
  - `flat_paper` outlier detection (`|gray - med_bg| > 0.035`, gradient guard `< 0.012`, `161×161` earring margin) with feathered `0.25×` median fill cleans paper and cast-shadow dust while preserving contact shadows.
  - Isolated bright lint on dark gold bands and dark pinpricks on bright gold healed via small-ROI `INPAINT_TELEA` without smudging reflection streaks.
- **Studio polish**: `3692F`-matched Lab tone curve, gold warmth, clarity (`sigma=35`), and finishing sharpen (`sigma=2.2`).

### 2. Leather Charms & Gold Hardware (`retouch_30318.py`)
Applied to **`6AK58009_YE_BACK_30318 2.jpg`** → **`6AK58009_YE_BACK_30318 2F.jpg`** (`5312×7964` RGB):
- Separates leather charms, straps, clasps, and coiled gold wire from the yellow backdrop using Lab thresholds + `0.5×` Sobel edge components.
- Heals `555` yellow backdrop dust/scuff outliers and `168` isolated metallic hardware specks while keeping pebbled leather grain intact.
- Evens minor backdrop falloff, warms the yellow paper (`+1.4 b`), boosts leather grain clarity (`sigma=28`) and charm saturation, lifts gold hardware luster, and applies halo-free luminance sharpening.

### 3. Studio Rig Removal & Soft-Goods Polish (`retouch_24267.py`)
Applied to **`5AC78047_DN_FRONT_24267 1.jpg`** → **`5AC78047_DN_FRONT_24267 1F.jpg`** (`5256×7880` RGB):
- **Overhead studio strobe removal**: Fits an iterative degree-3 2D polynomial surface to the surrounding studio wall + Cholesky-correlated matched wall grain.
- **Sawhorse & table-edge cleanup**: Removes sawhorses, underside blocks, and left-edge table artifacts, extending a seamless white foreground sweep while preserving the pouch's natural contact shadow.
- **Pouch polish**: Balanced exposure/tone curve plus pouch-masked micro-contrast (`radius=22`), vibrance (`+8%`), and finishing sharpening (`radius=1.4`) on the terry-cloth texture and gold zipper pull.

---

## Setup & Usage

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Run any pipeline:
```bash
# Drag-and-drop unified CLI (auto-detects focus stack vs single shot)
.venv/bin/python -u retouch_cli.py "/path/to/photo_1.jpg" ["/path/to/photo_2.jpg" ...]

# Or run specific batch scripts directly
.venv/bin/python -u retouch_pipeline.py
.venv/bin/python -u retouch_30318.py
.venv/bin/python -u retouch_24267.py
```

---

## OpenBot Drag-and-Drop Skill

This repo ships an OpenBot-compatible skill at [`skills/studio-photo-retouch/SKILL.md`](skills/studio-photo-retouch/SKILL.md). See [`INSTALL_OPENBOT.md`](INSTALL_OPENBOT.md) for full setup instructions (clone, `.venv`, symlink to `~/.agents/skills/studio-photo-retouch`).

---

## Repository Contents

| File | Purpose |
| :--- | :--- |
| `retouch_cli.py` | Unified drag-and-drop CLI (`auto`, `stack`, `single`) with verification crop output |
| `skills/studio-photo-retouch/SKILL.md` | OpenBot skill definition for drag-and-drop product/jewelry retouching |
| `INSTALL_OPENBOT.md` | Step-by-step OpenBot installation & verification guide |
| `retouch_pipeline.py` | Full-res focus-stacking + surgical dust + `3692F`-matched studio retouching |
| `retouch_30318.py` | Leather charms & gold hardware retouching on yellow backdrop |
| `retouch_24267.py` | Overhead strobe & sawhorse removal + terry-cloth pouch polish |
| `fit.py`, `blobs.py`, `seg.py`, `analyze*.py` | Reference reverse-engineering & diagnostic scripts for `3692`–`3697` vs `3692F` |
| `analyze_back.py` | Alignment, focus-plane, and dust diagnostics for `5261`–`5265` |
| `qa.py`, `validate.py`, `sbs.py` | Quality assurance & side-by-side comparison helpers |

Full-resolution retouched outputs (`*F.jpg`) and 100% before/after verification crops are attached to the [GitHub Releases](../../releases) page.
