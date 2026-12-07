# Retouch reverse-engineering: B4JB0226_GD_FRONT_3692 -> 3692F

## What the folder contains
| Files | Role |
|---|---|
| `B4JB0226_GD_FRONT_3692.jpg` / `3692F.jpg` | the only before/after pair (F = final) |
| `3693`–`3697` (front) | unretouched, no finals |
| `B4JR4918_GD_BACK_5261`–`5265` | the five new back shots to retouch |

Only one pair exists, so the recipe is a single-sample estimate. 3693–3697 were used only to check the
shoot is consistent (bg L 87.0–87.3 for 3692–3696; 3697 is brighter at 89.1).

## Measured edit (3692 -> 3692F, ECC-aligned, Lab, medians)
| Region | Measured change |
|---|---|
| Paper background | L −0.72 uniform, plus a vertical ramp (top −0.49 -> bottom −0.98); a −0.06, b +0.15. Lands on Lab (86.85, −0.19, 4.67) |
| Dust | dark specks in the paper removed (e.g. (70,57), (769,825), (44,777), (563,796) @1400px; local min L 76–80 -> ~83). No texture smoothing: bg grain std unchanged (0.77 -> 0.87) |
| Gold ring | midtones about −0.6 L beyond the global shift (shadows/highlights follow the global −0.75); b −0.6 in darks to +0.2 in highlights; micro-contrast +16 % (Laplacian std 52 -> 60) |
| Cast shadow | follows the background shift (−0.85 L median); no hue change |
| Geometry | ~+0.4 % scale about the centre (≈ 3 px at 1400 px): a re-crop. Not replicated |
| Clipping | none introduced |

Not detectable from one pair: ring-surface dust removal (edge mismatch from the scale change swamps it), whether the
bg target is absolute or relative.

## Implementation
`retouch.py` (+ `seg.py`) applies the recipe at any resolution (sizes are relative to 1400 px):
1. segment ring / shadow / paper from a smooth background model;
2. heal paper specks (DoG detector, robust-sigma threshold, Telea inpaint + re-grain);
3. shift bg to the target Lab with the gradient; ring midtone curve + chroma; ring unsharp;
4. save JPEG q98, 4:4:4, ICC + EXIF preserved.

Validation (`validate.py`, recipe run on 3692 vs the retoucher's 3692F, median |ΔL|):
| Region | before | after recipe |
|---|---|---|
| bg | 0.74 | 0.12 |
| shadow | 0.98 | 0.27 |
| ring | 1.07 | 0.63 |
Ring Laplacian std: orig 52.0, recipe 60.3, retoucher 60.2. Specks healed: 4 of the 6 the retoucher removed (the two shallowest were missed).

## Back shots
Run: `.venv/bin/python retouch.py SRC out/<stem>F.jpg` (per-image overrides in `params/<stem>.json`); QA: `qa.py`.
Output: `out/B4JR4918_GD_BACK_526{1..5}F.jpg`.

## Caveats
- I cannot view images in this environment; all checks are numeric. Eyeball the outputs before delivery.
- Backs were pulled to the same absolute bg target as 3692F: -2.1 L from their source (88.9 -> 86.85). If the retoucher only applies a relative -0.7 L, set `bg_target` per image or `bg_cap` to (0.72,…).
- The ring tone curve is calibrated on the darker front ring (mean L 53); the paler back ring is mostly unaffected by the midtone bell.
