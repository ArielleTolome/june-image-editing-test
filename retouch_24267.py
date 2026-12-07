"""Retouch 5AC78047_DN_FRONT_24267 1.jpg to commercial studio quality."""
import os
import cv2
import numpy as np
from PIL import Image

SRC = "/Users/arieltolome/Downloads/5AC78047_DN_FRONT_24267 1.jpg"
DST = "/Users/arieltolome/Downloads/5AC78047_DN_FRONT_24267 1F.jpg"
VERIFY_DIR = "/Users/arieltolome/orca/projects/june-image-editing-test/work/batch2"
os.makedirs(VERIFY_DIR, exist_ok=True)


def fit_poly2d(xs, ys, vals, deg=3):
    """Fit 2D polynomial of degree `deg` on normalized coordinates."""
    cols = []
    for i in range(deg + 1):
        for j in range(deg + 1 - i):
            cols.append((xs ** i) * (ys ** j))
    A = np.column_stack(cols)
    coef, _, _, _ = np.linalg.lstsq(A, vals, rcond=None)
    return coef


def eval_poly2d(xs, ys, coef, deg=3):
    """Evaluate 2D polynomial on normalized coordinates."""
    out = np.zeros_like(xs, dtype=np.float64)
    idx = 0
    for i in range(deg + 1):
        for j in range(deg + 1 - i):
            out += coef[idx] * (xs ** i) * (ys ** j)
            idx += 1
    return out


def synth_matched_grain(shape_hw, ref_patch, rng):
    """Synthesize spatially correlated RGB grain matching a clean reference patch."""
    h, w = shape_hw
    ref = ref_patch.astype(np.float32)
    ref_resid = ref - cv2.GaussianBlur(ref, (0, 0), 5.0)
    cov = np.cov(ref_resid.reshape(-1, 3).T)
    L = np.linalg.cholesky(cov + np.eye(3) * 1e-6)

    # Generate correlated white noise, apply slight sensor-demosaic blur, rescale to match std
    raw = rng.standard_normal((h, w, 3), dtype=np.float32)
    corr = raw @ L.T
    blurred = cv2.GaussianBlur(corr, (0, 0), 0.55)
    # Rescale per channel to match reference residual std
    ref_std = ref_resid.std(axis=(0, 1))
    cur_std = blurred.std(axis=(0, 1)) + 1e-6
    return blurred * (ref_std / cur_std)


def remove_top_light(img, rng):
    """Remove overhead studio light fixture using 2D poly fit + matched wall grain."""
    H, W, _ = img.shape
    band_h = 2800
    band = img[:band_h].astype(np.float64)

    # Initial coarse mask excluding the fixture area
    coarse_clean = np.ones((band_h, W), dtype=bool)
    coarse_clean[:1750, 1300:4000] = False

    # Subsample clean pixels for fast initial fit
    step = 8
    ys_grid, xs_grid = np.mgrid[0:band_h:step, 0:W:step]
    mask_sub = coarse_clean[0:band_h:step, 0:W:step]
    xn = (xs_grid[mask_sub] / W) * 2.0 - 1.0
    yn = (ys_grid[mask_sub] / band_h) * 2.0 - 1.0

    coefs = []
    for c in range(3):
        coefs.append(fit_poly2d(xn, yn, band[0:band_h:step, 0:W:step, c][mask_sub], deg=3))

    # Evaluate initial poly over the top 1900 rows to refine fixture mask
    ey, ex = np.mgrid[0:1900, 0:W]
    exn = (ex / W) * 2.0 - 1.0
    eyn = (ey / band_h) * 2.0 - 1.0
    pred_init = np.stack([eval_poly2d(exn, eyn, coefs[c], deg=3) for c in range(3)], axis=-1)

    diff = np.linalg.norm(band[:1900] - pred_init, axis=-1)
    # Fixture pixels differ significantly from the smooth wall polynomial
    fixture_mask = np.zeros((band_h, W), dtype=np.uint8)
    fixture_mask[:1850, 1200:4100] = (diff[:1850, 1200:4100] > 10.0).astype(np.uint8) * 255
    # Keep only main connected component(s) > 500 px
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(fixture_mask)
    clean_mask = np.zeros_like(fixture_mask)
    for lbl in range(1, num_lbl):
        if stats[lbl, cv2.CC_STAT_AREA] > 500:
            clean_mask[labels == lbl] = 255

    # Dilate mask slightly to cover soft out-of-focus edge halo
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (65, 65))
    dilated = cv2.dilate(clean_mask, kernel)
    # Also ensure top edge of fixture area is covered
    dilated[:80, 1300:3950] = 255

    # Refit poly using all non-masked pixels in band_h
    valid = (dilated == 0)
    mask_sub2 = valid[0:band_h:step, 0:W:step]
    xn2 = (xs_grid[mask_sub2] / W) * 2.0 - 1.0
    yn2 = (ys_grid[mask_sub2] / band_h) * 2.0 - 1.0
    coefs2 = [fit_poly2d(xn2, yn2, band[0:band_h:step, 0:W:step, c][mask_sub2], deg=3) for c in range(3)]

    # Evaluate final poly in bounding box of dilated mask
    ys_m, xs_m = np.where(dilated > 0)
    y0, y1 = 0, min(band_h, ys_m.max() + 80)
    x0, x1 = max(0, xs_m.min() - 80), min(W, xs_m.max() + 80)

    ry, rx = np.mgrid[y0:y1, x0:x1]
    rxn = (rx / W) * 2.0 - 1.0
    ryn = (ry / band_h) * 2.0 - 1.0
    wall_fill = np.stack([eval_poly2d(rxn, ryn, coefs2[c], deg=3) for c in range(3)], axis=-1)

    # Add matched wall grain from clean left/right wall patches
    ref_patch = img[200:1400, 200:1000]
    grain = synth_matched_grain((y1 - y0, x1 - x0), ref_patch, rng)
    wall_fill = np.clip(wall_fill + grain, 0, 255)

    # Smooth feather alpha
    alpha = cv2.GaussianBlur(dilated[y0:y1, x0:x1].astype(np.float32) / 255.0, (0, 0), 28.0)
    alpha = np.clip(alpha * 1.15, 0.0, 1.0)[..., None]

    out = img.copy().astype(np.float32)
    out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1.0 - alpha) + wall_fill.astype(np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def remove_bottom_and_left_artifact(img, rng):
    """Remove far-left table artifact and extend clean white tabletop over sawhorses."""
    H, W, _ = img.shape
    out = img.copy().astype(np.float32)

    # 1. Remove far-left table artifact (x=0..45, y=6190..6320)
    ly0, ly1, lx0, lx1 = 6120, 6370, 0, 180
    clean_tbl = img[ly0:ly1, 70:320].astype(np.float64)
    cy, cx = np.mgrid[0:clean_tbl.shape[0], 70:320]
    cxn = cx / 320.0
    cyn = cy / float(clean_tbl.shape[0])
    l_coefs = [fit_poly2d(cxn.ravel(), cyn.ravel(), clean_tbl[:, :, c].ravel(), deg=1) for c in range(3)]

    fy, fx = np.mgrid[0:(ly1 - ly0), 0:lx1]
    fxn = fx / 320.0
    fyn = fy / float(ly1 - ly0)
    left_fill = np.stack([eval_poly2d(fxn, fyn, l_coefs[c], deg=1) for c in range(3)], axis=-1)
    left_grain = synth_matched_grain((ly1 - ly0, lx1), img[5900:6150, 200:600], rng)
    left_fill = np.clip(left_fill + left_grain, 0, 255).astype(np.float32)

    l_mask = np.zeros((ly1 - ly0, lx1), dtype=np.float32)
    l_mask[60:210, :58] = 1.0
    l_alpha = cv2.GaussianBlur(l_mask, (0, 0), 10.0)[..., None]
    out[ly0:ly1, lx0:lx1] = out[ly0:ly1, lx0:lx1] * (1.0 - l_alpha) + left_fill * l_alpha

    # 2. Extend clean white tabletop smoothly from y=6450..7880
    # Sample clean white tabletop band y=6378..6490 across entire width
    sy0, sy1 = 6378, 6488
    step = 4
    ys_s, xs_s = np.mgrid[sy0:sy1:step, 0:W:step]
    xn_s = (xs_s / W) * 2.0 - 1.0
    yn_s = (ys_s - sy0) / float(H - sy0)

    # Fit degree-2 in x, degree-1 in y (using only x terms + linear y) on the clean strip
    # We'll fit deg=2 in (x, y) but clamp/dampen y curvature so it extrapolates smoothly
    t_coefs = []
    for c in range(3):
        # Design matrix: 1, x, x^2, y (linear in y, quadratic in x for natural vignette)
        A = np.column_stack([
            np.ones(xn_s.size),
            xn_s.ravel(),
            (xn_s.ravel() ** 2),
            yn_s.ravel(),
        ])
        vals = out[sy0:sy1:step, 0:W:step, c].ravel()
        coef, _, _, _ = np.linalg.lstsq(A, vals, rcond=None)
        t_coefs.append(coef)

    by0 = 6440
    by, bx = np.mgrid[by0:H, 0:W]
    bxn = (bx / W) * 2.0 - 1.0
    byn = (by - sy0) / float(H - sy0)

    # Gentle natural foreground falloff toward bottom edge (~ -8 levels at y=7880)
    falloff = -7.0 * (np.clip((by - 6480) / float(H - 6480), 0.0, 1.0) ** 1.3)

    bot_fill = np.zeros((H - by0, W, 3), dtype=np.float32)
    for c in range(3):
        coef = t_coefs[c]
        # Dampen y slope slightly so extrapolation stays clean and bright
        y_slope = np.clip(coef[3], -12.0, 4.0)
        surf = coef[0] + coef[1] * bxn + coef[2] * (bxn ** 2) + y_slope * byn + falloff
        bot_fill[:, :, c] = surf

    # Add matched tabletop grain
    t_grain = synth_matched_grain((H - by0, W), img[6380:6485, 400:1200], rng)
    bot_fill = np.clip(bot_fill + t_grain, 0, 255)

    # Smooth feather transition at y=6440..6485 (well below pouch shadow at y=6370, above foamcore at y=6507)
    b_alpha = np.clip((by - 6445) / 38.0, 0.0, 1.0).astype(np.float32)[..., None]
    out[by0:H, :] = out[by0:H, :] * (1.0 - b_alpha) + bot_fill * b_alpha

    return np.clip(out, 0, 255).astype(np.uint8)


def remove_dust_and_lint(img):
    """Remove isolated dust/lint specks on wall and white tabletop without touching pouch."""
    H, W, _ = img.shape
    out = img.copy()

    # Protect pouch + contact shadow region (generous bounding box around pouch)
    # Pouch is roughly x=1260..4200, y=3350..6375
    protect = np.zeros((H, W), dtype=bool)
    protect[3340:6380, 1250:4220] = True

    # Detect small specks using median filter difference
    gray = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)
    med = cv2.medianBlur(gray, 15)
    diff = np.abs(gray.astype(np.float32) - med.astype(np.float32))

    # Threshold: real dust/lint specks stand out > 24 gray levels (~6.5x grain std) from 15x15 median
    speck_mask = ((diff > 24.0) & (~protect)).astype(np.uint8) * 255
    # Keep only small specks (area 4..150 px) so we never touch the table horizon line or grain
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(speck_mask)
    final_specks = np.zeros_like(speck_mask)
    count = 0
    for lbl in range(1, num_lbl):
        area = stats[lbl, cv2.CC_STAT_AREA]
        w_s = stats[lbl, cv2.CC_STAT_WIDTH]
        h_s = stats[lbl, cv2.CC_STAT_HEIGHT]
        if 4 <= area <= 150 and max(w_s, h_s) <= 25:
            final_specks[labels == lbl] = 255
            count += 1

    if count > 0:
        final_specks = cv2.dilate(final_specks, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        out = cv2.inpaint(out, final_specks, 5, cv2.INPAINT_TELEA)
    print(f"Dust/lint specks removed: {count}")
    return out


def build_pouch_mask(img):
    """Build soft mask of the blue-and-cream terry pouch + zipper pull."""
    H, W, _ = img.shape
    roi_y0, roi_y1 = 3350, 6365
    roi_x0, roi_x1 = 1250, 4220
    roi = img[roi_y0:roi_y1, roi_x0:roi_x1]

    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    # Blue stripes have higher saturation; pouch edges also have high local texture variance
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    tex = cv2.GaussianBlur(lap, (0, 0), 8.0)

    # Combine saturation, texture, and darkness vs white table
    sat = hsv[:, :, 1].astype(np.float32)
    pouch_score = (sat > 24) | (tex > 4.2) | (gray < 185)
    mask_roi = pouch_score.astype(np.uint8) * 255

    # Morphological close to fill cream stripes inside pouch
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (55, 55))
    mask_roi = cv2.morphologyEx(mask_roi, cv2.MORPH_CLOSE, k_close)
    # Keep largest connected component
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask_roi)
    if num_lbl > 1:
        best = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask_roi = (labels == best).astype(np.uint8) * 255
    # Fill holes
    contours, _ = cv2.findContours(mask_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(mask_roi, contours, -1, 255, thickness=cv2.FILLED)

    # Erode slightly so sharpening doesn't halo the outer edge against wall/table
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask_roi = cv2.erode(mask_roi, k_erode)

    full_mask = np.zeros((H, W), dtype=np.float32)
    full_mask[roi_y0:roi_y1, roi_x0:roi_x1] = mask_roi.astype(np.float32) / 255.0
    full_mask = cv2.GaussianBlur(full_mask, (0, 0), 6.0)
    return full_mask


def apply_commercial_polish(img, pouch_mask):
    """Apply clean commercial exposure, white-table/cream-wall balance, and pouch clarity/sharpen."""
    f = img.astype(np.float32) / 255.0

    # 1. Gentle global commercial tone & exposure balance
    # Slight S-curve + subtle highlight/exposure lift (+0.025) for crisp commercial look
    f = np.clip(f * 1.025 + 0.005, 0.0, 1.0)
    # Subtle S-curve in luminance
    lum = 0.2126 * f[:, :, 0] + 0.7152 * f[:, :, 1] + 0.0722 * f[:, :, 2]
    s_lum = lum - 0.018 * np.sin(2.0 * np.pi * lum)
    ratio = np.where(lum > 1e-4, s_lum / (lum + 1e-6), 1.0)[..., None]
    f = np.clip(f * ratio, 0.0, 1.0)

    # 2. Pouch-only subtle clarity (micro-contrast) + finishing sharpen + gentle color richness
    pm = pouch_mask[..., None]
    # Micro-contrast: unsharp mask radius=22, amount=0.14
    blur_mc = cv2.GaussianBlur(f, (0, 0), 22.0)
    mc = np.clip(f + 0.14 * (f - blur_mc), 0.0, 1.0)

    # Finishing sharpen: unsharp mask radius=1.4, amount=0.22
    blur_sh = cv2.GaussianBlur(mc, (0, 0), 1.4)
    sh = np.clip(mc + 0.22 * (mc - blur_sh), 0.0, 1.0)

    # Gentle vibrance boost (+8% saturation) on pouch only
    hsv = cv2.cvtColor((sh * 255.0).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.08, 0, 255)
    sh_rich = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0

    out = f * (1.0 - pm) + sh_rich * pm
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def save_side_by_side(before, after, path, max_dim=1400):
    """Save before | after comparison image."""
    h, w, _ = before.shape
    gap = np.full((h, 12, 3), 240, dtype=np.uint8)
    comb = np.hstack([before, gap, after])
    pil = Image.fromarray(comb)
    pil.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    pil.save(path, quality=92)


def main():
    rng = np.random.default_rng(42)
    pil_src = Image.open(SRC)
    icc = pil_src.info.get("icc_profile")
    exif = pil_src.info.get("exif")
    orig = np.array(pil_src)

    print("1/4 Removing overhead studio light...")
    step1 = remove_top_light(orig, rng)

    print("2/4 Removing bottom sawhorses & left table artifact...")
    step2 = remove_bottom_and_left_artifact(step1, rng)

    print("3/4 Removing dust & lint...")
    step3 = remove_dust_and_lint(step2)

    print("4/4 Applying commercial studio polish...")
    pouch_mask = build_pouch_mask(step3)
    final = apply_commercial_polish(step3, pouch_mask)

    # Save final output with preserved ICC & EXIF
    save_kwargs = {"quality": 96, "subsampling": 0}
    if icc:
        save_kwargs["icc_profile"] = icc
    if exif:
        save_kwargs["exif"] = exif
    Image.fromarray(final).save(DST, **save_kwargs)
    print(f"Saved final image to {DST} ({os.path.getsize(DST) / (1024*1024):.2f} MB)")

    # Save verification crops
    save_side_by_side(orig, final, f"{VERIFY_DIR}/verify_24267_full.jpg", max_dim=1600)
    save_side_by_side(orig[:2000, :], final[:2000, :], f"{VERIFY_DIR}/verify_24267_top.jpg", max_dim=1600)
    save_side_by_side(orig[5400:, :], final[5400:, :], f"{VERIFY_DIR}/verify_24267_bottom.jpg", max_dim=1600)

    # 100% crop of pouch + zipper (no downscale)
    py0, py1, px0, px1 = 4200, 5600, 1200, 2600
    comb_100 = np.hstack([orig[py0:py1, px0:px1], np.full((py1 - py0, 12, 3), 240, dtype=np.uint8), final[py0:py1, px0:px1]])
    Image.fromarray(comb_100).save(f"{VERIFY_DIR}/verify_24267_pouch.jpg", quality=94)
    print("Saved verification crops.")


if __name__ == "__main__":
    main()
