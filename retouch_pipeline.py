import os
import glob
import cv2
import numpy as np
from PIL import Image


def load_full(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img.astype(np.float32) / 255.0


def find_subject_bbox(img: np.ndarray, pad: int = 250) -> tuple[int, int, int, int]:
    h, w = img.shape[:2]
    small = cv2.resize(img, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    fg = (hsv[..., 1] > 0.15) | (gray < 0.72)
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    ys, xs = np.where(fg > 0)
    if len(xs) == 0:
        return 0, 0, w, h
    x0 = max(0, int(xs.min() * 4) - pad)
    y0 = max(0, int(ys.min() * 4) - pad)
    x1 = min(w, int(xs.max() * 4) + pad)
    y1 = min(h, int(ys.max() * 4) + pad)
    return x0, y0, x1, y1


def align_stack_to_base(imgs: list[np.ndarray], bbox: tuple[int, int, int, int]) -> list[np.ndarray]:
    x0, y0, x1, y1 = bbox
    h, w = imgs[0].shape[:2]
    scale = 0.25
    ref_crop = imgs[0][y0:y1, x0:x1]
    cw, ch = int((x1 - x0) * scale), int((y1 - y0) * scale)
    ref_s = cv2.GaussianBlur(
        cv2.cvtColor(cv2.resize(ref_crop, (cw, ch), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY),
        (0, 0), 1.5
    )

    aligned = [imgs[0]]
    o = np.array([x0, y0], dtype=np.float64)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6)

    for idx, im in enumerate(imgs[1:], start=1):
        src_crop = im[y0:y1, x0:x1]
        src_s = cv2.GaussianBlur(
            cv2.cvtColor(cv2.resize(src_crop, (cw, ch), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY),
            (0, 0), 1.5
        )
        warp_s = np.eye(2, 3, dtype=np.float32)
        cc, warp_s = cv2.findTransformECC(ref_s, src_s, warp_s, cv2.MOTION_AFFINE, criteria, None, 5)
        A = warp_s[:, :2].astype(np.float64)
        t_full = warp_s[:, 2].astype(np.float64) / scale
        t_adj = t_full + o - A @ o
        warp_full = np.hstack([A, t_adj[:, None]]).astype(np.float32)
        im_al = cv2.warpAffine(
            im, warp_full, (w, h),
            flags=cv2.INTER_CUBIC + cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE
        )
        aligned.append(im_al)
        print(f"  Aligned frame {idx}: cc={cc:.5f} scale=({A[0,0]:.5f},{A[1,1]:.5f}) t=({t_adj[0]:.2f},{t_adj[1]:.2f})")
    return aligned


def build_lap_pyr(img: np.ndarray, levels: int) -> list[np.ndarray]:
    gp = [img]
    for _ in range(levels):
        gp.append(cv2.pyrDown(gp[-1]))
    lp = []
    for i in range(levels):
        up = cv2.pyrUp(gp[i + 1], dstsize=(gp[i].shape[1], gp[i].shape[0]))
        lp.append(gp[i] - up)
    lp.append(gp[-1])
    return lp


def build_gauss_pyr(mask: np.ndarray, levels: int) -> list[np.ndarray]:
    gp = [mask]
    for _ in range(levels):
        gp.append(cv2.pyrDown(gp[-1]))
    return gp


def focus_stack_pyramid(aligned: list[np.ndarray], subject_mask: np.ndarray, levels: int = 7) -> np.ndarray:
    n = len(aligned)
    energies = []
    for im in aligned:
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        lap3 = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
        lap5 = cv2.Laplacian(cv2.GaussianBlur(g, (0, 0), 1.5), cv2.CV_32F, ksize=3)
        e = cv2.GaussianBlur(lap3 * lap3 + 0.5 * lap5 * lap5, (0, 0), 8.0)
        energies.append(e)
    energies = np.stack(energies, axis=0)

    # Smooth argmax weights inside subject_mask; outside subject_mask use frame 0
    best = np.argmax(energies, axis=0)
    raw_weights = []
    for i in range(n):
        w_i = (best == i).astype(np.float32)
        if i == 0:
            w_i = np.where(subject_mask > 0.5, w_i, 1.0)
        else:
            w_i = np.where(subject_mask > 0.5, w_i, 0.0)
        w_i = cv2.GaussianBlur(w_i, (0, 0), 6.0)
        raw_weights.append(w_i)
    w_sum = np.sum(raw_weights, axis=0) + 1e-8
    weights = [w_i / w_sum for w_i in raw_weights]

    lps = [build_lap_pyr(im, levels) for im in aligned]
    gps = [build_gauss_pyr(w_i, levels) for w_i in weights]

    blended_pyr = []
    for lvl in range(levels + 1):
        acc = np.zeros_like(lps[0][lvl])
        ws = np.zeros(lps[0][lvl].shape[:2], dtype=np.float32) + 1e-8
        for i in range(n):
            w_lvl = gps[i][lvl]
            acc += lps[i][lvl] * w_lvl[..., None]
            ws += w_lvl
        blended_pyr.append(acc / ws[..., None])

    merged = blended_pyr[-1]
    for lvl in range(levels - 1, -1, -1):
        merged = cv2.pyrUp(merged, dstsize=(blended_pyr[lvl].shape[1], blended_pyr[lvl].shape[0])) + blended_pyr[lvl]
    return np.clip(merged, 0.0, 1.0)


def make_masks(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (subject_mask_bool, shadow_or_subject_bool, bg_mask_bool) at full res."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    subj = (hsv[..., 1] > 0.14) | (gray < 0.70)
    subj = cv2.morphologyEx(subj.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)) > 0
    # Include cast shadow around subject for focus/bg separation
    shadow_subj = subj | (gray < 0.80)
    shadow_subj = cv2.dilate(shadow_subj.astype(np.uint8), np.ones((45, 45), np.uint8)) > 0
    bg = ~shadow_subj
    return subj, shadow_subj, bg


def heal_dust_spots(img: np.ndarray, subj: np.ndarray, bg: np.ndarray) -> np.ndarray:
    u8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1. Paper dust specks across ALL non-jewelry pixels (including inside/around cast shadow)
    H, W = gray.shape
    non_jewel = ~cv2.dilate(subj.astype(np.uint8), np.ones((161, 161), np.uint8)).astype(bool)
    gray_h = cv2.resize((gray * 255).astype(np.uint8), (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    med_bg_h = cv2.medianBlur(gray_h, 7).astype(np.float32) / 255.0
    med_bg = cv2.resize(med_bg_h, (W, H), interpolation=cv2.INTER_LINEAR)
    # Exclude steep shadow edges (like the contact shadow right under the foot)
    gx_bg = cv2.Sobel(med_bg, cv2.CV_32F, 1, 0, ksize=3)
    gy_bg = cv2.Sobel(med_bg, cv2.CV_32F, 0, 1, ksize=3)
    flat_paper = non_jewel & (np.hypot(gx_bg, gy_bg) < 0.012)
    bg_outliers = (np.abs(gray - med_bg) > 0.035) & flat_paper
    n_bg, lab_bg, st_bg, _ = cv2.connectedComponentsWithStats(bg_outliers.astype(np.uint8))
    areas = st_bg[:, cv2.CC_STAT_AREA]
    valid_bg = (areas >= 4) & (areas <= 1200)
    valid_bg[0] = False
    bg_count = int(valid_bg.sum())
    bg_heal = (valid_bg[lab_bg]).astype(np.uint8) * 255
    # Vectorized feathered 3-channel median fill (fast, preserves shadow gradient, zero edge halos)
    if bg_count > 0:
        bg_heal = cv2.dilate(bg_heal, np.ones((7, 7), np.uint8))
        u8_h = cv2.resize(u8, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        med3 = cv2.resize(cv2.medianBlur(u8_h, 7), (W, H), interpolation=cv2.INTER_LINEAR)
        alpha = cv2.GaussianBlur((bg_heal > 0).astype(np.float32), (0, 0), 1.8)[..., None]
        u8 = np.clip(u8.astype(np.float32) * (1.0 - alpha) + med3.astype(np.float32) * alpha, 0, 255).astype(np.uint8)

    heal_mask = np.zeros(gray.shape, dtype=np.uint8)

    # 2. Surgical subject dust specks (never smudge reflection streaks or boundaries):
    # (a) Isolated bright lint/dust sitting completely inside dark gold bands
    med15 = cv2.medianBlur((gray * 255).astype(np.uint8), 15).astype(np.float32) / 255.0
    bg_dark = cv2.GaussianBlur(med15, (0, 0), 10.0) < 0.30
    gx15 = cv2.Sobel(med15, cv2.CV_32F, 1, 0, ksize=3)
    gy15 = cv2.Sobel(med15, cv2.CV_32F, 0, 1, ksize=3)
    flat_dark = bg_dark & (np.hypot(gx15, gy15) < 0.08)
    bright_lint = subj & flat_dark & ((gray - med15) > 0.14)
    n_l, lab_l, st_l, _ = cv2.connectedComponentsWithStats(bright_lint.astype(np.uint8))
    g_count = 0
    for i in range(1, n_l):
        area = st_l[i, cv2.CC_STAT_AREA]
        if 8 <= area <= 1200:
            heal_mask[lab_l == i] = 255
            g_count += 1

    # (b) Tiny dark pinprick specks on flat bright gold surfaces
    med11 = cv2.medianBlur((gray * 255).astype(np.uint8), 11).astype(np.float32) / 255.0
    gx11 = cv2.Sobel(med11, cv2.CV_32F, 1, 0, ksize=3)
    gy11 = cv2.Sobel(med11, cv2.CV_32F, 0, 1, ksize=3)
    flat_bright = (med11 > 0.58) & (np.hypot(gx11, gy11) < 0.06)
    dark_speck = subj & flat_bright & ((med11 - gray) > 0.14)
    n_d, lab_d, st_d, _ = cv2.connectedComponentsWithStats(dark_speck.astype(np.uint8))
    for i in range(1, n_d):
        area = st_d[i, cv2.CC_STAT_AREA]
        if 1 <= area <= 45:
            heal_mask[lab_d == i] = 255
            g_count += 1

    heal_mask = cv2.dilate(heal_mask, np.ones((7, 7), np.uint8))
    print(f"  Healed dust spots: bg={bg_count}, gold={g_count}", flush=True)
    # Inpaint per-component ROI patch for speed at 5458x5458
    healed = u8.copy()
    n_h, _, st_h, _ = cv2.connectedComponentsWithStats(heal_mask)
    H, W = gray.shape
    for i in range(1, n_h):
        x, y, bw, bh, _ = st_h[i]
        pad = 16
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(W, x + bw + pad), min(H, y + bh + pad)
        healed[y0:y1, x0:x1] = cv2.inpaint(
            healed[y0:y1, x0:x1], heal_mask[y0:y1, x0:x1], inpaintRadius=5, flags=cv2.INPAINT_TELEA
        )
    return healed.astype(np.float32) / 255.0


def apply_studio_retouch(img: np.ndarray, subj: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Applies tone curve, gold warmth/clarity, and finishing sharpening matched to 3692F."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab)  # L in [0,100], a,b in [-127,127]
    L = lab[..., 0]
    a = lab[..., 1]
    b = lab[..., 2]

    # 1. Gentle tone curve matching 3692F (slightly richer midtones/bg, ~ -0.7 to -1.2 L)
    norm_L = np.clip(L / 100.0, 0.0, 1.0)
    L = L - 1.15 * (np.maximum(0.0, np.sin(np.pi * norm_L)) ** 1.1) - 0.35 * (norm_L ** 1.5)

    # 2. Subject clarity / micro-contrast (sigma=35 at ~5458px)
    subj_f = cv2.GaussianBlur(subj.astype(np.float32), (0, 0), 15.0)
    L_blur_clarity = cv2.GaussianBlur(L, (0, 0), 35.0)
    L = L + subj_f * np.float32(0.12) * (L - L_blur_clarity)

    # 3. Gold warmth / chroma richness on gold pixels
    gold_f = np.clip((b - 10.0) / 15.0, 0.0, 1.0) * subj_f
    a = a + gold_f * np.float32(0.15)
    b = b + gold_f * np.float32(0.45) + (~subj & bg).astype(np.float32) * np.float32(0.08)

    # 4. Crisp finishing sharpen on L (matches 3692F ~1.04x Laplacian ratio)
    L_sharp_blur = cv2.GaussianBlur(L, (0, 0), 2.2)
    sharp_amt = np.where(subj_f > 0.2, np.float32(0.24), np.float32(0.06))
    L = L + sharp_amt * (L - L_sharp_blur)

    lab_out = np.stack([np.clip(L, 0.0, 100.0), np.clip(a, -127.0, 127.0), np.clip(b, -127.0, 127.0)], axis=-1).astype(np.float32)
    bgr_out = cv2.cvtColor(lab_out, cv2.COLOR_Lab2BGR)
    return np.clip(bgr_out, 0.0, 1.0)


def save_with_metadata(img: np.ndarray, ref_path: str, out_path: str, quality: int = 96):
    rgb_u8 = cv2.cvtColor(np.clip(img * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)
    pil_out = Image.fromarray(rgb_u8)
    ref_im = Image.open(ref_path)
    kwargs = {"quality": quality, "subsampling": 0}
    if "icc_profile" in ref_im.info:
        kwargs["icc_profile"] = ref_im.info["icc_profile"]
    if "exif" in ref_im.info:
        kwargs["exif"] = ref_im.info["exif"]
    pil_out.save(out_path, **kwargs)


def run_batch(paths: list[str], out_path: str):
    print(f"Processing {len(paths)} frames -> {out_path}", flush=True)
    imgs = [load_full(p) for p in paths]
    bbox = find_subject_bbox(imgs[0], pad=300)
    print("  Subject bbox:", bbox, flush=True)
    aligned = align_stack_to_base(imgs, bbox)
    print("  Making masks...", flush=True)
    subj, shadow_subj, bg = make_masks(aligned[0])
    print("  Focus stacking...", flush=True)
    stacked = focus_stack_pyramid(aligned, shadow_subj.astype(np.float32), levels=7)
    print("  Healing dust...", flush=True)
    healed = heal_dust_spots(stacked, subj, bg)
    print("  Applying studio retouch...", flush=True)
    retouched = apply_studio_retouch(healed, subj, bg)
    save_with_metadata(retouched, paths[0], out_path)
    print(f"  Saved {out_path}", flush=True)


if __name__ == "__main__":
    D = "/Users/arieltolome/Downloads/Test/"
    W = "/Users/arieltolome/orca/projects/june-image-editing-test/work/"
    back_paths = [os.path.join(D, f"B4JR4918_GD_BACK_{i}.jpg") for i in range(5261, 5266)]
    run_batch(back_paths, os.path.join(D, "B4JR4918_GD_BACK_5261F.jpg"))
