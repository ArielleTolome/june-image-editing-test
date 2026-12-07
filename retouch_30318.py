import os
import cv2
import numpy as np
from PIL import Image

SRC_PATH = "/Users/arieltolome/Downloads/6AK58009_YE_BACK_30318 2.jpg"
OUT_PATH = "/Users/arieltolome/Downloads/6AK58009_YE_BACK_30318 2F.jpg"
VERIFY_DIR = "/Users/arieltolome/orca/projects/june-image-editing-test/work/batch2"


def make_masks_yellow_bg(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (subj_mask, safe_bg_mask) at full resolution for yellow backdrop."""
    H, W = img.shape[:2]

    # 0.25x Lab color mask smooths out paper grain while isolating non-yellow charms/hardware
    img4 = cv2.resize(img, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    lab4 = cv2.cvtColor(img4, cv2.COLOR_BGR2Lab)
    L4, a4, b4 = lab4[..., 0], lab4[..., 1], lab4[..., 2]
    non_bg4 = (L4 < 42) | (L4 > 94.5) | (a4 < -7) | (a4 > 10) | (b4 < 28) | (b4 > 78)

    # 0.5x edge/texture mask captures coiled gold wire, yellow bee, yellow strap, and spool
    g2 = cv2.cvtColor(cv2.resize(img, (W // 2, H // 2), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    g2_s = cv2.GaussianBlur(g2, (0, 0), 0.8)
    gx = cv2.Sobel(g2_s, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g2_s, cv2.CV_32F, 0, 1, ksize=3)
    edge2 = np.hypot(gx, gy) > 0.16
    n_e, lab_e, st_e, _ = cv2.connectedComponentsWithStats(edge2.astype(np.uint8))
    big_edges2 = np.isin(lab_e, np.where(st_e[1:, cv2.CC_STAT_AREA] >= 25)[0] + 1)

    non_bg2 = cv2.resize(non_bg4.astype(np.uint8), (W // 2, H // 2), interpolation=cv2.INTER_NEAREST) > 0
    subj2 = (non_bg2 | big_edges2).astype(np.uint8)
    subj2 = cv2.morphologyEx(subj2, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n_s, lab_s, st_s, _ = cv2.connectedComponentsWithStats(subj2)
    keep_s = st_s[:, cv2.CC_STAT_AREA] >= 100
    keep_s[0] = False
    subj2 = keep_s[lab_s].astype(np.uint8)

    subj_mask = cv2.resize(subj2, (W, H), interpolation=cv2.INTER_NEAREST) > 0
    subj_dil = cv2.resize(cv2.dilate(subj2, np.ones((15, 15), np.uint8)), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    return subj_mask, ~subj_dil


def heal_dust_and_scuffs(img: np.ndarray, subj_mask: np.ndarray, safe_bg: np.ndarray) -> np.ndarray:
    """Remove backdrop dust/lint/scuffs via 0.25x median outlier detection + gradient guard,
    plus surgical healing of isolated specks on flat gold hardware."""
    H, W = img.shape[:2]
    u8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1. Backdrop dust/lint/hair/scuffs (0.25x median + gradient guard)
    gray4 = cv2.resize((gray * 255).astype(np.uint8), (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    med4 = cv2.medianBlur(gray4, 9).astype(np.float32) / 255.0
    med = cv2.resize(med4, (W, H), interpolation=cv2.INTER_LINEAR)
    gx_m = cv2.Sobel(med, cv2.CV_32F, 1, 0, ksize=3)
    gy_m = cv2.Sobel(med, cv2.CV_32F, 0, 1, ksize=3)
    grad_med = np.hypot(gx_m, gy_m)

    bg_outliers = safe_bg & (grad_med < 0.018) & (np.abs(gray - med) > 0.075)
    n_bg, lab_bg, st_bg, _ = cv2.connectedComponentsWithStats(bg_outliers.astype(np.uint8))
    areas_bg = st_bg[:, cv2.CC_STAT_AREA]
    valid_bg = (areas_bg >= 4) & (areas_bg <= 2500)
    valid_bg[0] = False
    bg_count = int(valid_bg.sum())

    if bg_count > 0:
        bg_heal = (valid_bg[lab_bg]).astype(np.uint8) * 255
        bg_heal = cv2.dilate(bg_heal, np.ones((7, 7), np.uint8))
        u8_h = cv2.resize(u8, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        med3 = cv2.resize(cv2.medianBlur(u8_h, 9), (W, H), interpolation=cv2.INTER_LINEAR)
        alpha = cv2.GaussianBlur((bg_heal > 0).astype(np.float32), (0, 0), 1.8)[..., None]
        u8 = np.clip(u8.astype(np.float32) * (1.0 - alpha) + med3.astype(np.float32) * alpha, 0, 255).astype(np.uint8)

    # 2. Surgical specks on flat gold hardware surfaces (never touch pebbled leather grain)
    med15 = cv2.medianBlur((gray * 255).astype(np.uint8), 15).astype(np.float32) / 255.0
    gx15 = cv2.Sobel(med15, cv2.CV_32F, 1, 0, ksize=3)
    gy15 = cv2.Sobel(med15, cv2.CV_32F, 0, 1, ksize=3)
    grad15 = np.hypot(gx15, gy15)
    m_sq = cv2.GaussianBlur(med15 * med15, (0, 0), 5.0)
    m_mn = cv2.GaussianBlur(med15, (0, 0), 5.0)
    std_med = np.sqrt(np.maximum(0.0, m_sq - m_mn * m_mn))

    # Flat metallic faces (e.g. gold cubes/clasps) have very low local std & gradient, and warm/neutral hue
    flat_metal = subj_mask & (grad15 < 0.025) & (std_med < 0.018)
    metal_outliers = flat_metal & (np.abs(gray - med15) > 0.24)
    n_m, lab_m, st_m, _ = cv2.connectedComponentsWithStats(metal_outliers.astype(np.uint8))
    areas_m = st_m[:, cv2.CC_STAT_AREA]
    valid_m = (areas_m >= 4) & (areas_m <= 120)
    valid_m[0] = False
    m_count = int(valid_m.sum())

    if m_count > 0:
        heal_mask = cv2.dilate((valid_m[lab_m]).astype(np.uint8) * 255, np.ones((5, 5), np.uint8))
        n_h, _, st_h, _ = cv2.connectedComponentsWithStats(heal_mask)
        for i in range(1, n_h):
            x, y, bw, bh, _ = st_h[i]
            pad = 14
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(W, x + bw + pad), min(H, y + bh + pad)
            u8[y0:y1, x0:x1] = cv2.inpaint(
                u8[y0:y1, x0:x1], heal_mask[y0:y1, x0:x1], inpaintRadius=4, flags=cv2.INPAINT_TELEA
            )

    print(f"Healed spots: backdrop={bg_count}, hardware={m_count}", flush=True)
    return u8.astype(np.float32) / 255.0


def apply_studio_retouch_30318(img: np.ndarray, subj_mask: np.ndarray, safe_bg: np.ndarray) -> np.ndarray:
    """Commercial studio retouching: clean rich yellow backdrop, crisp leather clarity & color,
    warm gold luster, and subtle halo-free luminance sharpening."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]

    subj_f = cv2.GaussianBlur(subj_mask.astype(np.float32), (0, 0), 10.0)
    bg_f = cv2.GaussianBlur(safe_bg.astype(np.float32), (0, 0), 10.0)

    # 1. Smooth minor yellow backdrop unevenness while preserving directional shadows
    L_bg_smooth = cv2.GaussianBlur(L, (0, 0), 5.0)
    L = L - bg_f * np.float32(0.28) * (L - L_bg_smooth)
    # Rich, warm yellow backdrop
    b = b + bg_f * np.float32(1.4)

    # 2. Leather grain clarity / micro-contrast on charms
    L_clarity = cv2.GaussianBlur(L, (0, 0), 28.0)
    L = L + subj_f * np.float32(0.16) * (L - L_clarity)

    # Deepen rich blacks subtly without crushing pebble highlights
    norm_L = np.clip(L / 100.0, 0.0, 1.0)
    dark_pull = np.clip((0.32 - norm_L) / 0.32, 0.0, 1.0)
    L = L - subj_f * np.float32(1.0) * dark_pull

    # Rich saturated reds, greens, pinks, yellows on charms
    a = a * (np.float32(1.0) + subj_f * np.float32(0.10))
    b = b * (np.float32(1.0) + subj_f * np.float32(0.08))

    # 3. Warm, bright gold hardware luster (clasps, cubes, coiled wire)
    gold_f = subj_f * np.clip((b - 10.0) / 18.0, 0.0, 1.0) * np.clip((L - 42.0) / 30.0, 0.0, 1.0)
    L = L + gold_f * np.float32(1.8)
    a = a + gold_f * np.float32(0.35)
    b = b + gold_f * np.float32(1.2)

    # 4. Subtle, halo-free finishing luminance sharpening
    L_sharp = cv2.GaussianBlur(L, (0, 0), 1.8)
    sharp_amt = np.where(subj_f > 0.2, np.float32(0.22), np.float32(0.04))
    L = L + sharp_amt * (L - L_sharp)

    lab_out = np.stack([np.clip(L, 0.0, 100.0), np.clip(a, -127.0, 127.0), np.clip(b, -127.0, 127.0)], axis=-1)
    bgr_out = cv2.cvtColor(lab_out.astype(np.float32), cv2.COLOR_Lab2BGR)
    return np.clip(bgr_out, 0.0, 1.0)


def save_sbs(before_bgr: np.ndarray, after_bgr: np.ndarray, path: str, label: str = "") -> None:
    sbs = np.hstack([before_bgr, after_bgr])
    cv2.imwrite(path, sbs, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"Saved {label}: {path}", flush=True)


def main() -> None:
    os.makedirs(VERIFY_DIR, exist_ok=True)
    pil_src = Image.open(SRC_PATH)
    icc = pil_src.info.get("icc_profile")
    exif = pil_src.info.get("exif")

    before_u8 = cv2.imread(SRC_PATH, cv2.IMREAD_COLOR)
    img = before_u8.astype(np.float32) / 255.0
    H, W = img.shape[:2]

    subj_mask, safe_bg = make_masks_yellow_bg(img)
    healed = heal_dust_and_scuffs(img, subj_mask, safe_bg)
    retouched = apply_studio_retouch_30318(healed, subj_mask, safe_bg)

    after_u8 = np.clip(retouched * 255.0 + 0.5, 0, 255).astype(np.uint8)
    after_rgb = cv2.cvtColor(after_u8, cv2.COLOR_BGR2RGB)
    save_kwargs = {"format": "JPEG", "quality": 96, "subsampling": 0}
    if icc:
        save_kwargs["icc_profile"] = icc
    if exif:
        save_kwargs["exif"] = exif
    Image.fromarray(after_rgb).save(OUT_PATH, **save_kwargs)
    fsize = os.path.getsize(OUT_PATH)
    print(f"Saved final retouched image: {OUT_PATH} ({fsize / (1024*1024):.2f} MB, {fsize} bytes)", flush=True)

    # Verification side-by-side crops
    scale = 0.2
    b_full = cv2.resize(before_u8, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA)
    a_full = cv2.resize(after_u8, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA)
    save_sbs(b_full, a_full, os.path.join(VERIFY_DIR, "verify_30318_full.jpg"), "full preview")

    crops = {
        "ladybug": (900, 2900, 1400, 1400),
        "butterfly": (1900, 3900, 1500, 1500),
        "bee": (3200, 3200, 1400, 1400),
        "backdrop": (200, 4000, 1200, 1200),
    }
    for name, (x, y, cw, ch) in crops.items():
        save_sbs(
            before_u8[y:y+ch, x:x+cw],
            after_u8[y:y+ch, x:x+cw],
            os.path.join(VERIFY_DIR, f"verify_30318_{name}.jpg"),
            f"100% {name}",
        )


if __name__ == "__main__":
    main()
