import argparse
import os
import cv2
import numpy as np
from retouch_pipeline import (
    load_full,
    make_masks,
    heal_dust_spots,
    apply_studio_retouch,
    save_with_metadata,
    run_batch,
)


def default_out_path(first_input: str) -> str:
    stem, ext = os.path.splitext(first_input)
    if stem.endswith("F"):
        return f"{stem}_retouched{ext}"
    return f"{stem}F{ext}"


def run_single(src_path: str, out_path: str):
    print(f"Processing single frame -> {out_path}", flush=True)
    img = load_full(src_path)
    subj, _, bg = make_masks(img)
    healed = heal_dust_spots(img, subj, bg)
    retouched = apply_studio_retouch(healed, subj, bg)
    save_with_metadata(retouched, src_path, out_path)
    print(f"  Saved {out_path}", flush=True)


def save_verify_crops(src_path: str, out_path: str, verify_dir: str):
    os.makedirs(verify_dir, exist_ok=True)
    b = cv2.imread(src_path)
    a = cv2.imread(out_path)
    if b is None or a is None:
        return
    h, w = b.shape[:2]
    scale = min(1.0, 900.0 / max(h, w))
    b_s = cv2.resize(b, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    a_s = cv2.resize(a, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    sbs = np.hstack([b_s, a_s])
    cv2.putText(sbs, "BEFORE | AFTER (F)", (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 255), 2)
    cv2.imwrite(os.path.join(verify_dir, "verify_full.jpg"), sbs, [cv2.IMWRITE_JPEG_QUALITY, 92])

    # 100% center crop (1200x1200)
    cy, cx = h // 2, w // 2
    r = min(600, cy, cx)
    c_sbs = np.hstack([b[cy - r:cy + r, cx - r:cx + r], a[cy - r:cy + r, cx - r:cx + r]])
    cv2.putText(c_sbs, "100% CENTER CROP: BEFORE | AFTER", (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.imwrite(os.path.join(verify_dir, "verify_100pct.jpg"), c_sbs, [cv2.IMWRITE_JPEG_QUALITY, 92])


def main():
    parser = argparse.ArgumentParser(description="Drag-and-drop studio product & jewelry retouching CLI")
    parser.add_argument("inputs", nargs="+", help="One or more input image paths")
    parser.add_argument("--out", default=None, help="Output path (defaults to <first_stem>F<ext>)")
    parser.add_argument("--mode", choices=["auto", "stack", "single"], default="auto")
    parser.add_argument("--verify-dir", default="work/cli_verify", help="Directory for before/after verification crops")
    args = parser.parse_args()

    out_path = args.out or default_out_path(args.inputs[0])
    mode = args.mode
    if mode == "auto":
        mode = "stack" if len(args.inputs) >= 2 else "single"

    if mode == "stack":
        run_batch(args.inputs, out_path)
    else:
        run_single(args.inputs[0], out_path)

    save_verify_crops(args.inputs[0], out_path, args.verify_dir)
    print(f"Verification crops saved to {args.verify_dir}/", flush=True)


if __name__ == "__main__":
    main()
