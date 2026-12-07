"""Shared segmentation: smooth background model + ring / shadow / bg masks (float32 Lab 0-100 L)."""
import numpy as np, cv2


def to_lab(bgr01):
    return cv2.cvtColor(bgr01.astype(np.float32), cv2.COLOR_BGR2LAB)


def bg_model(lab, iters=6, sigma=None):
    h, w = lab.shape[:2]
    sigma = sigma or w / 8
    m = np.ones((h, w), np.float32)
    for _ in range(iters):
        num = cv2.GaussianBlur(lab * m[..., None], (0, 0), sigma)
        den = cv2.GaussianBlur(m, (0, 0), sigma)[..., None]
        model = num / np.maximum(den, 1e-4)
        d = np.sqrt(((lab - model) ** 2).sum(2))
        m = (d < 3.0).astype(np.float32)
        m = cv2.erode(m, np.ones((5, 5), np.uint8))
    return model, d


def masks(lab):
    model, d = bg_model(lab)
    obj = (d > 4.5).astype(np.uint8)
    obj = cv2.morphologyEx(obj, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, l, st, _ = cv2.connectedComponentsWithStats(obj)
    keep = np.zeros_like(obj)
    for i in range(1, n):
        if st[i, 4] > 0.0004 * obj.size:
            keep[l == i] = 1
    # chroma relative to bg decides ring vs shadow
    db = lab[..., 2] - model[..., 2]
    ring = ((db > 9) & (keep > 0)).astype(np.uint8)
    ring = cv2.morphologyEx(ring, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    ring = cv2.morphologyEx(ring, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # fill holes of ring (pale specular faces)
    cnts, _ = cv2.findContours(ring, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(ring)
    cv2.drawContours(filled, [c for c in cnts if cv2.contourArea(c) > 0.0004 * ring.size], -1, 1, -1)
    ring = filled
    shadow = ((keep > 0) & (ring == 0)).astype(np.uint8)
    return model, d, ring.astype(bool), shadow.astype(bool)
