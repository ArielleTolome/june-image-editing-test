"""Retouch pipeline reverse-engineered from B4JB0226_GD_FRONT_3692 -> 3692F.

Recipe (see REPORT.md): bg dust-speck healing, bg level/gradient to catalogue target,
gentle ring midtone curve + chroma, ring detail (unsharp), shadow deepening.
All sizes are given relative to a 1400 px reference width, so it runs at any resolution.
"""
import json, sys, os, numpy as np, cv2
from PIL import Image
from seg import masks

REF = 1400.0
P = dict(
    bg_target=(86.85, -0.19, 4.67),   # L,a,b the bg is pulled to (measured on 3692F)
    bg_cap=(2.5, 0.8, 1.2),           # max |shift| applied to L,a,b
    grad_slope=-0.483,                # extra L change per unit y (top->bottom darker)
    ring_mid_dL=-0.6, ring_mid_c=48.0, ring_mid_w=22.0,
    ring_db_dark=-0.6, ring_db_light=0.2,
    shadow_dL=-0.1,                   # shadow follows bg shift already; tiny extra
    sharp_sigma=1.2, sharp_amount=0.2,  # sigma in ref px
    dust=True, dust_z=6.0, dust_grow=2.5, dust_min_area=6, dust_ring_gap=25, dust_shadow_gap=8, dust_max_area=250,
    quality=98,
)


def sm(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def up(m, W, H, sigma):
    return cv2.resize(sm(m.astype(np.float32), sigma), (W, H), interpolation=cv2.INTER_LINEAR)


def heal_dust(L, a, b, allowed_s, s, p, log):
    """L,a,b full-res float32 (modified in place). allowed_s: bool mask at ref scale. Detect on ref-scale L."""
    H, W = L.shape
    Ls = cv2.resize(L, allowed_s.shape[::-1], interpolation=cv2.INTER_AREA)
    # speck detector: band-pass (DoG) in robust-sigma units; seeds at |z|>dust_z, grown to |z|>dust_grow
    dog = sm(Ls, 2.0) - sm(Ls, 12.0)
    sd = 1.4826 * np.median(np.abs(dog[allowed_s] - np.median(dog[allowed_s])))
    z = np.abs(dog) / max(sd, 1e-3)
    res = dog
    low = ((z > p['dust_grow']) & allowed_s).astype(np.uint8)
    nl, ll, _, _ = cv2.connectedComponentsWithStats(low)
    seeds = np.unique(ll[(z > p['dust_z']) & allowed_s])
    cand = np.isin(ll, seeds[seeds > 0]).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(cand)
    found = []
    rng = np.random.default_rng(7)
    for i in range(1, n):
        x, y, w, h, ar = st[i]
        if ar < p['dust_min_area'] or ar > p['dust_max_area'] or max(w, h) > 60:
            continue
        # full-res ROI
        m = cv2.resize((lab[max(y - 3, 0):y + h + 3, max(x - 3, 0):x + w + 3] == i).astype(np.uint8),
                       None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
        x0 = int(max(x - 3, 0) * s); y0 = int(max(y - 3, 0) * s)
        mh, mw = m.shape
        pad = int(14 * s)
        ya, yb = max(y0 - pad, 0), min(y0 + mh + pad, H)
        xa, xb = max(x0 - pad, 0), min(x0 + mw + pad, W)
        full = np.zeros((yb - ya, xb - xa), np.uint8)
        mm = m[:min(mh, yb - y0), :min(mw, xb - x0)]
        full[y0 - ya:y0 - ya + mm.shape[0], x0 - xa:x0 - xa + mm.shape[1]] = mm
        full = cv2.dilate(full, np.ones((int(3 * s) | 1, int(3 * s) | 1), np.uint8))
        for ch in (L, a, b):
            roi = ch[ya:yb, xa:xb]
            ctx = full == 0
            sig = float((roi - sm(roi, 3 * s))[ctx].std())
            fill = cv2.inpaint(np.ascontiguousarray(roi), full, max(3, int(3 * s)), cv2.INPAINT_TELEA)
            if ch is L:  # re-grain so the healed patch matches the paper texture
                fill = fill + rng.normal(0, sig, fill.shape).astype(np.float32)
            roi[full > 0] = fill[full > 0]
        found.append((int(cen[i][0] * s), int(cen[i][1] * s), int(ar), float(res[lab == i].mean())))
    log['dust'] = found
    return L, a, b


def retouch(bgr01, params=None, log=None):
    p = dict(P); p.update(params or {})
    log = {} if log is None else log
    H, W = bgr01.shape[:2]
    s = W / REF
    lab = cv2.cvtColor(bgr01, cv2.COLOR_BGR2LAB)
    small = cv2.resize(lab, (int(REF), int(round(REF * H / W))), interpolation=cv2.INTER_AREA)
    model, dist, ring_s, shadow_s = masks(small)
    dt = lambda m: cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 3)
    dust_ok = (dt(ring_s) > p['dust_ring_gap']) & (dt(shadow_s) > p['dust_shadow_gap'])
    bg_s = ~cv2.dilate((ring_s | shadow_s).astype(np.uint8), np.ones((41, 41), np.uint8)).astype(bool)
    log['bg_mean_before'] = [float(small[..., i][bg_s].mean()) for i in range(3)]
    log['ring_frac'] = float(ring_s.mean()); log['shadow_frac'] = float(shadow_s.mean())

    L, a, b = [np.ascontiguousarray(lab[..., i]) for i in range(3)]
    if p['dust']:
        heal_dust(L, a, b, dust_ok, s, p, log)

    ring = up(ring_s, W, H, 1.2)
    ring = np.clip(ring, 0, 1)
    # --- global bg level / gradient (applies to bg, shadow and ring alike: same light/exposure change)
    d = [float(np.clip(t - m, -c, c)) for t, m, c in zip(p['bg_target'], log['bg_mean_before'], p['bg_cap'])]
    log['bg_shift'] = d
    yy = (np.arange(H, dtype=np.float32) / H)[:, None]
    L += d[0] + p['grad_slope'] * (yy - 0.5)
    a += d[1] * (1 - ring) ; b += d[2] * (1 - ring)
    # --- shadow
    shadow = up(shadow_s, W, H, 2.0)
    L += p['shadow_dL'] * shadow
    # --- ring tone: midtone bell + chroma by luminance
    Lr = L.copy()
    bell = np.exp(-0.5 * ((Lr - p['ring_mid_c']) / p['ring_mid_w']) ** 2)
    L += ring * p['ring_mid_dL'] * bell
    t = np.clip((Lr - 15.0) / 75.0, 0, 1)
    b += ring * (p['ring_db_dark'] + (p['ring_db_light'] - p['ring_db_dark']) * t)
    # --- ring detail
    if p['sharp_amount'] > 0:
        sg = p['sharp_sigma'] * s
        hp = L - sm(L, sg)
        L += ring * p['sharp_amount'] * hp
    out = cv2.merge([np.clip(L, 0, 100), a, b])
    out = np.clip(cv2.cvtColor(out, cv2.COLOR_LAB2BGR), 0, 1)
    return out, log


def run(src, dst, params=None):
    im = Image.open(src)
    icc = im.info.get('icc_profile'); exif = im.info.get('exif')
    bgr = cv2.cvtColor(np.asarray(im.convert('RGB')), cv2.COLOR_RGB2BGR).astype(np.float32) / 255
    out, log = retouch(bgr, params)
    rgb = (np.clip(out[..., ::-1], 0, 1) * 255 + 0.5).astype(np.uint8)
    q = int((params or {}).get('quality', P['quality']))
    kw = dict(quality=q, subsampling=0, optimize=True)
    if icc: kw['icc_profile'] = icc
    if exif: kw['exif'] = exif
    Image.fromarray(rgb).save(dst, 'JPEG', **kw)
    return log


if __name__ == '__main__':
    src, dst = sys.argv[1], sys.argv[2]
    params = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    ov = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'params', os.path.splitext(os.path.basename(src))[0] + '.json')
    if os.path.exists(ov):  # per-image overrides
        params = {**json.load(open(ov)), **params}
    log = run(src, dst, params)
    print(json.dumps(log, indent=1)[:2000])
