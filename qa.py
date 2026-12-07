"""Numeric QA of a retouched image against its source.  usage: qa.py SRC OUT   (prints JSON)

Checks: geometry/ICC/EXIF kept, bg level vs target, bg uniformity, clipping, halo around ring edge,
changes outside bg/ring-tone budget (large local deltas), healed-speck residuals.
"""
import sys, json, numpy as np, cv2
from PIL import Image
from seg import masks, to_lab
from retouch import P

src, out = sys.argv[1], sys.argv[2]
S = 1400
A = Image.open(src); B = Image.open(out)
rep = {'size_match': A.size == B.size, 'icc_kept': A.info.get('icc_profile') == B.info.get('icc_profile'),
       'exif_kept': (A.info.get('exif') is not None) == (B.info.get('exif') is not None)}
ld = lambda im: cv2.resize(cv2.cvtColor(np.asarray(im.convert('RGB')), cv2.COLOR_RGB2BGR), (S, S), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
a, b = ld(A), ld(B)
la, lb = to_lab(a), to_lab(b)
_, _, ring, shadow = masks(la)
dt = lambda m: cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 3)
bgm = (dt(ring | shadow) > 20)
rep['bg_before_Lab'] = [round(float(la[..., i][bgm].mean()), 2) for i in range(3)]
rep['bg_after_Lab'] = [round(float(lb[..., i][bgm].mean()), 2) for i in range(3)]
rep['bg_target_Lab'] = list(P['bg_target'])
hp = lambda x: x - cv2.GaussianBlur(x, (0, 0), 12)
rep['bg_texture_std_before_after'] = [round(float(hp(la[..., 0])[bgm].std()), 3), round(float(hp(lb[..., 0])[bgm].std()), 3)]
rep['clipped_white_frac'] = float((b.min(2) > 0.995).mean()); rep['clipped_white_frac_src'] = float((a.min(2) > 0.995).mean())
rep['clipped_black_frac'] = float((b.max(2) < 0.005).mean()); rep['clipped_black_frac_src'] = float((a.max(2) < 0.005).mean())
# halo: ring edge band (3-8px outside ring) delta vs bg delta
d = lb[..., 0] - la[..., 0]
band = (dt(ring) > 3) & (dt(ring) < 8) & ~shadow
rep['ring_edge_band_dL_vs_bg_dL'] = [round(float(np.median(d[band])), 3), round(float(np.median(d[bgm])), 3)]
# largest local deviation from the smooth global change (anything > 6 L outside ring is suspicious)
dd = d - cv2.GaussianBlur(d, (0, 0), 15)
rep['max_local_dL_outside_ring'] = round(float(np.abs(dd)[dt(ring) > 12].max()), 2)
rep['ring_mean_dL'] = round(float(d[cv2.erode(ring.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0].mean()), 3)
rep['shadow_median_dL'] = round(float(np.median(d[shadow])), 3)
# healed specks: compare residual band-pass before/after in changed compact regions
dog = lambda x: cv2.GaussianBlur(x, (0, 0), 2) - cv2.GaussianBlur(x, (0, 0), 12)
sa, sb = dog(la[..., 0]), dog(lb[..., 0])
ok = (dt(ring) > 25) & (dt(shadow) > 8)
sd = 1.4826 * np.median(np.abs(sa[ok]))
rep['speck_z_max_before_after'] = [round(float(np.abs(sa[ok]).max() / sd), 1), round(float(np.abs(sb[ok]).max() / sd), 1)]
rep['n_speck_pixels_z>6_before_after'] = [int((np.abs(sa[ok]) / sd > 6).sum()), int((np.abs(sb[ok]) / sd > 6).sum())]
print(json.dumps(rep, indent=1))
