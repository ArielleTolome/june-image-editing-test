import numpy as np, cv2
from seg import to_lab, masks
d = '/Users/arieltolome/Downloads/Test/'
W = '/Users/arieltolome/orca/projects/june-image-editing-test/work/'
S = 1400


def load(n):
    return cv2.resize(cv2.imread(d + n), (S, S), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


a = load('B4JB0226_GD_FRONT_3692.jpg'); b = load('B4JB0226_GD_FRONT_3692F.jpg')
ga = cv2.GaussianBlur(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), (0, 0), 1.5); gb = cv2.GaussianBlur(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), (0, 0), 1.5)
w = np.eye(2, 3, dtype=np.float32)
cc, w = cv2.findTransformECC(ga, gb, w, cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-7), None, 5)
ba = cv2.warpAffine(b, w, (S, S), flags=cv2.INTER_CUBIC + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
la, lb = to_lab(a), to_lab(ba)
model, dist, ring, shadow = masks(la)
bgm = ~cv2.dilate((ring | shadow).astype(np.uint8), np.ones((41, 41), np.uint8)).astype(bool)
print('frac ring %.4f shadow %.4f bg %.4f' % (ring.mean(), shadow.mean(), bgm.mean()))
cv2.imwrite(W + 'mask3692.png', (ring * 255 + shadow * 100).astype(np.uint8))
# pre-blur for mismatch robustness
A = cv2.GaussianBlur(la, (0, 0), 2); B = cv2.GaussianBlur(lb, (0, 0), 2)
# erode masks away from edges
er = lambda m: cv2.erode(m.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
for nm, m in (('ring', er(ring)), ('shadow', er(shadow)), ('bg', bgm)):
    print(nm, 'n', m.sum())
    for i, c in enumerate(('L', 'a', 'b')):
        dl = B[..., i][m] - A[..., i][m]
        print('  %s orig %.2f final %.2f  d mean %.2f med %.2f' % (c, A[..., i][m].mean(), B[..., i][m].mean(), dl.mean(), np.median(dl)))
# ring L LUT (median of final per orig-L bin) and a,b vs L
m = er(ring)
Lo, Lf = A[..., 0][m], B[..., 0][m]
print('ring L LUT: bin center -> median final (delta), count')
edges = np.percentile(Lo, np.linspace(0, 100, 13))
for lo, hi in zip(edges[:-1], edges[1:]):
    s = (Lo >= lo) & (Lo <= hi)
    print('  %.1f-%.1f -> %.1f  (%+.2f)  chroma d a %+.2f b %+.2f' % (lo, hi, np.median(Lf[s]), np.median(Lf[s] - Lo[s]),
          np.median(B[..., 1][m][s] - A[..., 1][m][s]), np.median(B[..., 2][m][s] - A[..., 2][m][s])))
m = er(shadow)
Lo, Lf = A[..., 0][m], B[..., 0][m]
print('shadow L LUT')
edges = np.percentile(Lo, np.linspace(0, 100, 7))
for lo, hi in zip(edges[:-1], edges[1:]):
    s = (Lo >= lo) & (Lo <= hi)
    print('  %.1f-%.1f -> %.1f  (%+.2f)  a %+.2f b %+.2f' % (lo, hi, np.median(Lf[s]), np.median(Lf[s] - Lo[s]),
          np.median(B[..., 1][m][s] - A[..., 1][m][s]), np.median(B[..., 2][m][s] - A[..., 2][m][s])))
# bg: delta vs position radial from center & vs x,y
yy, xx = np.mgrid[0:S, 0:S].astype(np.float32) / S
r = np.hypot(xx - .5, yy - .5)
dL = (B[..., 0] - A[..., 0])
for lo in np.arange(0, 0.7, 0.1):
    s = bgm & (r >= lo) & (r < lo + .1)
    if s.sum() > 500: print('bg radial %.1f-%.1f dL %+.3f da %+.3f db %+.3f n %d' % (lo, lo + .1, dL[s].mean(), (B[..., 1] - A[..., 1])[s].mean(), (B[..., 2] - A[..., 2])[s].mean(), s.sum()))
# plane fit of dL on bg
Ax = np.stack([xx[bgm], yy[bgm], np.ones(bgm.sum())], 1)
for i, c in enumerate('Lab'):
    coef = np.linalg.lstsq(Ax, (B[..., i] - A[..., i])[bgm], rcond=None)[0]
    print('bg delta plane', c, 'x %.3f y %.3f const %.3f' % tuple(coef))
# texture / noise: bg high-pass std
hp = lambda x: x - cv2.GaussianBlur(x, (0, 0), 4)
for nm, lab in (('orig', la), ('final(al)', lb)):
    print(nm, 'bg hp std L', hp(lab[..., 0])[bgm].std().round(4), ' max', np.abs(hp(lab[..., 0])[bgm]).max().round(3))
# ring detail
gl = lambda lab: cv2.Laplacian(lab[..., 0], cv2.CV_32F, ksize=3)
for nm, lab in (('orig', la), ('final(al)', lb)):
    print(nm, 'ring lap std', gl(lab)[er(ring)].std().round(4))
