"""Run the recipe on 3692 (downscaled) and score it against the retoucher's 3692F."""
import sys, json, numpy as np, cv2
from retouch import retouch
from seg import to_lab, masks
d = '/Users/arieltolome/Downloads/Test/'
S = 1400
ld = lambda n: cv2.resize(cv2.imread(d + n), (S, S), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
a = ld('B4JB0226_GD_FRONT_3692.jpg'); b = ld('B4JB0226_GD_FRONT_3692F.jpg')
g = lambda x: cv2.GaussianBlur(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), (0, 0), 1.5)
w = np.eye(2, 3, dtype=np.float32)
cc, w = cv2.findTransformECC(g(a), g(b), w, cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-7), None, 5)
ba = cv2.warpAffine(b, w, (S, S), flags=cv2.INTER_CUBIC + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
params = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
out, log = retouch(a, params)
la, lo, lf = to_lab(a), to_lab(out), to_lab(ba)
_, _, ring, shadow = masks(la)
er = lambda m, k=9: cv2.erode(m.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
bgm = ~cv2.dilate((ring | shadow).astype(np.uint8), np.ones((41, 41), np.uint8)).astype(bool)
bl = lambda x: cv2.GaussianBlur(x, (0, 0), 2)
A, O, F = bl(la), bl(lo), bl(lf)
print('log', {k: v for k, v in log.items() if k != 'dust'}, 'dust n', len(log['dust']))
for nm, m in (('ring', er(ring)), ('shadow', er(shadow)), ('bg', bgm)):
    for i, c in enumerate('Lab'):
        print('%-6s %s  |orig-final| %.3f  |mine-final| %.3f   bias orig %+.3f mine %+.3f' % (
            nm, c, np.median(np.abs(A[..., i] - F[..., i])[m]), np.median(np.abs(O[..., i] - F[..., i])[m]),
            np.median((A[..., i] - F[..., i])[m]), np.median((O[..., i] - F[..., i])[m])))
lap = lambda x: cv2.Laplacian(x[..., 0], cv2.CV_32F, ksize=3)
m = er(ring)
print('ring lap std  orig %.2f  mine %.2f  final %.2f' % (lap(la)[m].std(), lap(lo)[m].std(), lap(lf)[m].std()))
res = lambda x: (x - cv2.GaussianBlur(x, (0, 0), 12))[..., 0]
for nm, x in (('orig', la), ('mine', lo), ('final', lf)):
    print(nm, 'bg min local residual (speck depth) %.2f' % res(x)[bgm & ~cv2.dilate(ring.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)].min())
print('dust found (x,y,area,res):', log['dust'][:30])
print('speck check (min L in 24px window): orig / mine / final')
for (x, y) in [(70, 57), (769, 825), (44, 777), (576, 729), (1037, 929), (811, 927), (563, 796)]:
    sl = (slice(y - 12, y + 12), slice(x - 12, x + 12))
    print((x, y), round(float(la[..., 0][sl].min()), 1), round(float(lo[..., 0][sl].min()), 1), round(float(lf[..., 0][sl].min()), 1))
cv2.imwrite('work/val_mine.jpg', (out * 255).astype(np.uint8))
