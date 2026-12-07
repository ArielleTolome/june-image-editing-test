import numpy as np, cv2
from seg import to_lab
d = '/Users/arieltolome/Downloads/Test/'
S = 1400
ld = lambda n: cv2.resize(cv2.imread(d + n), (S, S), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
a = ld('B4JB0226_GD_FRONT_3692.jpg'); b = ld('B4JB0226_GD_FRONT_3692F.jpg')
ga = cv2.GaussianBlur(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), (0, 0), 1.5); gb = cv2.GaussianBlur(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), (0, 0), 1.5)
w = np.eye(2, 3, dtype=np.float32)
cc, w = cv2.findTransformECC(ga, gb, w, cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-7), None, 5)
ba = cv2.warpAffine(b, w, (S, S), flags=cv2.INTER_CUBIC + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
la, lb = to_lab(a)[..., 0], to_lab(ba)[..., 0]
# local-gain-normalised difference: remove smooth diff (sigma 12) then look for compact residuals
dd = lb - la
res = dd - cv2.GaussianBlur(dd, (0, 0), 12)
print('residual std', res.std().round(3))
ys, xs = np.where(np.abs(res) > 6)
print('pixels |res|>6:', len(ys))
m = (np.abs(res) > 6).astype(np.uint8)
m = cv2.dilate(m, np.ones((9, 9), np.uint8))
n, l, st, cen = cv2.connectedComponentsWithStats(m)
order = np.argsort(-st[1:, 4]) + 1
print('clusters', n - 1)
for i in order[:25]:
    x, y, ww, hh, ar = st[i]
    sl = (slice(y, y + hh), slice(x, x + ww))
    print('cluster @ (%d,%d) size %dx%d  orig L range %.1f-%.1f  final range %.1f-%.1f  mean d %.2f' % (cen[i][0], cen[i][1], ww, hh, la[sl].min(), la[sl].max(), lb[sl].min(), lb[sl].max(), dd[sl].mean()))
