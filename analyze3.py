import numpy as np, cv2
d = '/Users/arieltolome/Downloads/Test/'
S = 1400
W = '/Users/arieltolome/orca/projects/june-image-editing-test/work/'


def load(n, s=S):
    im = cv2.imread(d + n)
    return cv2.resize(im, (s, s), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


a = load('B4JB0226_GD_FRONT_3692.jpg'); b = load('B4JB0226_GD_FRONT_3692F.jpg')
ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY); gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
# pure similarity (scale+shift) search by brute-force on bg-edge-rich ring: use ECC translation+euclid at this scale
for mode, nm in ((cv2.MOTION_TRANSLATION, 'translation'), (cv2.MOTION_EUCLIDEAN, 'euclid'), (cv2.MOTION_AFFINE, 'affine')):
    w = np.eye(2, 3, dtype=np.float32)
    ga_s = cv2.GaussianBlur(ga, (0, 0), 1.5); gb_s = cv2.GaussianBlur(gb, (0, 0), 1.5)
    cc, w = cv2.findTransformECC(ga_s, gb_s, w, mode, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-7), None, 5)
    print(nm, 'cc', round(cc, 5), w.round(5).tolist())
# affine result used
ba = cv2.warpAffine(b, w, (S, S), flags=cv2.INTER_CUBIC + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
# edge-matching: ring edge mask, compare local sharpness using gradient magnitude at matching edges
gba = cv2.cvtColor(ba, cv2.COLOR_BGR2GRAY)
gm_a = cv2.GaussianBlur(ga, (0, 0), 1); gm_b = cv2.GaussianBlur(gba, (0, 0), 1)
sx = lambda x: np.hypot(cv2.Sobel(x, cv2.CV_32F, 1, 0), cv2.Sobel(x, cv2.CV_32F, 0, 1))
Ga, Gb = sx(gm_a), sx(gm_b)
m = Ga > np.percentile(Ga, 98)
print('edge gradient ratio final/orig (ring edges, top 2%):', (Gb[m].mean() / Ga[m].mean()).round(3))
# blob finder: residual after removing low-freq diff
diff = (ba - a)
res = diff - cv2.GaussianBlur(diff, (0, 0), 25)
r = np.abs(res).mean(2)
r = cv2.GaussianBlur(r, (0, 0), 2)
hsv = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)
gold = (hsv[..., 1] > 0.35) & (hsv[..., 2] > 0.3)
gold = cv2.morphologyEx(gold.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
bgmask = cv2.dilate(gold, np.ones((61, 61), np.uint8)) == 0
print('bg residual diff: p50,p99,p99.9,max', np.percentile(r[bgmask], [50, 99, 99.9, 100]).round(4))
thr = 0.02
bl = (r > thr) & bgmask
n, lab, st, cen = cv2.connectedComponentsWithStats(bl.astype(np.uint8))
print('bg blobs > thr:', n - 1)
for i in np.argsort(-st[1:, 4])[:15] + 1:
    print('  blob at (x,y)', cen[i].round(0), 'area', st[i, 4])
rg = (r > thr * 1.5) & (gold > 0)
n2, lab2, st2, cen2 = cv2.connectedComponentsWithStats(rg.astype(np.uint8))
print('gold-region blobs:', n2 - 1)
for i in np.argsort(-st2[1:, 4])[:15] + 1:
    print('  blob at (x,y)', cen2[i].round(0), 'area', st2[i, 4])
cv2.imwrite(W + 'resid3692.png', np.clip(r * 20, 0, 1).__mul__(255).astype(np.uint8))
# global color: per-channel linear fit on bg
for nm, mk in (('bg', bgmask),):
    for c, ch in enumerate('BGR'):
        x = a[..., c][mk]; y = ba[..., c][mk]
        A = np.vstack([x, np.ones_like(x)]).T
        k, o = np.linalg.lstsq(A, y, rcond=None)[0]
        print('bg channel', ch, 'gain', round(k, 4), 'offset', round(o, 4))
gm = gold > 0
for c, ch in enumerate('BGR'):
    x = a[..., c][gm]; y = ba[..., c][gm]
    A = np.vstack([x, np.ones_like(x)]).T
    k, o = np.linalg.lstsq(A, y, rcond=None)[0]
    print('gold channel', ch, 'gain', round(k, 4), 'offset', round(o, 4))
