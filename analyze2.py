import numpy as np, cv2
d = '/Users/arieltolome/Downloads/Test/'
S = 2000


def load(n, s=S):
    im = cv2.imread(d + n)
    return cv2.resize(im, (s, s), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


a = load('B4JB0226_GD_FRONT_3692.jpg')
b = load('B4JB0226_GD_FRONT_3692F.jpg')
ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY); gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)

# ECC affine alignment, to see if geometry changed
warp = np.eye(2, 3, dtype=np.float32)
try:
    cc, warp = cv2.findTransformECC(ga, gb, warp, cv2.MOTION_AFFINE,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), None, 5)
    print('ECC cc', cc); print('affine\n', warp)
except Exception as e:
    print('ECC fail', e)
ba = cv2.warpAffine(b, warp, (S, S), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)

# masks: gold = high saturation
hsv = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)
gold = (hsv[..., 1] > 0.35) & (hsv[..., 2] > 0.3)
gold = cv2.morphologyEx(gold.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)).astype(bool)
print('gold frac', gold.mean())
ys, xs = np.where(gold); print('gold bbox', ys.min(), ys.max(), xs.min(), xs.max())
bg = ~cv2.dilate(gold.astype(np.uint8), np.ones((101, 101), np.uint8)).astype(bool)
la = cv2.cvtColor(a, cv2.COLOR_BGR2LAB); lb = cv2.cvtColor(ba, cv2.COLOR_BGR2LAB)


def rep(m, nm):
    print(nm, 'n', m.sum())
    for i, c in enumerate('Lab'):
        print(' ', c, 'orig', la[..., i][m].mean().round(2), 'final', lb[..., i][m].mean().round(2),
              'delta', (lb[..., i][m] - la[..., i][m]).mean().round(2), 'std of delta', (lb[..., i][m] - la[..., i][m]).std().round(2))
    ra = a[m][:, ::-1] * 255; rb = ba[m][:, ::-1] * 255
    print('  RGB orig', ra.mean(0).round(1), 'final', rb.mean(0).round(1))


rep(gold, 'GOLD'); rep(bg, 'BG')

# tone curve on gold: L bins
Lg_a = la[..., 0][gold]; Lg_b = lb[..., 0][gold]
print('gold L tone curve (orig bin -> final mean)')
for lo in range(0, 100, 8):
    m = (Lg_a >= lo) & (Lg_a < lo + 8)
    if m.sum() > 50: print(f'  {lo}-{lo+8}: n={m.sum()} -> {Lg_b[m].mean():.1f}')
# bg luminance vs position (vignette / gradient): 5x5 grid mean L
print('BG L grid orig / final')
g = 5
for name, lab in (('orig', la), ('final', lb)):
    rows = []
    for i in range(g):
        r = []
        for j in range(g):
            sl = (slice(i * S // g, (i + 1) * S // g), slice(j * S // g, (j + 1) * S // g))
            m = bg[sl]
            r.append(lab[..., 0][sl][m].mean() if m.sum() > 100 else np.nan)
        rows.append(np.round(r, 1))
    print(name); print(np.array(rows))
# sharpness
for nm, x in (('orig', ga), ('final', cv2.cvtColor(ba, cv2.COLOR_BGR2GRAY))):
    lap = cv2.Laplacian(x, cv2.CV_32F)
    print(nm, 'lap var gold', lap[gold].var().round(6), 'bg', lap[bg].var().round(8))
# bg noise std (high-pass)
for nm, x in (('orig', ga), ('final', cv2.cvtColor(ba, cv2.COLOR_BGR2GRAY))):
    hp = x - cv2.GaussianBlur(x, (0, 0), 3)
    print(nm, 'bg highpass std', hp[bg].std().round(5), 'max abs', np.abs(hp[bg]).max().round(4))
# shadow region: dark non-gold pixels
sh = (la[..., 0] < 70) & ~gold & ~bg
print('shadow n', sh.sum())
if sh.sum() > 100: rep(sh, 'SHADOW')
# save diff visualization
dv = np.clip(np.abs(ba - a).mean(2) * 8, 0, 1)
cv2.imwrite('/Users/arieltolome/orca/projects/june-image-editing-test/work/diff3692.png', (dv * 255).astype(np.uint8))
cv2.imwrite('/Users/arieltolome/orca/projects/june-image-editing-test/work/goldmask.png', gold.astype(np.uint8) * 255)
