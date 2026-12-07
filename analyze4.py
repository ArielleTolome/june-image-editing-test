import numpy as np, cv2, glob, os
d = '/Users/arieltolome/Downloads/Test/'
S = 1000
for f in sorted(glob.glob(d + '*.jpg')):
    im = cv2.resize(cv2.imread(f), (S, S), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    gold = ((hsv[..., 1] > 0.45) & (hsv[..., 2] > 0.25)).astype(np.uint8)
    gold = cv2.morphologyEx(gold, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, l, st, cen = cv2.connectedComponentsWithStats(gold)
    big = 1 + np.argmax(st[1:, 4])
    x, y, w, h, a = st[big]
    ringm = (l == big)
    ringm = cv2.morphologyEx(ringm.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    near = cv2.dilate(ringm, np.ones((151, 151), np.uint8))
    bg = (near == 0)
    # shadow: darker than bg median but not gold, near ring
    bgL = np.median(lab[..., 0][bg])
    sh = (lab[..., 0] < bgL * 255 / 255 - 0)  # placeholder
    L = lab[..., 0]
    shadow = (L < bgL - 8) & (ringm == 0) & (near > 0)
    rgb = im[..., ::-1] * 255
    print(os.path.basename(f)[:-4].ljust(24), 'ring bbox', (x, y, w, h), 'bgRGB', rgb[bg].mean(0).round(1), 'bgL', round(float(bgL), 1),
          'ringRGB', rgb[ringm > 0].mean(0).round(1), 'ringL', L[ringm > 0].mean().round(1), 'ringL p99', np.percentile(L[ringm > 0], 99).round(1),
          'shadowL', (L[shadow].mean().round(1) if shadow.sum() > 50 else None), 'sh n', int(shadow.sum()))
