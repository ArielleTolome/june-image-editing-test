import numpy as np, cv2
d = '/Users/arieltolome/Downloads/Test/'


def load(n, s=1400):
    im = cv2.imread(d + n)
    return cv2.resize(im, (s, s), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


a = load('B4JB0226_GD_FRONT_3692.jpg')
b = load('B4JB0226_GD_FRONT_3692F.jpg')


def stats(x, name):
    rgb = x[..., ::-1]
    lab = cv2.cvtColor(x, cv2.COLOR_BGR2LAB)
    print(name, 'meanRGB', rgb.reshape(-1, 3).mean(0).round(4), 'L', lab[..., 0].mean().round(2),
          'a', lab[..., 1].mean().round(2), 'b', lab[..., 2].mean().round(2))


stats(a, 'orig'); stats(b, 'final')
print('mean abs diff', np.abs(a - b).mean())
ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY); gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
print('phase shift', cv2.phaseCorrelate(ga, gb))
pts = [(50, 50), (50, 700), (50, 1350), (700, 50), (700, 1350), (1350, 50), (1350, 700), (1350, 1350),
       (300, 300), (300, 1100), (1100, 300), (1100, 1100)]
for name, x in (('orig', a), ('final', b)):
    print(name, 'bg patches RGB255')
    for (y, xx) in pts:
        p = x[y - 25:y + 25, xx - 25:xx + 25].reshape(-1, 3).mean(0)[::-1] * 255
        print((y, xx), p.round(1))
for name, x in (('orig', a), ('final', b)):
    g = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
    print(name, 'pct 1,5,25,50,75,95,99', np.percentile(g, [1, 5, 25, 50, 75, 95, 99]).round(3))
