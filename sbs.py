import cv2, sys, numpy as np
# usage: sbs.py out.jpg size img1 img2 [x0 y0 x1 y1 (fractions)]
out, size, f1, f2 = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
fr = [float(v) for v in sys.argv[5:9]] if len(sys.argv) > 5 else [0, 0, 1, 1]
ims = []
for f in (f1, f2):
    im = cv2.imread(f)
    h, w = im.shape[:2]
    c = im[int(fr[1] * h):int(fr[3] * h), int(fr[0] * w):int(fr[2] * w)]
    s = size / c.shape[0]
    ims.append(cv2.resize(c, (int(c.shape[1] * s), size), interpolation=cv2.INTER_AREA))
cv2.imwrite(out, np.hstack(ims), [cv2.IMWRITE_JPEG_QUALITY, 92])
