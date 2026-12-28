import cv2, numpy as np, glob, sys
fr = sorted(glob.glob(sys.argv[1]+'/*.jpg'))
orb = cv2.SIFT_create(3000)
bf = cv2.BFMatcher(cv2.NORM_L2)
def feat(i):
    g = cv2.imread(fr[i], 0); g = cv2.resize(g, None, fx=.5, fy=.5)
    k, d = orb.detectAndCompute(g, None); return k, d
def hom(a, b):
    ka, da = a; kb, db = b
    m = bf.knnMatch(da, db, k=2)
    m = [x[0] for x in m if len(x) == 2 and x[0].distance < .75*x[1].distance]
    if len(m) < 12: return None
    p = np.float32([ka[x.queryIdx].pt for x in m])*2
    q = np.float32([kb[x.trainIdx].pt for x in m])*2
    H, mask = cv2.findHomography(p, q, cv2.RANSAC, 3.0)
    return H if H is not None and mask.sum() > 12 else None
n = len(fr); F = {}
H = [np.eye(3)]; key = 0; F[0] = feat(0); Hk = np.eye(3)
for i in range(1, n):
    f = feat(i); F[i] = f
    h = hom(F[key], f)
    if h is None or i-key > 20:
        h2 = hom(F[i-1], f)
        Hi = h2 @ H[i-1] if h2 is not None else H[i-1]
        H.append(Hi); key = i; continue
    H.append(h @ Hk if False else h @ H[key])
    if i-key >= 12: key = i
np.save(sys.argv[2], np.array(H)); print(n)
