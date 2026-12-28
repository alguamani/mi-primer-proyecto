import cv2, numpy as np, glob, sys, os
fr = sorted(glob.glob(sys.argv[1]+'/*.jpg')); Hs = np.load(sys.argv[2]); out = sys.argv[3]
os.makedirs(out, exist_ok=True)
W, D = 64., 48.  # field in meters (u across, v from back to road)
# field corners in frame 0 (810x1440): TL, TR, BR, BL
quad = np.float32([[145,475],[655,428],[740,830],[134,826]])
G = cv2.getPerspectiveTransform(np.float32([[0,0],[W,0],[W,D],[0,D]]), quad)
HC = 110.; SC = 1.; N = np.array([405., 720.])
def P(H, pts, h=0.):
    pts = np.float32(pts).reshape(-1,1,2)
    q = cv2.perspectiveTransform(pts, H).reshape(-1,2)
    if h: q = q + (q-N)*(h/(HC-h)) + np.array([0,-1.])*h*SC*1.7
    return q
def poly(img, q, col, a=1., line=None):
    ov = img.copy(); cv2.fillPoly(ov, [np.int32(np.round(q*8))], col, cv2.LINE_AA, 3)
    cv2.addWeighted(ov, a, img, 1-a, 0, img)
    if line: cv2.polylines(img, [np.int32(np.round(q*8))], True, line, 1, cv2.LINE_AA, 3)
# lot layout
road_v = D
curb = [(0,D-.4),(W,D-.4),(W,D),(0,D)]
walk = [(0,D-2.6),(W,D-2.6),(W,D-.4),(0,D-.4)]
hx0, hx1, hz0, hz1 = 22, 32, D-2.6-3-12, D-2.6-3   # house footprint 10x12 m
def render(img, Hf):
    global SC
    H = Hf @ G
    SC = float(np.sqrt(abs(np.linalg.det(H[:2,:2]))))
    # ground: sidewalk, curb
    poly(img, P(H, walk), (205,205,200), .92)
    for u in np.arange(0, W, 1.5):
        poly(img, P(H, [(u,D-2.6),(u,D-.4)]).reshape(-1,2), (150,150,150), .0) if False else cv2.line(img, tuple(np.int32(P(H,[(u,D-2.6)])[0]*8)), tuple(np.int32(P(H,[(u,D-.4)])[0]*8)), (165,165,160), 1, cv2.LINE_AA, 3)
    poly(img, P(H, curb), (232,232,228), 1., (120,120,120))
    # lot boundaries (10 m frontage, 20 m deep) with side sidewalk line
    for u in [x for x in np.arange(2, W, 10) if not 38 < x < 54]:
        a, b = P(H, [(u, D-2.6), (u, D-2.6-22)]); cv2.line(img, tuple(np.int32(a*8)), tuple(np.int32(b*8)), (240,240,240), 1, cv2.LINE_AA, 3)
    a, b = P(H, [(0,D-2.6-22),(W,D-2.6-22)]); cv2.line(img, tuple(np.int32(a*8)), tuple(np.int32(b*8)), (240,240,240), 1, cv2.LINE_AA, 3)
    # side street u=42..50 with curbs and sidewalks
    X0, X1 = 42., 50.
    poly(img, P(H, [(X0,0.),(X1,0.),(X1,D-2.6),(X0,D-2.6)]), (72,74,78), .93)
    for a_,b_ in ((X0-1.8,X0-.3),(X1+.3,X1+1.8)):
        poly(img, P(H, [(a_,6.),(b_,6.),(b_,D-2.6),(a_,D-2.6)]), (205,205,200), .92)
    for cu in ((X0-.3,X0),(X1,X1+.3)):
        poly(img, P(H, [(cu[0],6.),(cu[1],6.),(cu[1],D-2.6),(cu[0],D-2.6)]), (235,235,230), 1., (120,120,120))
    for v in range(10, int(D-4), 8):
        c = P(H, [((X0+X1)/2, v)])[0]
        cv2.circle(img, tuple(np.int32(c*8)), int(max(2.5,.55*SC)*8), (40,40,44), -1, cv2.LINE_AA, 3)
        cv2.circle(img, tuple(np.int32(c*8)), int(max(2.5,.55*SC)*8), (150,150,150), 1, cv2.LINE_AA, 3)
        for uu in (X0+.3, X1-1.3):
            poly(img, P(H, [(uu,v+3),(uu+1,v+3),(uu+1,v+4.2),(uu,v+4.2)]), (35,35,38), 1.)
    # sewer: manholes along road edge + curb grates
    for u in (8, 27, 46, 60):
        c = P(H, [(u, D+2.4)])[0]; r = max(2.5, 0.6*np.sqrt(abs(np.linalg.det(H[:2,:2]))))
        cv2.circle(img, tuple(np.int32(c*8)), int(r*8), (45,45,48), -1, cv2.LINE_AA, 3)
        cv2.circle(img, tuple(np.int32(c*8)), int(r*8), (150,150,150), 1, cv2.LINE_AA, 3)
    for u in (17, 37, 55):
        poly(img, P(H, [(u,D-.4),(u+1.2,D-.4),(u+1.2,D+.5),(u,D+.5)]), (40,40,42), 1.)
    # house footprint shadow
    sh = P(H, [(hx0,hz0),(hx1,hz0),(hx1,hz1),(hx0,hz1)])
    poly(img, sh + np.array([6,4]), (40,60,40), .35)
    # driveway/path to door
    poly(img, P(H, [(26,hz1),(28,hz1),(28,D-2.6),(26,D-2.6)]), (190,190,185), .95)
    Hh = 9.
    base = [(hx0,hz0),(hx1,hz0),(hx1,hz1),(hx0,hz1)]
    walls_col = {0:(225,228,232),1:(205,208,214),2:(190,194,200),3:(210,213,219)}
    ctr = np.array([(hx0+hx1)/2,(hz0+hz1)/2])
    nrm = [(0,-1),(1,0),(0,1),(-1,0)]
    for k in range(4):
        a, b = base[k], base[(k+1)%4]
        mid = np.array([(a[0]+b[0])/2,(a[1]+b[1])/2]) + 0.01*np.array(nrm[k])
        m2 = P(H, [tuple(ctr), tuple(mid)])
        # visible if wall faces nadir direction: roof top offset moves away from N
        q0 = P(H, [a, b]); q1 = P(H, [a, b], Hh)
        qq = np.vstack([q0[0], q0[1], q1[1], q1[0]])
        area = 0.5*np.sum(qq[:,0]*np.roll(qq[:,1],-1)-np.roll(qq[:,0],-1)*qq[:,1])
        if area > 0:  # facing camera
            poly(img, qq, walls_col[k], 1., (110,110,115))
            # windows: 3 floors x 3 columns
            for fl in range(3):
                for cidx in range(3):
                    t0 = (cidx+.2)/3; t1 = (cidx+.8)/3
                    z0 = fl*3+1.0; z1 = fl*3+2.5
                    def pt(t, z): 
                        g = (a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t); return P(H,[g],z)[0]
                    poly(img, np.array([pt(t0,z0),pt(t1,z0),pt(t1,z1),pt(t0,z1)]), (70,95,120), 1., (240,240,240))
            if k == 2:  # door on front
                def pt(t, z):
                    g = (a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t); return P(H,[g],z)[0]
                poly(img, np.array([pt(.42,0),pt(.58,0),pt(.58,2.2),pt(.42,2.2)]), (60,45,35), 1.)
    roof = P(H, base, Hh)
    poly(img, roof, (95,98,105), 1., (235,235,235))
    # parapet inset + rooftop water tank / stair box
    ins = P(H, [(hx0+.6,hz0+.6),(hx1-.6,hz0+.6),(hx1-.6,hz1-.6),(hx0+.6,hz1-.6)], Hh)
    poly(img, ins, (120,124,130), 1.)
    box = [(hx0+1,hz0+1),(hx0+4,hz0+1),(hx0+4,hz0+4),(hx0+1,hz0+4)]
    poly(img, P(H, box, Hh+2.6), (215,215,215), 1., (110,110,110))
    # balcony slabs on front facade at each upper floor
    for fl in (1,2):
        poly(img, P(H, [(hx0,hz1),(hx1,hz1),(hx1,hz1+1.2),(hx0,hz1+1.2)], fl*3), (235,235,235), .95, (120,120,120))
H_ = Hs
vw = None
for i, f in enumerate(fr):
    img = cv2.imread(f)
    # draw at 8x supersampled coordinates via shift=3 (handled in poly) ; points in P are pixel floats
    render(img, np.array(H_[i]))
    cv2.imwrite(f'{out}/{i+1:04d}.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 93])
