"""Page detection, rectification and clean-up."""
import itertools

import cv2
import numpy as np

WORK_H = 600  # detection runs on a small copy; corners are scaled back up


def order(pts):
    """Corners as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    c = pts.mean(0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    return np.roll(pts, -int(np.argmin(pts.sum(1))), axis=0)


def _valid(q, shape):
    h, w = shape[:2]
    if cv2.contourArea(q) < 0.06 * h * w or not cv2.isContourConvex(q.astype(np.int32)):
        return False
    d1, d2 = q - np.roll(q, 1, 0), np.roll(q, -1, 0) - q
    cos = np.abs((d1 * d2).sum(1) / (np.linalg.norm(d1, axis=1) * np.linalg.norm(d2, axis=1) + 1e-6))
    return cos.max() < 0.6  # every angle roughly between 53 and 127 degrees


def edges(img):
    """Canny on every Lab channel, so a white page on pale wood still shows."""
    out = np.zeros(img.shape[:2], np.uint8)
    for ch in cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB)):
        ch = cv2.medianBlur(ch, 7)
        hi = max(40, 1.2 * cv2.threshold(ch, 0, 255, cv2.THRESH_OTSU)[0] * 0.6)
        out |= cv2.Canny(ch, hi * 0.35, hi)
    return cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def _support(q, e):
    """Share of the quadrilateral outline that lies on an edge."""
    line = np.zeros_like(e)
    cv2.polylines(line, [np.round(q).astype(np.int32)], True, 255, 2)
    near = cv2.dilate(e, np.ones((5, 5), np.uint8))
    return (near[line > 0] > 0).mean()


def _from_contours(img, e):
    masks = [e]
    grey = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (7, 7), 0)
    masks.append(cv2.morphologyEx(cv2.threshold(grey, 0, 255, cv2.THRESH_OTSU)[1], cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)))
    for m in masks:
        for c in sorted(cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea, reverse=True)[:6]:
            hull = cv2.convexHull(c)
            for eps in (0.02, 0.035, 0.05):
                a = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
                if len(a) == 4:
                    yield order(a)
                    break


def _from_hough(e):
    """Stretch goal: page corners as intersections of the strongest long lines."""
    lines = cv2.HoughLines(e, 1, np.pi / 180, 110)
    if lines is None:
        return
    keep = []
    for rho, th in np.asarray(lines).reshape(-1, 2):
        if rho < 0:
            rho, th = -rho, th - np.pi
        if all(abs(rho - r) > 25 or abs(np.sin(th - t)) > 0.2 for r, t in keep):
            keep.append((rho, th))
        if len(keep) == 8:
            break
    vert = [l for l in keep if abs(np.cos(l[1])) > 0.707]
    horiz = [l for l in keep if abs(np.cos(l[1])) <= 0.707]

    def meet(a, b):
        A = np.array([[np.cos(a[1]), np.sin(a[1])], [np.cos(b[1]), np.sin(b[1])]])
        return np.linalg.solve(A, [a[0], b[0]]) if abs(np.linalg.det(A)) > 1e-3 else np.array([np.inf, np.inf])

    h, w = e.shape
    for v in itertools.combinations(vert, 2):
        for z in itertools.combinations(horiz, 2):
            q = np.array([meet(a, b) for a in v for b in z])
            if np.isfinite(q).all() and (q > -20).all() and (q[:, 0] < w + 20).all() and (q[:, 1] < h + 20).all():
                yield order(q)


def find_corners(img):
    """Return the four page corners in full-resolution pixels, or None."""
    s = WORK_H / img.shape[0]
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    e = edges(small)
    best, score = None, 0
    for q in itertools.chain(_from_contours(small, e), _from_hough(e)):
        if not _valid(q, small.shape):
            continue
        sup = _support(q, e)
        val = sup * cv2.contourArea(q)  # the page, not a table printed on it
        if sup > 0.5 and val > score:
            best, score = q, val
    if best is None:
        return None
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    ref = cv2.cornerSubPix(grey, best.reshape(-1, 1, 2).copy(), (5, 5), (-1, -1), (3, 30, 0.01)).reshape(4, 2)
    ok = np.linalg.norm(ref - best, axis=1, keepdims=True) < 6
    return (np.where(ok, ref, best) / s).astype(np.float32)


def rectify(img, corners):
    """Homography warp to a flat page sized from the measured side lengths."""
    tl, tr, br, bl = corners
    w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    H = cv2.getPerspectiveTransform(corners, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    return cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_CUBIC)


def clean(page):
    """Divide out the lighting, then adaptive threshold for the scanned look."""
    g = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    k = max(31, min(g.shape) // 20 | 1)
    bg = cv2.medianBlur(cv2.dilate(g, np.ones((7, 7), np.uint8)), min(k, 101))
    flat = cv2.divide(g, bg, scale=255)
    return cv2.adaptiveThreshold(cv2.GaussianBlur(flat, (3, 3), 0), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 14)
