"""Usage:
  python main.py scan samples --pdf scans.pdf   batch a folder into a searchable PDF
  python main.py eval                           measure corner error on rendered pages
  python main.py demo                           rebuild demo.gif
"""
import argparse
import io
import shutil
from pathlib import Path

import cv2
import numpy as np

import scanner
from utils import caption, read, row, save_gif, save_results

EXT = {".jpg", ".jpeg", ".png"}


def scan(path):
    img = read(path)
    q = scanner.find_corners(img)
    if q is None:
        print(f"{path}: no page found, using the full photo")
        h, w = img.shape[:2]
        q = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    return img, q, scanner.clean(scanner.rectify(img, q))


def to_pdf(pages, out, lang):
    if shutil.which("tesseract"):
        import pytesseract
        from pypdf import PdfWriter
        w = PdfWriter()
        for p in pages:
            w.append(io.BytesIO(pytesseract.image_to_pdf_or_hocr(p, extension="pdf", lang=lang)))
        w.write(out)
        print(f"{out}: {len(pages)} searchable pages")
    else:
        from PIL import Image
        ims = [Image.fromarray(p) for p in pages]
        ims[0].save(out, save_all=True, append_images=ims[1:])
        print(f"{out}: image-only PDF (install Tesseract to make it searchable)")


def evaluate(n=60, seed=0):
    """Warp flat pages by known homographies onto real desk texture and compare corners."""
    rng = np.random.default_rng(seed)
    flat = []
    for p in sorted(Path("samples").glob("page*.jpg")):
        im, q, _ = scan(p)
        flat.append(cv2.resize(scanner.rectify(im, q), (600, 800)))
    desk = cv2.resize(read("samples/receipt.jpg")[:500, :500], (1200, 1200))
    err, missed = [], 0
    for i in range(n):
        page = flat[i % len(flat)]
        base = np.float32([[300, 200], [900, 200], [900, 1000], [300, 1000]])
        a = rng.uniform(-0.35, 0.35)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        q = ((base - 600) @ R.T * rng.uniform(0.75, 1.05) + 600 + rng.uniform(-70, 70, (4, 2))).astype(np.float32)
        H = cv2.getPerspectiveTransform(np.float32([[0, 0], [599, 0], [599, 799], [0, 799]]), q)
        img = cv2.warpPerspective(page, H, (1200, 1200), dst=desk.copy(), borderMode=cv2.BORDER_TRANSPARENT)
        ramp = np.linspace(rng.uniform(0.5, 1), rng.uniform(0.5, 1), 1200)[None, :, None]
        img = np.clip(img * ramp + rng.normal(0, 5, img.shape), 0, 255).astype(np.uint8)
        got = scanner.find_corners(img)
        e = np.linalg.norm(got - scanner.order(q), axis=1).mean() if got is not None else np.inf
        if e > 25:
            missed += 1
        else:
            err.append(e)
    real = sorted(Path("samples").glob("*.jpg"))
    found = sum(scanner.find_corners(read(p)) is not None for p in real)
    save_results({"rendered_pages": n, "pages_found_pct": round(100 * (n - missed) / n, 1),
                  "mean_corner_error_px_at_1200px": round(float(np.mean(err)), 2),
                  "real_photos_with_page_found": f"{found}/{len(real)}"})


def demo():
    frames = []
    for p in sorted(Path("samples").glob("*.jpg")):
        img, q, out = scan(p)
        vis = img.copy()
        cv2.polylines(vis, [q.astype(np.int32)], True, (60, 200, 60), max(4, img.shape[1] // 150))
        for c in q.astype(int):
            cv2.circle(vis, tuple(map(int, c)), img.shape[1] // 70, (40, 60, 240), -1)
        frames.append(row([caption(cv2.resize(vis, (450, 560)), "Photo + detected corners"), caption(cv2.resize(out, (450, 560), interpolation=cv2.INTER_AREA), "Rectified scan")], 560))
    save_gif(frames, ms=1400)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["scan", "eval", "demo"])
    ap.add_argument("path", nargs="?", default="samples")
    ap.add_argument("--pdf", default="scans.pdf")
    ap.add_argument("--lang", default="eng", help="Tesseract language, e.g. ara or ara+eng")
    a = ap.parse_args()
    if a.cmd == "eval":
        evaluate()
    elif a.cmd == "demo":
        demo()
    else:
        src = Path(a.path)
        files = sorted(f for f in src.iterdir() if f.suffix.lower() in EXT) if src.is_dir() else [src]
        pages = []
        Path("output").mkdir(exist_ok=True)
        for f in files:
            _, _, out = scan(f)
            cv2.imwrite(f"output/{f.stem}.png", out)
            pages.append(out)
        to_pdf(pages, a.pdf, a.lang)
