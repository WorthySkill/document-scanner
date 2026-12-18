# Document and ID Scanner

Turns a phone photo of a page or card, taken at an angle, into a flat black-and-white scan, and a folder of photos into one searchable PDF. It finds the page corners without clicks by combining contours with Hough-line intersections, then warps with a homography.

![demo](demo.gif)

## Result

Page found in 100% of 60 rendered test photos, mean corner error 1.94 px (1200 px photos) · 6/6 real photos

## How to run

Needs Python 3.12 or newer.

```bash
git clone https://github.com/WorthySkill/document-scanner
cd document-scanner
pip install -r requirements.txt
python main.py scan samples --pdf scans.pdf
python main.py eval
```

## Files

| File | Purpose |
|---|---|
| `scanner.py` | corner detection, homography warp, clean-up |
| `main.py` | command line, batch PDF, evaluation |
| `utils.py` | image, GIF and results helpers |
| `results.json` | every number quoted above, written by the code |

## Data

Six sample photos come from [OpenCV-Document-Scanner](https://github.com/andrewdcampbell/OpenCV-Document-Scanner). The 60 test photos are rendered from three of those pages, so their true corners are known. Each dataset belongs to its authors; check their terms before reusing it.

## Limits

- The page needs four visible corners.
- Searchable PDF needs [Tesseract](https://github.com/tesseract-ocr/tesseract); for Arabic pages add `--lang ara`.

<!-- reflection -->

## What I learned

The scanner kept choosing a table printed on the page instead of the page itself, because the table had cleaner edges. Giving more weight to area fixed it, which taught me that the scoring rule matters as much as the edge detection.
<!-- /reflection -->

## Built with

Python · OpenCV · NumPy · Tesseract. CSE381 Computer Vision, MSA University.
