"""E2 + E4: prepare real photos and hand-annotate their page corners.

Usage (from the project root):
    python scripts/annotate_corners.py --raw data/full/raw --out data/real

1. Each new photo in --raw is copied to --out as real_XXX.jpg, resized so the long side
   is 1600 px. Re-saving also removes the EXIF data (phone model, GPS location).
2. Click the four page corners, in any order. Backspace undoes a click.
   Press a number for the condition, then Enter to save. Escape stops; run again to resume.
Writes corners.json (TL, TR, BR, BL in pixels) and manifest.csv in --out.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.corners import order_corners  # noqa: E402

CONDITIONS = ["normal", "shadow", "angled", "low_light", "cluttered",
              "white_on_white", "curled", "occluded"]
FIELDS = ["file", "original", "condition", "source", "licence"]
EXTENSIONS = {".jpg", ".jpeg", ".png"}


def load_manifest(out):
    path = out / "manifest.csv"
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(out, rows, corners):
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (out / "corners.json").write_text(json.dumps(corners, indent=1))


def shrink(img, max_side):
    scale = min(1.0, max_side / max(img.shape[:2]))
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def check_quad(points):
    """Return ordered corners, or None if the clicks do not make a usable quadrilateral."""
    ordered = order_corners(points)
    if len(np.unique(ordered, axis=0)) != 4 or not cv2.isContourConvex(ordered):
        return None
    return ordered


def annotate(img, title):
    """Show one photo. Returns (corners, condition), or None if the user stopped."""
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.imshow(img[..., ::-1])
    ax.axis("off")
    state = {"points": [], "condition": None, "result": None, "message": ""}
    marks, = ax.plot([], [], "r+-", markersize=14, linewidth=1)

    def redraw():
        pts = state["points"]
        loop = pts + pts[:1] if len(pts) == 4 else pts
        marks.set_data([p[0] for p in loop], [p[1] for p in loop])
        menu = "  ".join(f"{i}={c}" for i, c in enumerate(CONDITIONS, 1))
        ax.set_title(f"{title}: {len(pts)}/4 corners, condition: {state['condition'] or '?'}\n"
                     f"{menu}\nBackspace=undo  Enter=save  Esc=stop  {state['message']}", fontsize=9)
        fig.canvas.draw_idle()

    def on_click(event):
        toolbar = fig.canvas.manager.toolbar if fig.canvas.manager else None
        if toolbar is not None and str(toolbar.mode):   # zooming or panning, not marking
            return
        if event.inaxes is ax and event.button == 1 and len(state["points"]) < 4:
            state["points"].append((event.xdata, event.ydata))
            redraw()

    def on_key(event):
        state["message"] = ""
        if event.key == "backspace" and state["points"]:
            state["points"].pop()
        elif event.key in [str(i) for i in range(1, len(CONDITIONS) + 1)]:
            state["condition"] = CONDITIONS[int(event.key) - 1]
        elif event.key == "escape":
            plt.close(fig)
            return
        elif event.key == "enter":
            if len(state["points"]) != 4 or state["condition"] is None:
                state["message"] = "-- need 4 corners and a condition"
            else:
                quad = check_quad(state["points"])
                if quad is None:
                    state["message"] = "-- corners cross or repeat, redo them"
                else:
                    state["result"] = (quad, state["condition"])
                    plt.close(fig)
                    return
        redraw()

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    redraw()
    plt.show()
    return state["result"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/full/raw")
    ap.add_argument("--out", default="data/real")
    ap.add_argument("--max-side", type=int, default=1600)
    ap.add_argument("--source", default="photographed by Sonnypapa")
    ap.add_argument("--licence", default="ours")
    a = ap.parse_args()

    raw, out = Path(a.raw), Path(a.out)
    if not raw.is_dir():
        sys.exit(f"Put your photos in {raw} first (JPG or PNG).")
    out.mkdir(parents=True, exist_ok=True)
    rows = load_manifest(out)
    path = out / "corners.json"
    corners = json.loads(path.read_text()) if path.exists() else {}
    done = {r["original"] for r in rows}
    todo = sorted(p for p in raw.iterdir()
                  if p.suffix.lower() in EXTENSIONS and p.name not in done)
    skipped = sorted(p.name for p in raw.iterdir() if p.suffix.lower() in {".heic", ".heif"})
    if skipped:
        print(f"Skipped {len(skipped)} HEIC file(s); export them as JPG first.")

    # Stop matplotlib's own shortcuts from reacting to the keys used here.
    for key in [k for k in matplotlib.rcParams if k.startswith("keymap.")]:
        matplotlib.rcParams[key] = []

    for i, photo in enumerate(todo, 1):
        img = cv2.imread(str(photo))   # applies the EXIF rotation
        if img is None:
            print(f"cannot read {photo.name}, skipped")
            continue
        img = shrink(img, a.max_side)
        result = annotate(img, f"{photo.name} ({i} of {len(todo)})")
        if result is None:
            break
        quad, condition = result
        name = f"real_{len(rows) + 1:03d}.jpg"
        cv2.imwrite(str(out / name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        corners[name] = [[round(float(x), 1), round(float(y), 1)] for x, y in quad]
        rows.append(dict(file=name, original=photo.name, condition=condition,
                         source=a.source, licence=a.licence))
        save(out, rows, corners)   # after every photo, so nothing is lost

    print(f"{len(rows)} annotated photo(s) in {out}")


if __name__ == "__main__":
    main()
