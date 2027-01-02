"""Synthetic dataset: clean A4 page -> known homography + shadow + noise, with ground truth.
Usage: python -m src.synthetic --n 30 --out data/synthetic
Saves per image: img_XXX.png (input), clean_XXX.png (rectified GT), bin_XXX.png (binary GT),
and corners.json (TL,TR,BR,BL ground-truth corners)."""
import argparse, json, os
import cv2
import numpy as np

PW, PH = 850, 1202   # A4 ratio 1.414
WORDS = "scanner document corner homography shadow threshold gradient edge page Ghana".split()


def render_page(rng):
    page = np.full((PH, PW), 255, np.uint8)
    y = 90
    while y < PH - 80:
        line = " ".join(rng.choice(WORDS, size=rng.integers(4, 8)))
        cv2.putText(page, line, (60, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, 0, 2, cv2.LINE_AA)
        y += 48
    return page


def add_hard_shadows(img, mask, rng):
    """Darken parts of the page with 2-3 strong, soft-edged shadows."""
    H, W = img.shape
    light = np.ones((H, W), np.float32)   
    ys, xs = np.nonzero(mask)             
    for _ in range(rng.integers(2, 4)):
        i = rng.integers(len(xs))        
        shadow = np.zeros((H, W), np.float32)
        axes = (int(rng.integers(100, 300)), int(rng.integers(60, 200)))
        angle = float(rng.uniform(0, 180))
        cv2.ellipse(shadow, (int(xs[i]), int(ys[i])), axes, angle, 0, 360, 1.0, -1)
        shadow = cv2.GaussianBlur(shadow, (0, 0), 15)   
        light *= 1 - rng.uniform(0.3, 0.6) * shadow     
    light = np.maximum(light, 0.3)        
    return np.where(mask, img * light, img)


def make_hard_background(bg, rng):
    """Return either an almost-white or a cluttered background."""
    H, W = bg.shape
    if rng.random() < 0.5:                     
        white = rng.uniform(200, 235)
        return white + rng.normal(0, 4, (H, W)).astype(np.float32)
    bg = bg.copy()
    for _ in range(40):                         
        x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
        w, h = int(rng.integers(20, 250)), int(rng.integers(10, 120))
        shade = int(rng.integers(0, 256))
        cv2.rectangle(bg, (x, y), (x + w, y + h), shade, -1)
    return bg


def make_sample(rng, W=1280, H=960, hard=False):
    page = render_page(rng)
    gt_bin = np.where(page < 128, 0, 255).astype(np.uint8)
    src = np.float32([[0, 0], [PW - 1, 0], [PW - 1, PH - 1], [0, PH - 1]])
    s = rng.uniform(0.55, 0.8)
    cx, cy = W / 2, H / 2
    scale = np.float32([PW * s * 0.75, PH * s * 0.75])
    base = np.float32([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]]) * scale
    jitter = rng.uniform(-0.08, 0.08, (4, 2)) * scale
    dst = base + jitter + [cx, cy]
    dst[:, 0] = np.clip(dst[:, 0], 5, W - 5); dst[:, 1] = np.clip(dst[:, 1], 5, H - 5)
    Hm = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    bg = np.full((H, W), int(rng.integers(60, 140)), np.float32)
    bg += rng.normal(0, 6, (H, W))
    if hard:
        bg = make_hard_background(bg, rng)
    warped = cv2.warpPerspective(page, Hm, (W, H)).astype(np.float32)
    mask = cv2.warpPerspective(np.full((PH, PW), 255, np.uint8), Hm, (W, H)) > 0
    img = np.where(mask, warped, bg)
    ang = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:H, 0:W]
    g = xx * np.cos(ang) + yy * np.sin(ang)
    g = (g - g.min()) / (g.max() - g.min())
    img = np.where(mask, img * (1 - rng.uniform(0.2, 0.5) * g), img)
    if hard:
        img = add_hard_shadows(img, mask, rng)
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.8, 2.0))
    img += rng.normal(0, 4, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), page, gt_bin, dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    corners = {}
    for i in range(a.n):
        img, clean, gt_bin, dst = make_sample(rng)
        cv2.imwrite(f"{a.out}/img_{i:03d}.png", img)
        cv2.imwrite(f"{a.out}/clean_{i:03d}.png", clean)
        cv2.imwrite(f"{a.out}/bin_{i:03d}.png", gt_bin)
        corners[f"img_{i:03d}.png"] = dst.tolist()
    json.dump(corners, open(f"{a.out}/corners.json", "w"), indent=1)
    print(f"wrote {a.n} samples to {a.out}")


if __name__ == "__main__":
    main()
