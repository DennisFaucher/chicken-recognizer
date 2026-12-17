"""Train a chicken-identity classifier from one folder of images per chicken.

Expected layout (folder name = chicken's name):
    data/
        Henrietta/  img1.jpg img2.jpg ...
        Clucky/     ...
        (6 folders in total)

Usage:
    python train.py --data data --epochs 30
Output:
    models/chicken_classifier.pt
"""
import argparse
import random
import shutil
from pathlib import Path

from ultralytics import YOLO

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def split_dataset(src: Path, dst: Path, val_frac: float, seed: int) -> None:
    """Copy images into dst/train/<name> and dst/val/<name>."""
    if dst.exists():
        shutil.rmtree(dst)
    rng = random.Random(seed)
    classes = sorted(p for p in src.iterdir() if p.is_dir() and not p.name.startswith("."))
    if len(classes) < 2:
        raise SystemExit(f"Found {len(classes)} chicken folders in {src}; need at least 2 (expected 6).")
    if len(classes) != 6:
        print(f"Warning: expected 6 chicken folders, found {len(classes)}.")
    for cls in classes:
        imgs = sorted(f for f in cls.iterdir() if f.suffix.lower() in IMG_EXTS)
        if len(imgs) < 5:
            raise SystemExit(f"{cls.name}: only {len(imgs)} images; add more (50+ per chicken recommended).")
        rng.shuffle(imgs)
        n_val = max(1, int(len(imgs) * val_frac))
        for i, img in enumerate(imgs):
            split = "val" if i < n_val else "train"
            out = dst / split / cls.name
            out.mkdir(parents=True, exist_ok=True)
            shutil.copy2(img, out / img.name)
        print(f"{cls.name}: {len(imgs) - n_val} train / {n_val} val")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data", help="folder containing one subfolder per chicken")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--base", default="yolov8n-cls.pt", help="pretrained classification weights (e.g. yolov8s-cls.pt for more accuracy)")
    ap.add_argument("--out", default="models/chicken_classifier.pt")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = Path(__file__).resolve().parent
    src = (root / args.data) if not Path(args.data).is_absolute() else Path(args.data)
    split_dir = root / "dataset_split"
    split_dataset(src, split_dir, args.val_frac, args.seed)

    model = YOLO(args.base)
    model.train(
        data=str(split_dir),
        epochs=args.epochs,
        imgsz=args.imgsz,
        project=str(root / "runs"),
        name="chicken_cls",
        exist_ok=True,
        seed=args.seed,
    )

    best = root / "runs" / "chicken_cls" / "weights" / "best.pt"
    out = root / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, out)
    print(f"\nSaved model to {out}")


if __name__ == "__main__":
    main()
