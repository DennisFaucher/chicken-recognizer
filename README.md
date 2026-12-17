# Chicken Recognizer

Identifies individual chickens in video and draws a labeled box (with the chicken's name) around each one.

A pretrained YOLO detector finds "bird" boxes; each crop is then classified by a model you train on your own photos. Birds the classifier isn't confident about are left unboxed.

<img width="863" height="488" alt="image" src="https://github.com/user-attachments/assets/cd742bad-1251-4ab3-bb3e-5eafdb34c1b9" />


## Setup (with [uv](https://docs.astral.sh/uv/))

```bash
git clone https://github.com/DennisFaucher/chicken-recognizer.git
cd chicken-recognizer
uv sync
```

`uv sync` creates `.venv` and installs the locked dependencies. Prefix commands with `uv run` (no manual venv activation needed).

## 1. Organize your training images

Put **one folder per chicken** inside `data/`. The folder name becomes the label shown on the video.

```
data/
├── Bo/
│   ├── img_001.jpg
│   ├── img_002.jpg
│   └── ...
├── Kielyr/
├── Nai/
├── Relian/
├── Vespyr/
└── Zaja/
```

Tips:
- Folder names = chicken names (case and spelling are used as-is).
- Supported formats: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`.
- Aim for 50+ varied photos per chicken (angles, lighting, backgrounds), with a similar count in each folder.
- Crop tightly around a single chicken when you can; one chicken per image.
- Don't pre-split into train/val; `train.py` does an 80/20 split for you.
- Image contents of `data/` are git-ignored, so your photos are never committed.

## 2. Train

```bash
uv run train.py --data data --epochs 30
```

Writes `models/chicken_classifier.pt`.

## 3. Run on video

```bash
uv run detect_video.py my_video.mp4 --output annotated.mp4
uv run detect_video.py 0          # webcam, press q to quit
```

Tune `--cls-conf` (default `0.60`) to be stricter or looser about naming a chicken.

## Without uv

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## License

[MIT](LICENSE)
