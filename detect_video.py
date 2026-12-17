"""Overlay named boxes on a video wherever one of the trained chickens is recognized.

Stage 1: a pretrained YOLO detector finds birds (COCO class 'bird') in each frame.
Stage 2: the classifier from train.py identifies which chicken each crop is.

Usage:
    python detect_video.py input.mp4 --output annotated.mp4
    python detect_video.py 0                 # webcam, live preview (press q to quit)
"""
import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

BIRD_CLASS = 14  # COCO 'bird'
PALETTE = [(60, 76, 231), (113, 204, 46), (219, 152, 52), (15, 196, 241), (182, 89, 155), (156, 188, 26)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="video file path, or camera index like 0")
    ap.add_argument("--output", default=None, help="write annotated video here (e.g. annotated.mp4)")
    ap.add_argument("--classifier", default="models/chicken_classifier.pt")
    ap.add_argument("--detector", default="yolov8n.pt", help="pretrained detector (yolov8s.pt etc. for accuracy)")
    ap.add_argument("--det-conf", type=float, default=0.25, help="min confidence to treat a box as a bird")
    ap.add_argument("--cls-conf", type=float, default=0.60, help="min confidence to label as a known chicken")
    ap.add_argument("--no-show", action="store_true", help="don't open a preview window")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent
    cls_path = root / args.classifier
    if not cls_path.exists():
        raise SystemExit(f"{cls_path} not found. Run train.py first.")

    detector = YOLO(args.detector)
    classifier = YOLO(str(cls_path))
    names = classifier.names
    color_for = {i: PALETTE[i % len(PALETTE)] for i in names}

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {args.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if args.output:
        writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        det = detector(frame, classes=[BIRD_CLASS], conf=args.det_conf, verbose=False)[0]
        for box in det.boxes.xyxy.cpu().numpy().astype(int):
            x1, y1, x2, y2 = box
            x1, y1 = max(x1, 0), max(y1, 0)
            x2, y2 = min(x2, w), min(y2, h)
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            probs = classifier(crop, verbose=False)[0].probs
            idx, conf = int(probs.top1), float(probs.top1conf)
            if conf < args.cls_conf:
                continue  # a bird, but not confidently one of our 6

            color = color_for[idx]
            label = f"{names[idx]} {conf:.0%}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            top = max(y1 - th - base - 4, 0)
            cv2.rectangle(frame, (x1, top), (x1 + tw + 6, top + th + base + 4), color, -1)
            cv2.putText(frame, label, (x1 + 3, top + th + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        if writer:
            writer.write(frame)
        if not args.no_show:
            cv2.imshow("Chicken recognizer (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if writer:
        writer.release()
        print(f"Saved {args.output}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
