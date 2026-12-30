from __future__ import annotations

from dataclasses import dataclass
from typing import List

from PIL import Image

COCO_CAT = 15
COCO_DOG = 16
_LABELS = {COCO_CAT: "cat", COCO_DOG: "dog"}


@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    box: tuple
    area: float
    area_frac: float


class AnimalDetector:
    def __init__(self, weights: str = "yolov8n.pt", conf: float = 0.25,
                 iou: float = 0.7, imgsz: int = 640, device: str = "cpu"):

        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = device

    def detect(self, image: Image.Image) -> List[Detection]:
        image = image.convert("RGB")
        width, height = image.size
        results = self.model.predict(
            image,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            classes=[COCO_CAT, COCO_DOG],
            agnostic_nms=True,
            device=self.device,
            verbose=False,
        )
        detections: List[Detection] = []
        for box in results[0].boxes:
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            detections.append(Detection(
                label=_LABELS[int(box.cls[0])],
                score=float(box.conf[0]),
                box=(x1, y1, x2, y2),
                area=area,
                area_frac=area / float(width * height),
            ))
        detections.sort(key=lambda d: d.area, reverse=True)
        return detections

    @staticmethod
    def crop(image: Image.Image, detection: Detection,
             margin: float = 0.10) -> Image.Image:
        image = image.convert("RGB")
        width, height = image.size
        x1, y1, x2, y2 = detection.box
        dx = (x2 - x1) * margin
        dy = (y2 - y1) * margin
        left = max(0, int(round(x1 - dx)))
        top = max(0, int(round(y1 - dy)))
        right = min(width, int(round(x2 + dx)))
        bottom = min(height, int(round(y2 + dy)))

        right = max(right, left + 1)
        bottom = max(bottom, top + 1)
        return image.crop((left, top, right, bottom))


if __name__ == "__main__":
    import argparse
    import time

    parser = argparse.ArgumentParser(description="Quick detector test")
    parser.add_argument("images", nargs="+", help="image files")
    parser.add_argument("--weights", default="yolov8n.pt")
    args = parser.parse_args()

    detector = AnimalDetector(weights=args.weights)
    for path in args.images:
        img = Image.open(path).convert("RGB")
        start = time.perf_counter()
        dets = detector.detect(img)
        ms = (time.perf_counter() - start) * 1000
        print(f"{path}: {len(dets)} cat/dog detection(s), {ms:.0f} ms")
        for d in dets:
            print(f"   {d.label} score={d.score:.2f} "
                  f"area_frac={d.area_frac:.2f} box={tuple(round(v) for v in d.box)}")
