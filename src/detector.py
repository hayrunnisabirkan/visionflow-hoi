from __future__ import annotations

from dataclasses import dataclass

import torch
from ultralytics import YOLO

@dataclass 
class DetectedObject:

    track_id: int 
    class_name: str
    conf: float
    bbox: tuple[int, int, int, int] 

class Detector:
    def __init__(self, model_name: str = "yolo11n.pt",
conf_threshold: float = 0.4) -> None:
        self.conf_threshold = conf_threshold

        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.model = YOLO(model_name) 
        print(f"Model yüklendi: {model_name} | Cihaz: {self.device}")

    def detect(self, frame) -> list[DetectedObject]:
        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False, 
            conf=self.conf_threshold,
            device=self.device,
        ) 
        detections: list[DetectedObject] = []
        result = results[0]

        if result.boxes is None or result.boxes.id is None:
            return detections
        
        ids = result.boxes.id.cpu().numpy().astype(int)
        boxes = result.boxes.xyxy.cpu().numpy().astype(int)
        confs = result.boxes.conf.cpu().numpy()
        clss = result.boxes.cls.cpu().numpy().astype(int)

        for tid, box, conf, cls in zip(ids, boxes, confs, clss):
            detections.append(DetectedObject(
                track_id=int(tid),
                class_name=self.model.names[cls],
                conf=float(conf),
                bbox=(int(box[0]), int(box[1]), int(box[2]), int(box[3])),
            ))
        return detections      