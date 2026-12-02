from __future__ import annotations

from dataclasses import dataclass

import torch
from ultralytics import YOLO
import cv2
import mediapipe as mp

@dataclass 
class DetectedObject:

    track_id: int 
    class_name: str
    conf: float
    bbox: tuple[int, int, int, int] 
@dataclass 
class HandData:
    handedness: str
    landmarks_px: list[tuple[int, int]] 
    palm_center: tuple[int, int]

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

class HandTracker:
    def __init__(self, model_path: str = "models/hand_landmarker.task") -> None:
        base_options = mp.tasks.BaseOptions(model_asset_path=model_path)
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=2,
        )
        self.landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def detect(self, frame, timestamp_ms: int) -> list[HandData]:
        """Karedeki elleri bulur; piksel eklemleri ve avuç merkezini döndürür."""
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # VIDEO modunda timestamp_ms her çağrıda bir öncekinden büyük olmalı
        result = self.landmarker.detect_for_video(mp_image, timestamp_ms)
        hands: list[HandData] = []

        if not result.hand_landmarks:
            return hands

        for i, hand_lms in enumerate(result.hand_landmarks):
            landmarks_px = [(int(lm.x * w), int(lm.y * h)) for lm in hand_lms]
            # Avuç içi merkezi: 0 (bilek), 5, 9, 13, 17 (parmak kökleri) ortalaması
            palm_indices = (0, 5, 9, 13, 17)
            cx = sum(landmarks_px[idx][0] for idx in palm_indices) // len(palm_indices)
            cy = sum(landmarks_px[idx][1] for idx in palm_indices) // len(palm_indices)

            label = "Unknown"
            if result.handedness and i < len(result.handedness):
                label = result.handedness[i][0].category_name

            hands.append(HandData(
                handedness=label,
                landmarks_px=landmarks_px,
                palm_center=(cx, cy),
            ))
        return hands

    def close(self) -> None:
        """MediaPipe kaynağını kapatır."""
        self.landmarker.close()    