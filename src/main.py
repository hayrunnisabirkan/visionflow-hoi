import cv2
import time

from src.camera import VideoStream
from src.detector import Detector, HandTracker, draw_hands, draw_objects
CAMERA_SOURCE = 0
WINDOW_NAME = "VisionFlow-HOI"
HAND_MODEL_PATH = "models/hand_landmarker.task" 
YOLO_MODEL = "yolo11n.pt"
CONF_THRESHOLD = 0.4

def main() -> None:
    detector = Detector(YOLO_MODEL, CONF_THRESHOLD)
    hand_tracker = HandTracker(HAND_MODEL_PATH)
    start_time = time.perf_counter()
    last_ts = -1

    with VideoStream(CAMERA_SOURCE) as stream:
        prev_time = time.perf_counter()
        fps = 0.0

        while True:
            ok,frame = stream.read()
            if not ok or frame is None:
                print("Kare okunamadı, çıkılıyor.")
                break  

            now = time.perf_counter()
            dt = now - prev_time
            prev_time = now
            instant_fps = 1.0 / dt if dt > 0 else 0.0
            fps = instant_fps if fps == 0.0 else (0.9 * fps + 0.1 * instant_fps)

            timestamp_ms = int((now - start_time) * 1000)
            if timestamp_ms <= last_ts:
                timestamp_ms = last_ts +1
            last_ts = timestamp_ms
            objects = detector.detect(frame)
            hands = hand_tracker.detect(frame, timestamp_ms)

            draw_objects(frame, objects)
            draw_hands(frame, hands)
            

            cv2.putText(
                frame,
                f"FPS: {fps: .1f}",
                (15,35),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 255),
                2,
            )          

            cv2.imshow(WINDOW_NAME, frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    hand_tracker.close() 
    cv2.destroyAllWindows()

if __name__ == "__main__":  
    main()   
