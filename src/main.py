import cv2
import time

from src.camera import VideoStream
from src.detector import Detector, HandTracker, draw_hands, draw_objects
from src.interaction import InteractionTracker
CAMERA_SOURCE = 0
WINDOW_NAME = "VisionFlow-HOI"
HAND_MODEL_PATH = "models/hand_landmarker.task" 
YOLO_MODEL = "yolo11n.pt"
CONF_THRESHOLD = 0.4
PIXEL_THRESHOLD = 40 
DEBOUNCE_SEC = 0.5
IGNORED_CLASSES = {"person"}


def main() -> None:
    detector = Detector(YOLO_MODEL, CONF_THRESHOLD)
    hand_tracker = HandTracker(HAND_MODEL_PATH)
    interaction = InteractionTracker(PIXEL_THRESHOLD, DEBOUNCE_SEC)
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
            objects = [o for o in objects if o.class_name not in IGNORED_CLASSES]

            hands = hand_tracker.detect(frame, timestamp_ms)

            draw_objects(frame, objects)
            draw_hands(frame, hands)
            confirmed = interaction.update(hands, objects, now)          
            for i, (hand_name, obj_id) in enumerate(confirmed):
                state = interaction.states[(hand_name, obj_id)]
                live = now - state.confirmed_since           # şu anki temas süresi
                cv2.putText(frame, f"TEMAS: {hand_name} -> #{obj_id} ({live:.1f} sn)",
                            (15, 70 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0, 255, 0), 2)

            y = 80 + 30 * len(confirmed)                     # temas satırlarının altı
            for label, secs in interaction.total_time.items():
                cv2.putText(frame, f"{label}: {secs:.1f} sn toplam", (15, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                y += 25
            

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
    interaction.finish(time.perf_counter())            
    print("\n--- Oturum özeti ---")
    for label, secs in interaction.total_time.items():
        print(f"{label}: {secs:.1f} sn")
    print(f"Toplam etkileşim olayı: {len(interaction.events)}")
    hand_tracker.close() 
    cv2.destroyAllWindows()

if __name__ == "__main__":  
    main()   
