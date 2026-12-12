import cv2
import time

from visionflow.io.camera import VideoStream
from visionflow.io.detector import Detector, HandTracker, draw_hands, draw_objects
from visionflow.core.interaction import InteractionTracker
from visionflow.core.workflow import WorkflowMonitor
from visionflow.io.logger import SessionLogger
CAMERA_SOURCE = 0
WINDOW_NAME = "VisionFlow-HOI"
HAND_MODEL_PATH = "models/hand_landmarker.task" 
YOLO_MODEL = "yolo11n.pt"
CONF_THRESHOLD = 0.4
PIXEL_THRESHOLD = 40 
DEBOUNCE_SEC = 0.5
IGNORED_CLASSES = {"person"}
SOP = ["bottle", "cell phone"]
ERROR_SHOW_SEC = 3.0


def main() -> None:
    detector = Detector(YOLO_MODEL, CONF_THRESHOLD)
    hand_tracker = HandTracker(HAND_MODEL_PATH)
    interaction = InteractionTracker(PIXEL_THRESHOLD, DEBOUNCE_SEC)
    workflow = WorkflowMonitor(SOP)
    logger = SessionLogger()
    seen: set[tuple[str, int]] = set()  
    error_text = ""
    error_until = 0.0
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
            for key in confirmed:
                if key in seen:
                    continue                        
                seen.add(key)
                name = interaction.states[key].class_name
                result = workflow.on_contact(name)
                if result == "error":
                    error_text = workflow.errors[-1]
                    error_until = now + ERROR_SHOW_SEC
                    logger.add("sira_hatasi", now, now, name, key[1], key[0], error_text)
                elif result == "done":
                    logger.add("tamamlandi", now, now, description="Prosedur tamamlandi")
            seen &= set(confirmed)         
            for i, (hand_name, obj_id) in enumerate(confirmed):
                state = interaction.states[(hand_name, obj_id)]
                live = now - state.confirmed_since          
                cv2.putText(frame, f"TEMAS: {hand_name} -> #{obj_id} ({live:.1f} sn)",
                            (15, 70 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0, 255, 0), 2)

            y = 80 + 30 * len(confirmed)                    
            for label, secs in interaction.total_time.items():
                cv2.putText(frame, f"{label}: {secs:.1f} sn toplam", (15, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                y += 25
            
            w = frame.shape[1]                       
            for i, name in enumerate(SOP):
                if i < workflow.step:
                    mark, color = "[x]", (0, 200, 0)       
                elif i == workflow.step:
                    mark, color = "[>]", (0, 255, 255)      
                else:
                    mark, color = "[ ]", (200, 200, 200)    
                cv2.putText(frame, f"{mark} {i + 1}. {name}", (w - 260, 35 + 30 * i),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            if workflow.done:
                cv2.putText(frame, "PROSEDUR TAMAMLANDI", (w - 300, 35 + 30 * len(SOP)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            if now < error_until:                     # hata 3 sn ekranda kalır
                cv2.putText(frame, error_text, (15, frame.shape[0] - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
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
    for ev in interaction.events:                   
        logger.add_interaction(ev)
    print("CSV kaydedildi:", logger.write_csv())   
    print("SQLite kaydedildi:", logger.write_sqlite())
    print("Nesne toplamları (SQL):")
    for obj, secs in logger.object_totals():
        print(f"  {obj}: {secs} sn")      
    print("\n--- Oturum özeti ---")
    for label, secs in interaction.total_time.items():
        print(f"{label}: {secs:.1f} sn")
    print(f"Toplam etkileşim olayı: {len(interaction.events)}")
    print(f"Prosedür: {workflow.step}/{len(SOP)} adım"
          f"{' - TAMAMLANDI' if workflow.done else ''}")
    print(f"Sıra hataları: {len(workflow.errors)}")
    for err in workflow.errors:
        print("  ", err)
    hand_tracker.close() 
    cv2.destroyAllWindows()

if __name__ == "__main__":  
    main()   
