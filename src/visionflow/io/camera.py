import cv2 
import numpy as np

class VideoStream:
    def __init__(self, source: int | str = 0, use_dshow: bool = False) -> None:
        if isinstance(source, int) and use_dshow:
            self.cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        else:
            self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Video kaynağı açılamadı: {source}")

    def read(self) -> tuple[bool, np.ndarray | None]:
        ok, frame = self.cap.read()
        if not ok:
            return False, None
      
        return True, frame

    def release(self) -> None:
        if self.cap.isOpened():
          self.cap.release()

    def __enter__(self) -> "VideoStream":
              return self
    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
           
          self.release()