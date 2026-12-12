from __future__ import annotations 
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:   # sadece tip ipucu için; çalışırken YOLO'yu yüklemez
    from visionflow.io.detector import DetectedObject, HandData

Box = tuple[int, int, int, int]   # (x1, y1, x2, y2)
Point = tuple[int, int]           # (x, y)

@dataclass
class ContactState:
    """Bir (el, nesne) çiftinin temas durumu."""
    class_name: str = ""
    candidate_since: float | None = None   # aday temas başlangıcı (sn)
    confirmed: bool = False                # 0.5 sn doldu mu?
    confirmed_since: float | None = None   # onay anı

 

@dataclass
class InteractionEvent:
    """Biten bir etkileşim (Faz 5'te CSV/SQLite'a yazılacak)."""
    hand: str
    track_id: int
    class_name: str
    start: float        # perf_counter saniyesi
    end: float
    duration: float       

def point_in_box(point: Point, box: Box) -> bool:
    x, y = point
    x1, y1, x2, y2 = box
    return x1 <= x <= x2 and y1 <= y <= y2 

def point_to_box_distance(point: Point, box: Box) -> float:
    x, y = point
    x1, y1, x2, y2 = box
    dx = max(x1 - x, 0, x - x2)   # yatayda kutunun ne kadar dışında
    dy = max(y1 - y, 0, y - y2)   # dikeyde kutunun ne kadar dışında
    return math.hypot(dx, dy)     # √(dx² + dy²)


def iou(box_a: Box, box_b: Box) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    # Kesişim kutusunun köşeleri
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0
class InteractionTracker:
    """El-nesne temaslarını debounce ile onaylar."""

    def __init__(self, pixel_threshold: float, debounce_sec: float) -> None:
        self.pixel_threshold = pixel_threshold
        self.debounce_sec = debounce_sec
        # anahtar: (el, nesne_id)  →  değer: ContactState
        self.states: dict[tuple[str, int], ContactState] = {}
        self.total_time: dict[str, float] = {}
        self.events: list[InteractionEvent] = []

    def is_candidate(self, palm: Point, box: Box) -> bool:
        return (point_in_box(palm, box)
                or point_to_box_distance(palm, box) < self.pixel_threshold)

    def update(self, hands: list[HandData], objects: list[DetectedObject],
               now: float) -> list[tuple[str, int]]:
        """Bu karenin temaslarını işler; onaylı (el, nesne_id) listesini döndürür."""
        
        touching = {(h.handedness, o.track_id): o.class_name
                    for h in hands for o in objects
                    if self.is_candidate(h.palm_center, o.bbox)}

        for key, class_name in touching.items():
            state = self.states.setdefault(key, ContactState(class_name=class_name))
            if state.candidate_since is None:
                state.candidate_since = now
            if (not state.confirmed
                    and now - state.candidate_since >= self.debounce_sec):
                state.confirmed = True
                state.confirmed_since = now

        for key in list(self.states):                 
            if key not in touching:
                self._end_contact(key, now)

        return [k for k, s in self.states.items() if s.confirmed]

    def _end_contact(self, key: tuple[str, int], now: float) -> None:
        """Teması bitirir; onaylıysa süreyi toplar ve olay üretir."""
        state = self.states.pop(key)
        if state.confirmed and state.confirmed_since is not None:
            duration = now - state.confirmed_since
            label = f"{state.class_name} #{key[1]}"
            self.total_time[label] = self.total_time.get(label, 0.0) + duration
            self.events.append(InteractionEvent(
                key[0], key[1], state.class_name,
                state.confirmed_since, now, duration))

    def finish(self, now: float) -> None:
        """Program kapanırken açık kalan temasları da kapatır."""
        for key in list(self.states):
            self._end_contact(key, now)

if __name__ == "__main__":

    box = (100, 50, 300, 200)
    print("içeride mi (150,120):", point_in_box((150, 120), box))
    print("içeride mi (350,120):", point_in_box((350, 120), box))
    print("mesafe (350,120):", point_to_box_distance((350, 120), box))
    print("mesafe (330,240):", point_to_box_distance((330, 240), box))
    print("mesafe (150,120):", point_to_box_distance((150, 120), box))
    print("IoU:", round(iou((0, 0, 100, 100), (50, 50, 150, 150)), 3))
    print("IoU ayrık:", iou((0, 0, 10, 10), (20, 20, 30, 30)))

