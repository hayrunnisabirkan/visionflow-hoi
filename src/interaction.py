from __future__ import annotations 
import math

Box = tuple[int, int, int, int]   # (x1, y1, x2, y2)
Point = tuple[int, int]           # (x, y)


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

if __name__ == "__main__":
    box = (100, 50, 300, 200)
    print("içeride mi (150,120):", point_in_box((150, 120), box))
    print("içeride mi (350,120):", point_in_box((350, 120), box))
    print("mesafe (350,120):", point_to_box_distance((350, 120), box))
    print("mesafe (330,240):", point_to_box_distance((330, 240), box))
    print("mesafe (150,120):", point_to_box_distance((150, 120), box))
    print("IoU:", round(iou((0, 0, 100, 100), (50, 50, 150, 150)), 3))
    print("IoU ayrık:", iou((0, 0, 10, 10), (20, 20, 30, 30)))