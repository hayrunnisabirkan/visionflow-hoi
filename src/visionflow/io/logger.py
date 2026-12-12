from __future__ import annotations

import csv
import sqlite3
import time
from datetime import datetime
from pathlib import Path

from visionflow.core.interaction import InteractionEvent

FIELDS = ["oturum_id", "olay_tipi", "nesne", "track_id", "el",
          "baslangic", "bitis", "sure_sn", "aciklama"]


class SessionLogger:
    """Oturumdaki olayları toplar ve CSV'ye yazar."""

    def __init__(self, out_dir: str = "outputs") -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(exist_ok=True)             
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.t0 = time.perf_counter()                  # oturumun 0. saniyesi
        self.rows: list[dict] = []

    def add(self, event_type: str, start: float, end: float, obj: str = "",
            track_id: int | str = "", hand: str = "", description: str = "") -> None:
        """start/end perf_counter saniyesi; oturum başına göre kaydedilir."""
        self.rows.append({
            "oturum_id": self.session_id,
            "olay_tipi": event_type,
            "nesne": obj,
            "track_id": track_id,
            "el": hand,
            "baslangic": round(start - self.t0, 2),
            "bitis": round(end - self.t0, 2),
            "sure_sn": round(end - start, 2),
            "aciklama": description,
        })

    def add_interaction(self, ev: InteractionEvent) -> None:
        self.add("etkilesim", ev.start, ev.end, ev.class_name, ev.track_id, ev.hand)

    def write_csv(self, filename: str = "session_report.csv") -> Path:
        path = self.out_dir / filename
        new_file = not path.exists()
        with path.open("a", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            if new_file:
                writer.writeheader()                  
            writer.writerows(sorted(self.rows, key=lambda r: r["baslangic"]))
        return path
    def write_sqlite(self, filename: str = "sessions.db") -> Path:
        path = self.out_dir / filename
        conn = sqlite3.connect(path)
        with conn:                                    
            conn.execute(
                "CREATE TABLE IF NOT EXISTS events ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, oturum_id TEXT, "
                "olay_tipi TEXT, nesne TEXT, track_id TEXT, el TEXT, "
                "baslangic REAL, bitis REAL, sure_sn REAL, aciklama TEXT)")
            conn.executemany(
                "INSERT INTO events (oturum_id, olay_tipi, nesne, track_id, el, "
                "baslangic, bitis, sure_sn, aciklama) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",         
                [tuple(r[f] for f in FIELDS) for r in self.rows])
        conn.close()
        return path

    def object_totals(self, filename: str = "sessions.db") -> list[tuple[str, float]]:
        """Bu oturumda nesne başına toplam etkileşim süresi."""
        conn = sqlite3.connect(self.out_dir / filename)
        rows = conn.execute(
            "SELECT nesne, ROUND(SUM(sure_sn), 2) FROM events "
            "WHERE oturum_id = ? AND olay_tipi = 'etkilesim' "
            "GROUP BY nesne ORDER BY 2 DESC", (self.session_id,)).fetchall()
        conn.close()
        return rows


if __name__ == "__main__":
    log = SessionLogger()
    t = log.t0
    log.add("sira_hatasi", t + 1.0, t + 1.0, "cup", 4, "Right", "Sira hatasi: cup")
    log.add_interaction(InteractionEvent("Right", 3, "bottle", t + 2.0, t + 4.5, 2.5))
    print("Yazıldı:", log.write_csv("test_report.csv"))
    print("Yazıldı:", log.write_sqlite("test.db"))
    print("Nesne toplamları:", log.object_totals("test.db"))
