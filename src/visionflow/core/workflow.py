from __future__ import annotations


class WorkflowMonitor:
    """SOP adımlarının doğru sırayla yapılıp yapılmadığını denetler (FSM)."""

    def __init__(self, sop: list[str]) -> None:
        self.sop = sop
        self.step = 0                        
        self.errors: list[str] = []        

    @property
    def done(self) -> bool:
        return self.step >= len(self.sop)

    @property
    def expected(self) -> str | None:
        return None if self.done else self.sop[self.step]

    def on_contact(self, class_name: str) -> str:
        """Onaylı bir temas gelince durumu günceller; sonucu döndürür."""
        if self.done or class_name not in self.sop:
            return "ignored"                 # prosedür bitti ya da SOP dışı nesne
        if class_name == self.expected:
            self.step += 1                   # doğru adım → sonraki duruma geç
            return "done" if self.done else "ok"
        msg = f"Sira hatasi: {class_name} (beklenen: {self.expected})"
        self.errors.append(msg)
        return "error"                      


if __name__ == "__main__":
    wf = WorkflowMonitor(["bottle", "cup", "cell phone"])
    for obj in ["cup", "bottle", "book", "cup", "cell phone"]:
        print(f"{obj:12} -> {wf.on_contact(obj):8} step={wf.step}")
    print("Hatalar:", wf.errors)