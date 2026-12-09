# VisionFlow-HOI

Kamera görüntüsünde masadaki nesneleri ve elleri takip eden, elin hangi nesneye ne kadar süre dokunduğunu ölçen, tanımlı bir iş sırasının (SOP) doğru uygulanıp uygulanmadığını denetleyen ve oturum sonunda CSV + SQLite raporu üreten bir el-nesne etkileşimi (Human-Object Interaction) sistemi.

<!-- ![Demo](assets/demo.gif) -->

## Özellikler
- **Nesne tespiti ve takibi:** YOLO11 + ByteTrack (kalıcı ID, GPU destekli)
- **El takibi:** MediaPipe HandLandmarker (21 eklem, avuç merkezi)
- **Temas tespiti:** kutu içinde nokta / kutuya mesafe + 0.5 sn debounce
- **Süre ölçümü:** nesne başına canlı ve toplam etkileşim süresi
- **İş akışı denetimi:** sonlu durum makinesi (FSM) ile sıra hatası uyarısı
- **Raporlama:** `outputs/session_report.csv` ve `outputs/sessions.db`

## Mimari
```
Kamera ──► VideoStream ──► Detector (YOLO + ByteTrack) ──┐
           (camera.py)     HandTracker (MediaPipe)  ─────┤ (detector.py)
                                                         ▼
                                  InteractionTracker (interaction.py)
                                  temas + debounce + süre + olaylar
                                                         ▼
                                  WorkflowMonitor (workflow.py)
                                  SOP sırası, sıra hatası, tamamlandı
                                                         ▼
                                  SessionLogger (logger.py) ──► CSV + SQLite
```

## Kurulum
```bash
python -m venv .venv
.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
# PyTorch: https://pytorch.org adresindeki seçiciden CUDA sürümüne uygun komutla kurun
pip install -r requirements.txt
```
El modelini indirip `models/` klasörüne koyun:
[hand_landmarker.task](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task)

YOLO ağırlıkları (`yolo11n.pt`) ilk çalıştırmada otomatik iner.

## Kullanım
```bash
python -m src.main
```
- Varsayılan SOP: `bottle → cup → cell phone` (`src/main.py` içindeki `SOP` sabiti)
- Çıkış: görüntü penceresindeyken `q`
- Ayarlar `src/main.py`'nin başında: `PIXEL_THRESHOLD`, `DEBOUNCE_SEC`, `CONF_THRESHOLD`, `SOP`

## Çıktılar
| Dosya | İçerik |
|---|---|
| `outputs/session_report.csv` | oturum_id, olay_tipi, nesne, track_id, el, başlangıç, bitiş, süre_sn, açıklama |
| `outputs/sessions.db` | aynı bilgiler, `events` tablosu (SQL ile sorgulanabilir) |

## Bilinen sınırlamalar
- El nesneyi tamamen kapatırsa YOLO nesneyi kaybedebilir; ByteTrack yeni ID verebilir (SQL özeti nesne adına göre topladığı için toplam süre etkilenmez).
- MediaPipe CPU'da çalışır; RTX 4060'ta tüm sistem ~13 FPS.

## Teknolojiler
Python 3.12 · OpenCV · Ultralytics YOLO11 · ByteTrack · MediaPipe Tasks · PyTorch (CUDA) · SQLite