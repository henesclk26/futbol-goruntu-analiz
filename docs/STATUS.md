# Proje Durumu ve Devir Notu (Status & Handoff)

- **Son güncelleme:** 2026-12-04
- **Aktif klasör:** `C:\dev\futbol-analiz`
- **Uzak depo (private):** `https://github.com/henesclk26/futbol-goruntu-analiz` (`main` dalı)
- **Donanım / Ortam:** Windows 11, RTX 4060 Laptop GPU (8 GB VRAM), Python `3.11.15`, PyTorch `2.6.0+cu124`, Ultralytics `8.4.226`, `lap==0.5.14`, Supervision `0.32.3`, OpenCV `5.1.0`, Gradio `6.33.0` (`uv` `.venv`).

---

## Tamamlananlar

### Faz 0 ve Faz 0.5 (Bitti — Doğrulandı)
- [x] Kilitli mimari karar kaydı: `docs/DECISIONS.md` (ADR-001..008).
- [x] Merkezi konfigürasyon ve sınır doğrulama: `configs/default.yaml`, `src/football_analytics/config.py`.
- [x] Sabit veri sözleşmeleri: `src/football_analytics/schemas.py` (`ClassId` `0..3`, `TeamId`, `DetectionDataKey` + `REID_FEATURE`, `CacheSourceInfo`, `Stage1Cache`, `MatchAnalysis` vb.).
- [x] Girdi-çıktı ve önbellek modülü:
  - `src/football_analytics/io/media.py` (720p/FPS uyarıları, Türkçe yol desteği, VFR `CAP_PROP_POS_MSEC` zaman damgası + monoton fallback, varsayılan `avc1` / yedek `mp4v` `VideoWriter`, streaming `compute_file_sha256`).
  - `src/football_analytics/io/cache.py` (`CACHE_FORMAT_VERSION = 2`, `allow_pickle=False` `.npz`, opsiyonel `reid_feature`, `CacheSourceInfo` ve `validate_cache_source`).
- [x] Ortam taşınması ve temizlik: `C:\dev\futbol-analiz` yoluna taşındı, `PYTHONPATH` maskesi olmadan editable import doğrulandı, `YOLO_AUTOINSTALL=false` eklendi.
- [x] Test ve kalite: `16/16 pytest passed`, `ruff check` ve `ruff format --check` temiz, ilk commit GitHub `origin/main` üzerine gönderildi.

---

## Sıradaki Adım

### Faz 1 (İP2 — Veri Hazırlama)
1. SoccerNet-Tracking sekanslarını indir / hazırla (`data/` altında, Git dışı).
2. **MOT → YOLO dönüştürücüyü** yaz (`src/football_analytics/data/` veya `scripts/`):
   - Doğrudan **ADR-003 sınıf sırası**: `0: ball`, `1: goalkeeper`, `2: player`, `3: referee`.
   - `gameinfo.ini` üzerinden iz kimliği (`track_id`) → rol eşlemesi.
   - Kare dışına taşan kutuların `[0, width] × [0, height]` içine kırpılması ve geçersiz/sıfır alanlı kutuların elenmesi.
   - Görsel denetim scripti (ör. 50 rastgele kare üzerine kutu + sınıf etiketi çizip gözle kontrol).
3. Veriyi **maç/video bazında** `train / val / test` olarak böl (aynı videodan kare sızıntısı yok).
4. Amatör/alt lig videolardan kare çıkar, SAM 3 ile ön etiketle ve elle düzelt.

---

## Kalan Fazlar Özeti
- **Faz 2 (İP3 — Tespit):** Strict sınıf kontrollü `Detector`, eğitim/değerlendirme (B1, B2), 640 px hızlı doğrulama → 1280 px tam eğitim (~9,5 sa) → amatör karma 2. aşama ince ayar.
- **Faz 3 (Eğitimle Paralel — CPU):** Takım sınıflandırıcı + kesit benchmark (B4, HSV temel satır vs LAB/RGB/dar kırpım), elle 4 nokta homografi + hold-out ölçümü (B5), Aşama 1 koşucusu (tespit + CMC + renk/ReID → önbellek).
- **Faz 4 (İP4 — Takip):** ByteTrack temel ölçüm, önbellekteki CMC ile `CachedBoTSORT`, offline *tracklet stitching*, ayrı `BallTracker`, TrackEval ile 3 ablasyon satırlı HOTA/IDSW (B3).
- **Faz 5 (İP5 — İstatistik, Anahtar Nokta & Arayüz):** Segmentli Savitzky–Golay istatistikler, CSV/PNG/MP4 dışa aktarım, Gradio arayüzü, otomatik saha anahtar nokta modeli.
- **Faz 6 (İP6 — Doğrulama):** Gerçek kliple uçtan uca test, B6 toplam FPS ölçümü ve bilinen mesafeli koşularla hız/mesafe doğrulaması.
