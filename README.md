# Futbol Görüntü Analiz ve İstatistik Projesi (BM405)

Tek kameradan (≥720p) kaydedilmiş maç veya antrenman görüntülerinden oyuncu/top tespiti, takım ayrımı, saha kalibrasyonu, çoklu nesne takibi, fiziksel/taktik istatistikler ve 2B diziliş haritası üreten modüler bilgisayarlı görü yazılımı.

## Mimari Kararlar
Tüm kilitli tasarım kararları [`docs/DECISIONS.md`](docs/DECISIONS.md) dosyasında tutulur.

## Kurulum (`uv` — ASCII / OneDrive Dışı Yol)
Proje Türkçe karakter içermeyen, OneDrive dışı bir yolda (`C:\dev\futbol-analiz`) çalıştırılır:
```powershell
uv sync --dev
uv run python scripts/check_env.py
uv run pytest
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
```

## Paket Yapısı
- `configs/default.yaml` — Merkezi parametre dosyası
- `docs/DECISIONS.md` — Mimari Karar Kaydı (ADR)
- `src/football_analytics/`
  - `config.py` — Konfigürasyon yükleyici ve doğrulayıcı
  - `schemas.py` — Modüller arası sabit veri sözleşmeleri
  - `io/` — Video/fotoğraf girdi doğrulama, VFR kare akışı, video yazıcı ve Aşama 1 önbellek
  - `detection/` — Nesne tespiti (Ultralytics YOLO, strict sınıf doğrulaması)
  - `team/` — Takım sınıflandırma (tek-kare + iz bazlı oylama + kaleci kuralı)
  - `calibration/` — Saha homografisi (elle 4 nokta + otomatik anahtar nokta)
  - `tracking/` — Oyuncu takibi (ByteTrack / CachedBoTSORT) ve özel top takipçisi
  - `stats/` — Mesafe, hız, sprint, ısı haritası ve top sahipliği
  - `viz/` — 2B saha haritası ve video/kare görselleştirme
  - `ui/` — Gradio web arayüzü
- `tests/` — `pytest` birim ve entegrasyon testleri
