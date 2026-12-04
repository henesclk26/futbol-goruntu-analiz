# Proje Çalışma Kuralları — Futbol Görüntü Analiz ve İstatistik Projesi (BM405)

Bu dosya, proje kökünde otomatik yüklenen ajan talimatıdır.

## 1. Tek Doğru Kaynak (Tutarlılık Kuralı)
- İşe başlamadan önce mutlaka [`docs/DECISIONS.md`](docs/DECISIONS.md) (ADR-001..008) ve [`docs/STATUS.md`](docs/STATUS.md) dosyalarını oku.
- `docs/DECISIONS.md` içindeki kilitli kararları **keyfi olarak değiştirme**. Bir karar yalnızca somut bir ölçüm veya teknik engel gösterilip **kullanıcı onayı alınarak** değiştirilir ve değişiklik `docs/DECISIONS.md` değişiklik günlüğüne tarihle işlenir.
- **Ölçülmemiş rakam/vaat yok:** Deneyip ölçmediğin hiçbir doğruluk, mAP, HOTA, IDSW veya FPS rakamını tahmin/garanti gibi sunma.

## 2. Ortam ve Kod Disiplini
- **Proje yolu:** `C:\dev\futbol-analiz` (ASCII, OneDrive dışı).
- **Ortam:** `uv` ile izole Python `3.11` (`.venv`), PyTorch `2.6.0+cu124`, sabit `ultralytics==8.4.226`, `lap`, `YOLO_AUTOINSTALL=false`.
- **Sabit 4 Sınıf Sırası (ADR-003):** `0: ball`, `1: goalkeeper`, `2: player`, `3: referee`.
- **Modül Sözleşmesi:** Kare içi tespit/takım/iz verisi `supervision.Detections`, türetilmiş yapılar `src/football_analytics/schemas.py` içindeki `dataclass`'larla taşınır.
- **Takım Ayrımı Temel Satırı:** Vize raporundaki `%94` kombinasyonu (`hsv`, gövde `%20–60`, yeşil maske `H: 35–85`) varsayılan temel satırdır; değişiklikler bu satıra karşı ölçülerek yapılır.
- **Veri Bölme:** SoccerNet ve amatör veride `train / val / test` ayrımı mutlaka **maç/video bazında** yapılır.

## 3. Her Değişiklik Sonrası Doğrulama ve Kayıt
Her anlamlı adımdan sonra şunları çalıştır ve geçmeden teslim etme:
```powershell
.venv\Scripts\pytest.exe
.venv\Scripts\ruff.exe check src tests scripts
.venv\Scripts\ruff.exe format --check src tests scripts
```
- Bir faz veya alt görev tamamlandığında [`docs/STATUS.md`](docs/STATUS.md) dosyasını güncelle ve Git commit / push öner.
- Türkçe, özlü ve net iletişim kur.
