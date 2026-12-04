# Mimari Karar Kaydı (Architecture Decision Records — ADR)

Bu belge, **Futbol Görüntü Analiz ve İstatistik Projesi (BM405)** için kilitlenmiş teknik kararların tek kaynağıdır (*Single Source of Truth*).

> **Çalışma Kuralı:** Burada kilitlenen hiçbir karar keyfi olarak değiştirilmez. Bir kararın değişmesi için somut bir deneysel ölçüm veya teknik engel gösterilmesi, kullanıcının onayının alınması ve değişikliğin bu dosyaya tarihle işlenmesi zorunludur. Ölçülmemiş hiçbir performans/doğruluk iddiası kesin sonuç gibi kaydedilmez.

---

## Kilitli Kararlar Özeti

### ADR-001: Çalışma Ortamı, Dizin Yolu, Paketleme ve Yedekleme
- **Proje Yolu:** Proje **ASCII karakterli ve OneDrive dışı** bir yolda (`C:\dev\futbol-analiz`) tutulur.
  - *Gerekçe:* Windows Python 3.11 editable install (`.pth`) Türkçe karakterli yollarda import bozulmasına yol açmakta, ayrıca ~5,3 GB `.venv` ve ileride eklenecek veri/eğitim dosyaları OneDrive senkronizasyon ve dosya kilidi sorunları yaratmaktadır.
- **Ortam:** `uv` ile izole **Python 3.11** sanal ortamı (`.venv`), `pyproject.toml` + `uv.lock` kilidi ve `src/football_analytics/` paket yapısı kullanılır. PyTorch **CUDA 12.4** tekerlekleri kullanılır.
- **Bağımlılık Sabitleme:** Ultralytics sürümü sabitlenir (`ultralytics==8.4.226`), takip için gerekli `lap` paketi açıkça `pyproject.toml` bağımlılığı olarak eklenir ve paket girişinde `YOLO_AUTOINSTALL=false` ayarlanır.
- **Tekrarlanabilirlik:** Tüm rastgelelik içeren adımlar `configs/default.yaml` içindeki tek bir `seed` değerine bağlıdır.
- **Yedekleme Planı:**
  - Kaynak kod, konfigürasyonlar, ADR ve testler özel (*private*) GitHub deposunda (`https://github.com/henesclk26/futbol-goruntu-analiz`) versiyonlanır.
  - `data/` ve `weights/` Git dışındadır; bu dizinler için harici disk veya ayrı bir bulut yedek klasörü (ör. OneDrive/Google Drive altında proje klasöründen bağımsız salt-yedek klasör) kullanılır.

### ADR-002: İki Aşamalı Çevrimdışı (Offline) Pipeline Mimarisi ve Önbellek Bütünlüğü
- **Karar:** Kapsam yalnızca kayıtlı görüntü/video olduğu için boru hattı iki mantıksal aşamaya ayrılır:
  1. **Aşama 1 (Görüntü / GPU geçişi → Ara Önbellek):** Kare okuma (`CAP_PROP_POS_MSEC` tabanlı VFR-uyumlu zaman damgası + monotonluk koruması), nesne tespiti (`box, conf, cls`), kareler arası **CMC affine dönüşüm matrisi (`2×3`)**, otomatik saha anahtar noktaları (aktifse), oyuncu gövde renk özellikleri ve ReID denemeleri etkinse **ReID öznitelik vektörleri** çıkarılarak `Stage1Cache` (`.npz`, `allow_pickle=False`) dosyasına kaydedilir.
  2. **Aşama 2 (Önbellek / CPU analizi):** Oyuncu takibi, ayrı top takibi, takım sınıflandırma / iz oylaması, yumuşatılmış saha homografisi, istatistik üretimi ve görselleştirme yalnızca ara veriden (video yeniden çözülmeden veya YOLO yeniden çalışmadan) yürütülebilir.
- **Önbellek Kaynak Doğrulaması:** `Stage1Cache` başlığına girdi videosunun SHA-256 hash'i, model ağırlık dosyasının SHA-256 hash'i ile tespit ve CMC ayarları kaydedilir. Önbellek yeniden kullanılırken kaynak doğrulaması yapılır; video, ağırlık veya ayar değiştiyse eski önbellek sessizce kullanılmaz.
- **Önbellekten CMC Uygulaması:** Ultralytics `BOTSORT` görüntü verilmediğinde CMC'yi sessizce kapattığı için, önbellekteki `2×3` matrisi doğrudan Kalman durumuna uygulayan `CachedBoTSORT` alt sınıfı kullanılır; yöntem adları Ultralytics ile birebir eşlenir (`sparseOptFlow`).
- **Ölçüm Kuralı (B6):** Uçtan uca işlem hızı (hedef ≥ 15 FPS @ 1080p, RTX 4060) her zaman **decode + Aşama 1 + Aşama 2 + çıktı üretimi toplam süresi** üzerinden raporlanır.

### ADR-003: Modüller Arası Veri Sözleşmesi
- **Karar:**
  - Kare içi tespit / takım / iz verisi rapordaki işlevsel olmayan gereksinimle uyumlu olarak **`supervision.Detections`** yapısıyla taşınır (`data` alanında sabit anahtar adları kullanılır).
  - Kare zarfı, önbellek kaynak parmak izi, homografi, CMC, yörünge, istatistik ve maç sonucu gibi türetilmiş yapılar tip güvenli **`dataclass`** nesneleri (`src/football_analytics/schemas.py`) ile tanımlanır.
- **Sabit `Detections.data` Anahtarları:** `team_id` (`int`: 0, 1 veya -1), `role_id` (`int`), `color_feature` (`np.ndarray`), `reid_feature` (`np.ndarray`), `pitch_xy` (`np.ndarray`, metre).
- **Sabit Sınıf ID Eşlemesi (4 Sınıf — Dönüştürücüden Çıktıya Tek Sıra):**
  - `0: ball`
  - `1: goalkeeper`
  - `2: player`
  - `3: referee`

### ADR-004: Nesne Tespiti, Sınıf Doğrulaması ve TensorRT Politikası
- **Karar:** Ultralytics arayüzünü saran ince bir `Detector` sınıfı kullanılır; birincil model **YOLOv12s (1280 px)** olarak hedeflenir.
- **Strict Sınıf Doğrulaması:** `Detector` ağırlığı yüklediğinde `model.names` sözlüğünü `config.detection.class_names` (ADR-003 sırası) ile birebir karşılaştırır; uyuşmazlıkta (ör. yanlışlıkla 80 sınıflı COCO ağırlığı yüklenirse) hata fırlatır.
- **TensorRT Politikası:** TensorRT FP16 başlangıçta zorunlu tutulmaz. Önce FP16 PyTorch + batch çıkarımla gerçek uçtan uca FPS ölçülür; B6 (≥ 15 FPS) karşılanıyorsa Windows'ta ek derleme karmaşıklığına girilmez, yetmezse devreye alınır.
- **Veri Bölme ve 2. Aşama İnce Ayar:**
  - SoccerNet ve amatör/alt lig verisinde `train / val / test` ayrımı **mutlaka maç/video bazında** yapılır (aynı videodan ardışık kareler farklı kümelere bölünmez).
  - 2. aşama amatör ince ayarda felaket unutmayı (*catastrophic forgetting*) önlemek için SoccerNet + amatör **karma veri** ve düşük öğrenme oranı kullanılır; karışım oranı doğrulama metriklerine (B1, B2) göre belirlenir.

### ADR-005: Çoklu Nesne Takibi (Oyuncu ve Top Ayrımı) ve İz Birleştirme
- **Karar:**
  - **Oyuncular / Kaleci / Hakem:** Kamera hareketi telafili **BoT-SORT (CMC)** kullanılır (önbellekten `CachedBoTSORT`).
  - **Top:** Fiziksel dinamiği farklı olduğu için BoT-SORT'tan ayrılır; özel tek-hedefli **Ball Tracker** (ivme-duyarlı Kalman + Öklid mesafe gating + saha içi maskesi + maksimum hız limiti + kısa kayıp interpolasyonu) ile takip edilir.
  - **Offline Tracklet Stitching (İz Birleştirme):** Yalnızca katı fiziksel kurallarla uygulanır: zaman çakışması yok, aynı takım etiketi, kısa boşluk `Δt ≤ max_gap_sec`, saha koordinatında `mesafe ≤ v_max × Δt` ve belirsiz (çoklu yakın) aday varsa birleştirme yapılmaz.
- **Akademik Raporlama (B3):** ByteTrack ile adil kıyaslama için sonuçlar TrackEval (HOTA/IDSW) üzerinde üç ayrı ablasyon satırıyla raporlanır: `(1) ByteTrack`, `(2) BoT-SORT (CMC)`, `(3) BoT-SORT (CMC) + Tracklet Stitching`.

### ADR-006: Takım Sınıflandırma (Fotoğraf + Video Modu) ve Kaleci Kuralı
- **Temel Satır (Baseline) ve Karşılaştırma:** Varsayılan başlangıç konfigürasyonu vize raporunda %94 doğruluk veren kombinasyondur (**HSV, gövde `%20–60`, tam genişlik `%0–100`, yeşil maske `H: 35–85`**). Ağırlıklı CIELAB (`w_L*L*, a*, b*`), RGB, `(cos H, sin H, S, V)` ve dar x kırpımı (`%25–75`) aynı kesit kümesinde temel satırla kıyaslanarak ölçüm sonucuna göre karara bağlanır. SigLIP gibi ağır gömmeler yalnızca amatör testte renk tabanlı yöntem yetersiz kalırsa değerlendirilir.
- **Fotoğraf Modu:** İz olmadığı için bağımsız tek-kare takım sınıflandırıcı her zaman korunur.
- **Video Modu:** Küme merkezleri tüm videodan uniform örneklenen karelerden bir kez fit edilip kilitlenir; ardından iz bazında zamansal oylama (veya IDSW'ye dayanıklı kayan pencere oylaması) ile etiket kararlılığı artırılır.
- **Kaleci Takım Ataması:** Kaleciler farklı renkte forma giydiği için saha oyuncusu renk kümelemesine dahil edilmez. Her kaleci, saha `X` ekseninde (homografi yoksa görüntü `x` ekseninde) ortalama konumu bakımından kendi yarı sahasına / iki takımın saha oyuncularının ortalama `X` merkezine en yakın takıma atanır.
- **Akademik Raporlama (B4):** Kesit bazlı doğruluk (B4 tanımı) ile iz bazlı oylama sonrası doğruluk birbirine karıştırılmadan ayrı satırlarda raporlanır.

### ADR-007: Saha Kalibrasyonu (Homografi)
- **Karar:**
  - **Yedek / Hızlı Mod (Elle 4 Nokta):** Kullanıcının işaretlediği 4 bilinen saha noktasından homografi hesaplanır; sınırlı kamera hareketinde kareler arası CMC/özellik eşleştirme ile homografi ileri taşınabilir.
  - **Otomatik Mod (Anahtar Nokta):** Hazır açık futbol saha anahtar nokta veri seti/modeli üzerinden ince ayarlı keypoint tespiti + **RANSAC + eşdoğrusallık (collinearity) denetimi + zamansal yumuşatma (EMA/Kalman)** + başarısız karelerde CMC tabanlı geri düşüş (*fallback*).
  - **Saha Boyutu:** Varsayılan `105 × 68 m` olmakla birlikte amatör sahalar için arayüzden/konfigürasyondan `length_m × width_m` ayarlanabilir.
  - **Ölçüm Kuralı (B5):** Yeniden izdüşüm hatası homografi hesabına dahil edilmeyen (*hold-out*) bilinen saha noktaları üzerinde ölçülür.

### ADR-008: İstatistik Üretimi, Video Çıktısı ve Fiziksel Tutarlılık
- **Karar:**
  - Yörüngeler kesinti süresine göre segmentlere ayrılır (`≤ max_interp_gap_sec` boşluklar interpole edilir, uzun kopmalar ayrı segment işlenir) ve her segmente ayrı **Savitzky–Golay** filtresi uygulanır.
  - Kinematik aykırı değer sınırı (`max_player_speed_mps = 11.0 m/s ≈ 39.6 km/sa`) ile homografi/kutu sıçramalarının mesafe ve hızı şişirmesi engellenir.
  - Sprint tanımı: `≥ 25.0 km/sa` hızda kesintisiz en az `1.0 s`.
  - Top sahipliği: Top–oyuncu mesafesi `≤ possession_radius_m` ve en az `possession_min_frames` ardışık kare (*hysteresis*) koşuluyla belirlenir.
  - **Video Çıktı Codec'i:** Tarayıcı (Gradio) uyumluluğu için varsayılan `avc1` (H.264) kullanılır; encoder bulunmayan ortamlarda uyarı ile `mp4v`'ye düşülür.

---

## Yol Haritası (İP2–İP6 Uyumlu)
- **Faz 0 / 0.5:** Proje iskeleti, ADR, `C:\dev\futbol-analiz` taşıması, sabit bağımlılıklar, veri sözleşmeleri, `io` + `Stage1Cache`, ilk commit & private GitHub.
- **Faz 1 (İP2 — Veri):** SoccerNet-Tracking → YOLO dönüştürücü (ADR-003 sırası, iz→rol eşlemesi, kutu kırpma, görsel denetim), maç bazlı bölme, amatör kare çıkarma + SAM 3 ön etiketleme + elle düzeltme.
- **Faz 2 (İP3 — Tespit):** Strict `Detector`, eğitim/değerlendirme (B1, B2), 640 px doğrulama → 1280 px eğitim → amatör karma 2. aşama ince ayar.
- **Faz 3 (Eğitimle Paralel — CPU):** Takım sınıflandırıcı + kesit benchmark (B4), elle 4 nokta homografi + hold-out ölçümü (B5), Aşama 1 koşucusu (tespit + CMC + renk/ReID → önbellek).
- **Faz 4 (İP4 — Takip):** ByteTrack, `CachedBoTSORT` (CMC), offline *tracklet stitching*, ayrı `BallTracker`, TrackEval ile 3 ablasyon satırlı B3 ölçümü.
- **Faz 5 (İP5 — İstatistik, Anahtar Nokta & Arayüz):** Mesafe, hız, sprint, ısı haritası, top sahipliği, CSV/PNG/MP4 dışa aktarım, Gradio arayüzü ve otomatik saha anahtar nokta modeli.
- **Faz 6 (İP6 — Doğrulama):** Gerçek kliple uçtan uca test, B6 toplam FPS ölçümü ve bilinen mesafeli koşularla hız/mesafe doğrulaması.

---

## Değişiklik Günlüğü
| Tarih | ADR | Değişiklik Özeti |
| :--- | :--- | :--- |
| 2026-12-03 | ADR-001..008 | Faz 0 başlangıç kararları kilitlendi. |
| 2026-12-04 | ADR-001..008 | Faz 0.5 revizyonu: `C:\dev\futbol-analiz` yolu, `lap` & `ultralytics` sabitleme, `YOLO_AUTOINSTALL=false`, önbellek kaynak hash doğrulaması + opsiyonel `reid_feature`, `CachedBoTSORT` & `sparseOptFlow`, strict sınıf kontrolü, HSV `%20–60` temel satırı, kaleci takım kuralı, `CAP_PROP_POS_MSEC`, `avc1` codec ve 6 fazlı yol haritası eklendi. |
