<div align="center">

# 🚌 Transit Security System
### Akıllı Toplu Taşıma Emniyet ve Güvenlik Analiz Sistemi

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-FF6B35?style=for-the-badge&logo=pytorch&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-FaceMesh-0F9D58?style=for-the-badge&logo=google&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5.x-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)

<br/>

> **Asis Elektronik / Akıllı Ulaşım Sistemleri** saha problemlerini hedef alan, üretim kalitesinde, çift kanallı bilgisayarlı görü sistemi.
> Gerçek zamanlı **yolcu sayımı** ve **sürücü yorgunluk/dikkat analizi** tek bir kontrol panelinde.

</div>

---

## 📋 İçindekiler

- [Proje Hakkında](#-proje-hakkında)
- [Sistem Mimarisi](#-sistem-mimarisi)
- [Modüller](#-modüller)
  - [Kanal 1: Yolcu Sayım Modülü](#kanal-1-yolcu-sayım--yoğunluk-modülü)
  - [Kanal 2: Sürücü Güvenlik Modülü](#kanal-2-sürücü-güvenlik--yorgunluk-modülü)
- [Kullanılan Teknolojiler](#-kullanılan-teknolojiler)
- [Edge AI Optimizasyonları](#-edge-ai-optimizasyonları)
- [Kurulum](#-kurulum)
- [Kullanım](#-kullanım)
- [Proje Yapısı](#-proje-yapısı)
- [Konfigürasyon](#-konfigürasyon)
- [Demo](#-demo)

---

## 🎯 Proje Hakkında

Bu proje, şehir içi toplu taşıma araçlarındaki iki kritik operasyonel problemi — **yolcu sayımı** ve **sürücü yorgunluk tespiti** — uçtan uca yapay zeka ile çözmek amacıyla geliştirilmiştir.

### Çözdüğü Sahada Problemler

| Problem | Mevcut Durum | Bu Sistemin Çözümü |
|---------|-------------|-------------------|
| Yolcu sayımı | Manuel veya manyetik kapılar | YOLOv8 + ByteTrack ile yön bazlı otomatik sayım |
| Doluluk takibi | Gerçek zamanlı veri yok | Anlık kapasiye ölçümü ve dashboard yayını |
| Sürücü yorgunluğu | Reaktif (kaza sonrası) | MediaPipe + EAR ile proaktif uyarı sistemi |
| Dikkat dağınıklığı | Tespit edilemiyor | solvePnP kafa açısı analizi ile 3 saniyede alarm |

---

## 🏗️ Sistem Mimarisi

```
┌─────────────────────────────────────────────────────────────┐
│                   ÇIFT KANALLI VIDEO AKIŞI                  │
│              (USB Kamera / IP Kamera / Video Dosyası)        │
└──────────────────────────┬──────────────────────────────────┘
                           │
           ┌───────────────┴───────────────┐
           ▼                               ▼
┌─────────────────────┐         ┌─────────────────────┐
│  KANAL 1: KABİN     │         │  KANAL 2: SÜRÜCÜ    │
│  (Yolcu Sayımı)     │         │  (Güvenlik Analizi)  │
│                     │         │                      │
│  YOLOv8n (Tespit)   │         │  MediaPipe FaceMesh  │
│       ↓             │         │    (468 Landmark)    │
│  ByteTrack (Takip)  │         │         ↓            │
│       ↓             │         │  EAR · MAR · solvePnP│
│  LineZone (Sayım)   │         │         ↓            │
│       ↓             │         │  Temporal Durum FSM  │
│  in_count/out_count │         │  (Yanlış alarm önleme)│
└─────────┬───────────┘         └──────────┬──────────┘
          │                                │
          └───────────────┬────────────────┘
                          ▼
          ┌───────────────────────────────┐
          │     STREAMLIT DASHBOARD       │
          │  • Canlı Video Akışı (2 Kanal)│
          │  • KPI Metrik Kartları        │
          │  • Dinamik Eşik Ayarları      │
          │  • Renkli Alarm Sistemi       │
          └───────────────────────────────┘
```

---

## 📦 Modüller

### Kanal 1: Yolcu Sayım & Yoğunluk Modülü

**Dosya:** [`src/passenger_counter.py`](src/passenger_counter.py)

Otobüs kapısına sanal bir çizgi çizilir. Bu çizgiyi geçen her yolcu yönüne göre otomatik sayılır.

#### Çalışma Prensibi

```
Video Frame
    │
    ▼
YOLOv8n ──► class=0 (Person) filtresi
    │
    ▼
ByteTrack ──► Her kişiye benzersiz ID atanır
    │          (Aynı kişiyi 2 kez saymayı önler)
    ▼
LineZone ──► Çizgi geçiş yönü tespit edilir
    │         ┌─ Aşağı geçiş → IN +1
    │         └─ Yukarı geçiş → OUT +1
    ▼
Metrikler: in_count, out_count, occupancy
```

#### Neden ByteTrack?

Basit YOLOv8 tespiti sahada başarısız olur çünkü:
- Yolcu anlık olarak tespit alanından çıkabilir (okluded)
- Bant genişliği değişimlerinde tespit kaybı yaşanır
- Işık koşulları sürekli değişir (kapı açılması vb.)

ByteTrack, **Kalman filtresi** kullanarak kayıp karelerde ID'yi korur ve çift saymayı engeller.

---

### Kanal 2: Sürücü Güvenlik & Yorgunluk Modülü

**Dosya:** [`src/driver_monitor.py`](src/driver_monitor.py)

MediaPipe Face Mesh ile sürücünün yüzünden **468 adet 3D landmark noktası** çıkarılır. Bu noktalara 3 farklı analiz uygulanır.

#### Analiz 1 — EAR (Eye Aspect Ratio)

```
        p2 ──── p3
       /            \
     p1              p4
       \            /
        p6 ──── p5

EAR = (||p2-p6|| + ||p3-p5||) / (2 × ||p1-p4||)

EAR > 0.22  →  Gözler Açık  ✅
EAR < 0.22  →  Göz Kapandı  ⏱️
EAR < 0.22 && süre > 2s  →  🚨 UYKULU SÜRÜCÜ ALARMI
```

#### Analiz 2 — MAR (Mouth Aspect Ratio)

```
MAR = ||üst_dudak - alt_dudak|| / ||sol_köşe - sağ_köşe||

MAR > 0.55 && süre > 3s  →  ⚠️ ESNEME UYARISI
```

#### Analiz 3 — Head Pose (Kafa Açısı)

Standart 3D antropolojik yüz modeli kullanılarak `cv2.solvePnP` ile kamera kalibrasyonu gerektirmeden **Yaw, Pitch, Roll** açıları hesaplanır:

```python
# 3D Model Noktaları (mm cinsinden)
model_points = [
    (0.0, 0.0, 0.0),          # Burun ucu
    (0.0, -330.0, -65.0),     # Çene
    (-225.0, 170.0, -135.0),  # Sol göz dış köşe
    (225.0, 170.0, -135.0),   # Sağ göz dış köşe
    (-150.0, -150.0, -125.0), # Sol ağız köşe
    (150.0, -150.0, -125.0),  # Sağ ağız köşe
]

success, rvec, tvec = cv2.solvePnP(model_points, image_points,
                                    camera_matrix, dist_coeffs,
                                    flags=cv2.SOLVEPNP_ITERATIVE)
```

```
|Yaw|   > 25°  &&  süre > 3s  →  ⚠️ DİKKAT DAĞINIKLIĞI
|Pitch| > 18°  &&  süre > 3s  →  ⚠️ DİKKAT DAĞINIKLIĞI
```

#### Temporal Durum Makinesi (Yanlış Alarm Önleme)

```
     EAR düşük?
          │
    ┌─────▼──────┐    HAYIR    ┌─────────────┐
    │ Timer başlat│───────────►│ Timer Sıfırla│
    └─────┬───────┘            └─────────────┘
          │ EVET
          ▼
    Süre > eşik?
          │
    ┌─────▼──────┐    HAYIR    ┌────────────────┐
    │ 🚨 ALARM!  │◄────────────│ Beklemeye devam│
    └────────────┘             └────────────────┘
```

Normal göz kırpması (~150-400ms) alarm tetiklemez. Sadece **uzun süreli kapanma** alarm üretir.

---

## 🛠️ Kullanılan Teknolojiler

| Kütüphane | Versiyon | Kullanım Amacı |
|-----------|---------|----------------|
| `opencv-python` | 5.x | Kamera akışı, frame işleme, çizim |
| `ultralytics` | 8.4+ | YOLOv8 insan tespiti |
| `supervision` | 0.29+ | ByteTrack takip, LineZone sayım, annotator |
| `mediapipe` | 0.10+ | Face Mesh (Tasks API), 468 landmark |
| `streamlit` | 1.59+ | Canlı kontrol paneli |
| `pyyaml` | 6.x | Konfigürasyon dosyası yönetimi |
| `numpy` | 2.x | Matris ve vektör işlemleri |

---

## ⚡ Edge AI Optimizasyonları

Bu sistem, şehir içi araçlarda kullanılan **Nvidia Jetson Nano / Xavier / Orin** gibi kenar cihazlarda çalışacak şekilde tasarlanmıştır.

### 1. TensorRT Export (FP16)

```bash
# YOLOv8 modelini TensorRT formatına dönüştür
yolo export model=yolov8n.pt format=engine half=True device=0

# Ana kodda kullanım (sadece model yolunu değiştir)
# config.yaml içinde:
# yolo_model: "yolov8n.engine"
```

Jetson Xavier'de FP16 TensorRT ile **3-4x FPS artışı** sağlanır.

### 2. INT8 Quantization (Bellek Optimizasyonu)

```bash
# Kalibrasyon verisi ile INT8 export
yolo export model=yolov8n.pt format=engine int8=True data=coco128.yaml
```

FP32 → INT8 ile **%75 bellek tasarrufu** sağlanır. 2GB RAM kısıtlı Jetson Nano'da kritik öneme sahiptir.

### 3. Frame Skipping Stratejisi

```python
# Her kareyi işlemek yerine belirli aralıklarla YOLO koştur
if frame_idx % 2 == 0:          # 30 FPS akışta 15 FPS YOLO
    detections = model(frame)
else:
    detections = tracker.update_only()  # Sadece Kalman tahmini
```

### 4. Multi-Threading Pipeline

```
Thread 1: Kamera okuma (I/O bound)
Thread 2: YOLO + Tracking (CPU/GPU bound)
Thread 3: Dashboard render (UI thread)
```

---

## 🚀 Kurulum

### Gereksinimler

- Python 3.10+
- CUDA 11.8+ (GPU kullanımı için, opsiyonel)

### Adım 1: Repoyu Klonla

```bash
git clone https://github.com/themaden/transit-security-systemm.git
cd transit-security-systemm
```

### Adım 2: Kütüphaneleri Kur

```bash
pip install -r requirements.txt
```

### Adım 3: Test Varlıklarını Hazırla

Bu komut, internet bağlantısı gerektirmeden OpenCV ile programatik olarak test videoları ve MediaPipe modelini indirir:

```bash
python scripts/download_assets.py
```

### Adım 4: Sistemi Başlat

```bash
streamlit run main.py
```

Tarayıcınızda otomatik olarak `http://localhost:8501` açılır.

---

## 🎮 Kullanım

### Dashboard Kontrolleri

**Sol Panel (Sidebar):**

| Kontrol | Açıklama |
|---------|----------|
| `Sistemi Başlat / Canlı Akış` | Sistemi başlatır/durdurur |
| `Yolcu Kamerası` | Simülasyon / Webcam / Video dosyası seçimi |
| `Sürücü Kamerası` | Simülasyon / Webcam / Video dosyası seçimi |
| `Göz Açıklığı Eşiği (EAR)` | 0.15–0.30 arası (varsayılan: 0.22) |
| `Yorgunluk Süresi` | 0.5–4.0 saniye (varsayılan: 2.0s) |
| `Kafa Sağa/Sola Limit` | 10°–45° (varsayılan: 25°) |
| `Dikkat Dağınıklığı Süresi` | 1.0–5.0 saniye (varsayılan: 3.0s) |

### Kaynak Modları

```
Simülasyon Modu  →  Kamera/video gerekmez, sistem otomatik test verisi üretir
Webcam Modu      →  Bilgisayara bağlı USB kamera kullanır
Dosya Modu       →  config.yaml'daki video yolunu kullanır
```

### Alarm Seviyeleri

| Renk | Durum | Koşul |
|------|-------|-------|
| 🟢 Yeşil | NORMAL | Sürücü dikkatli, gözler açık |
| 🟡 Sarı | UYARI | Dikkat dağınıklığı veya esneme |
| 🔴 Kırmızı | TEHLİKE | Gözler 2+ saniye kapalı — acil müdahale |

---

## 📁 Proje Yapısı

```
transit-security-system/
│
├── 📄 main.py                    # Streamlit dashboard & ana işleme döngüsü
├── ⚙️  config.yaml               # Sistem parametreleri ve eşik değerleri
├── 📋 requirements.txt           # Python bağımlılıkları
├── 🔒 .gitignore                 # Git yoksayma kuralları
│
├── 📂 src/                       # Çekirdek modüller
│   ├── __init__.py
│   ├── config.py                 # YAML konfigürasyon yükleyici
│   ├── utils.py                  # EAR, MAR, solvePnP hesaplamaları
│   ├── passenger_counter.py      # YOLOv8 + ByteTrack + LineZone
│   └── driver_monitor.py         # MediaPipe FaceMesh + Durum Makinesi
│
├── 📂 scripts/
│   └── download_assets.py        # Test videosu & model indirici
│
├── 📂 assets/                    # (git'e yüklenmez)
│   ├── passenger_sample.mp4
│   ├── driver_sample.mp4
│   └── face_landmarker.task
│
└── 🧪 test_pipeline.py           # Modül doğrulama betiği
```

---

## ⚙️ Konfigürasyon

Tüm parametreler [`config.yaml`](config.yaml) üzerinden yönetilir:

```yaml
passenger_counter:
  yolo_model: "yolov8n.pt"      # yolov8n.pt / yolov8s.pt / yolov8n.engine
  conf_threshold: 0.30           # Tespit güven eşiği
  line_start: [100, 350]         # Sayım çizgisi başlangıcı [x, y]
  line_end: [540, 350]           # Sayım çizgisi bitişi [x, y]

driver_monitor:
  ear_threshold: 0.22            # Göz kapanma eşiği
  ear_time_threshold_seconds: 2.0
  head_pose:
    yaw_threshold: 25.0          # Sağa/sola kafa dönme limiti (derece)
    pitch_threshold: 18.0        # Yukarı/aşağı bakma limiti (derece)
    time_threshold_seconds: 3.0

video_sources:
  passenger_camera: "assets/passenger_sample.mp4"
  driver_camera: "assets/driver_sample.mp4"
```

---

## 🧪 Test

Tüm modülleri otomatik olarak test etmek için:

```bash
python test_pipeline.py
```

Başarılı çıktı:
```
INFO: Initializing system configuration...
INFO: Loading YOLO model: yolov8n.pt
INFO: Testing Passenger Counting stream...
INFO: Frame 1 processed: In=0, Out=0
INFO: Testing Driver Monitoring stream...
INFO: Frame 1 processed: EAR=0.30, MAR=0.15, Yaw=0.0°
INFO: Pipeline Verification Successful!
```

---

## 🗺️ Yol Haritası

- [ ] RTSP / IP kamera desteği
- [ ] InfluxDB + Grafana entegrasyonu (tarihsel veri analizi)
- [ ] TensorRT otomatik export scripti
- [ ] REST API endpoint (Flask/FastAPI)
- [ ] Çoklu araç / çoklu kamera desteği
- [ ] Alarm bildirimi (SMS / Webhook)

---

## 📜 Lisans

Bu proje MIT lisansı ile lisanslanmıştır.

---

<div align="center">

**themaden** tarafından geliştirildi · Asis Elektronik Akıllı Ulaşım Sistemleri için tasarlandı

</div>
