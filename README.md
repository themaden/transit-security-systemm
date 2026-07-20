# Akıllı Toplu Taşıma Emniyet ve Güvenlik Analiz Sistemi

Bu proje, toplu taşıma araçlarında güvenliği ve operasyonel verimliliği artırmak amacıyla geliştirilmiş **Kabin İçi Yolcu Sayma (Passenger Counter)** ve **Sürücü Yorgunluk & Odak Analizi (Driver Fatigue & Distraction Monitor)** sistemidir. Özellikle **Asis Elektronik / Akıllı Ulaşım Sistemleri** saha problemleri göz önüne alınarak endüstriyel standartlarda, modüler ve kenar cihaz (Edge AI) optimizasyonlarına uygun mimaride tasarlanmıştır.

---

## 🏗️ Sistem Mimarisi

Sistem iki ana görsel işleme kanalından ve bunları görselleştiren merkezi bir kontrol panelinden oluşmaktadır:

```
            [ Çift Kanallı Video Akışı / Kamera ]
                         │
      ┌──────────────────┴──────────────────┐
      ▼                                     ▼
 [Kanal 1: Kabin / Kapı İçi]           [Kanal 2: Sürücü]
 Yolcu Algılama & Takip                Sürücü Analiz Sistemi
 (YOLOv8 + Supervision ByteTrack)      (MediaPipe FaceMesh + solvePnP)
      │                                     │
      └──────────────────┬──────────────────┘
                         ▼
  [Streamlit Dashboard - Anlık Karar & Kontrol Paneli]
```

### 1. Yolcu Sayım ve Yoğunluk Modülü (`src/passenger_counter.py`)
* **YOLOv8 (Ultralytics):** Giriş/çıkış kapılarından geçen insan nesnelerini yüksek doğrulukla tespit eder. Kenar cihazlarda hafiflik sağlaması amacıyla varsayılan olarak `yolov8n.pt` (nano) ağırlıkları kullanılır.
* **ByteTrack (Supervision):** Tespit edilen nesnelere benzersiz kimlikler (ID) atayarak takip (tracking) gerçekleştirir. Bu sayede duraklamalarda veya ışık değişimlerinde aynı kişinin tekrar sayılmasının önüne geçilir.
* **LineZone:** Kapı eşiğine çizilen sanal çizgiyi geçen yolcuların geçiş yönünü (+1 Giren, +1 Çıkan) belirler.

### 2. Sürücü Güvenlik ve Odak Analiz Modülü (`src/driver_monitor.py`)
* **MediaPipe Face Mesh:** Sürücünün yüzünden 468 adet 3D anahtar nokta çıkarır.
* **Eye Aspect Ratio (EAR) & Mouth Aspect Ratio (MAR):** Göz kapaklarının ve ağız açıklığının zaman içindeki değişim grafiğini çıkararak uykusuzluk ve esneme (yorgunluk) durumlarını tespit eder.
* **solvePnP Kafa Pozisyonu Kestirimi:** Yüzün 3D standart antropolojik modeli ile kameradan alınan 2D koordinatlar arasında Perspektif-n-Nokta (Perspective-n-Point) problemini çözerek sürücünün kafa açısını (Yaw, Pitch, Roll) derece cinsinden hesaplar. Sürücünün gözlerini yoldan ayırma süresini izler.
* **Temporal Zaman Filtresi:** Yanlış alarmları önlemek amacıyla, durumlar belirli bir süre sınırını (örn. 2 saniye göz kapalılığı, 3 saniye kafa sapması) aşmadığı sürece alarm tetiklemez.

---

## ⚡ Saha Bilgisi & Edge AI (Kenar Cihaz) Optimizasyonları

Projenin mülakatta fark yaratmasını sağlayacak endüstriyel uyumluluk ve optimizasyon detayları aşağıda özetlenmiştir:

1. **TensorRT Entegrasyonu:**
   * YOLOv8 modeli Nvidia Jetson serisinde (Jetson Nano, Xavier, Orin) çalıştırılırken ham PyTorch formatı yerine TensorRT (`yolov8n.engine`) formatına export edilmelidir.
   * **Komut:** `yolo export model=yolov8n.pt format=engine half=True` (FP16 optimizasyonu ile FPS 3-4 kat artırılabilir).

2. **Quantization (Niceleme):**
   * Sınırlı bant genişliği ve bellek tüketimi olan araç içi bilgisayarlarda (Mini PC / Edge Gateway), FP32 hassasiyetindeki model ağırlıkları **INT8 hassasiyetine** kalibre edilerek çalıştırılır. Bu sayede bellek kullanımı %75'e varan oranda düşürülür.

3. **Multi-Threading ve Frame Skipping:**
   * Dashboard arayüz renderlama süreçleri ile görüntü işleme süreçleri ayrı thread'ler üzerinde çalıştırılmalıdır.
   * İşlemci yükünü azaltmak için her kareyi (frame) işlemek yerine (örn. 30 FPS akışta) 2 frame'de bir YOLO tespiti koşturulup aradaki karelerde hafif takip algoritmaları tetiklenir (Frame Skipping).

---

## ⚙️ Kurulum ve Çalıştırma

### 1. Gereksinimlerin Yüklenmesi
Öncelikle gerekli Python paketlerini yükleyin:
```bash
pip install -r requirements.txt
```

### 2. Test Videolarının Hazırlanması
Sistemi gerçekçi test videolarıyla denemek için asset oluşturma scriptini çalıştırın. Bu script, internet bağlantısına ihtiyaç duymadan, OpenCV ile programatik olarak 10 saniyelik iki adet test videosu üretecektir:
```bash
python scripts/download_assets.py
```

### 3. Arayüzün Başlatılması
Streamlit panelini çalıştırmak için şu komutu çalıştırın:
```bash
streamlit run main.py
```

---

## 📂 Proje Yapısı

* [config.yaml](file:///C:/Users/Mdn/.gemini/antigravity-ide/scratch/transit-security-system/config.yaml): Eşik değerleri ve kamera koordinatlarının yer aldığı ayar dosyası.
* [main.py](file:///C:/Users/Mdn/.gemini/antigravity-ide/scratch/transit-security-system/main.py): Streamlit dashboard arayüzü ve video işleme döngüsü.
* [src/config.py](file:///C:/Users/Mdn/.gemini/antigravity-ide/scratch/transit-security-system/src/config.py): YAML okuyucu modül.
* [src/utils.py](file:///C:/Users/Mdn/.gemini/antigravity-ide/scratch/transit-security-system/src/utils.py): EAR, MAR ve kafa açısı matematiksel hesaplamaları.
* [src/passenger_counter.py](file:///C:/Users/Mdn/.gemini/antigravity-ide/scratch/transit-security-system/src/passenger_counter.py): Yolcu algılama ve sayım mantığı.
* [src/driver_monitor.py](file:///C:/Users/Mdn/.gemini/antigravity-ide/scratch/transit-security-system/src/driver_monitor.py): MediaPipe yüz analizi ve durum makinesi.
* [scripts/download_assets.py](file:///C:/Users/Mdn/.gemini/antigravity-ide/scratch/transit-security-system/scripts/download_assets.py): Yapay test videoları üretim aracı.
