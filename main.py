import cv2
import time
import os
import streamlit as st
import numpy as np
import logging

from src.config import load_config
from src.passenger_counter import PassengerCounter
from src.driver_monitor import DriverMonitor

# Configure Logger
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Asis Transit Security Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Sleek CSS for control center dashboard
st.markdown("""
<style>
    /* Dark Mode background and styles */
    .stApp {
        background-color: #0B0E14;
        color: #E2E8F0;
    }
    
    /* Custom Alert panels */
    .alert-card {
        padding: 15px;
        border-radius: 8px;
        margin-bottom: 15px;
        font-weight: bold;
        text-align: center;
        border-left: 5px solid;
    }
    .alert-normal {
        background-color: rgba(16, 185, 129, 0.1);
        color: #10B981;
        border-left-color: #10B981;
    }
    .alert-danger {
        background-color: rgba(239, 68, 68, 0.15);
        color: #EF4444;
        border-left-color: #EF4444;
        animation: pulse 2s infinite;
    }
    .alert-warning {
        background-color: rgba(245, 158, 11, 0.15);
        color: #F59E0B;
        border-left-color: #F59E0B;
    }
    
    /* Key metrics cards */
    .kpi-container {
        display: flex;
        gap: 15px;
        margin-bottom: 20px;
    }
    .kpi-card {
        flex: 1;
        background-color: #181E29;
        border: 1px solid #2D3748;
        border-radius: 8px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2);
    }
    .kpi-val {
        font-size: 2.2rem;
        font-weight: 800;
        color: #38BDF8;
        margin-bottom: 5px;
    }
    .kpi-lbl {
        font-size: 0.85rem;
        text-transform: uppercase;
        color: #94A3B8;
        letter-spacing: 0.05em;
    }
    
    /* Header branding */
    .dashboard-header {
        background: linear-gradient(90deg, #1E3A8A 0%, #0F172A 100%);
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 25px;
        border: 1px solid #1E40AF;
    }
    .dashboard-title {
        color: #F8FAFC;
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
    }
    .dashboard-subtitle {
        color: #94A3B8;
        margin: 5px 0 0 0;
        font-size: 0.95rem;
    }
    
    @keyframes pulse {
        0% { opacity: 0.8; }
        50% { opacity: 1; }
        100% { opacity: 0.8; }
    }
</style>
""", unsafe_allow_html=True)

# Helper function to generate simulation frames when no camera is present
def generate_simulation_frame(mode: str, frame_count: int, width: int = 640, height: int = 480) -> np.ndarray:
    """
    Generates realistic looking synthetic video feeds to demonstrate system capability
    in the absence of hardware cameras or video assets.
    """
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    
    if mode == "passenger":
        # Draw background corridor/door shape
        cv2.rectangle(frame, (100, 0), (540, height), (30, 30, 35), -1)
        # Draw tracking line
        cv2.line(frame, (100, 350), (540, 350), (255, 0, 0), 2)
        
        # Simulate a walking dot (passenger)
        # Loop position every 150 frames
        t = (frame_count % 150) / 150.0
        # Inward passenger (crossing down)
        if (frame_count // 150) % 2 == 0:
            y = int(50 + t * 380)
            x = int(320 + np.sin(t * 10) * 40)
            cv2.circle(frame, (x, y), 25, (200, 200, 200), -1) # Person body
            cv2.circle(frame, (x, y - 30), 12, (200, 200, 200), -1) # Head
        else: # Outward passenger (crossing up)
            y = int(430 - t * 380)
            x = int(280 + np.cos(t * 10) * 30)
            cv2.circle(frame, (x, y), 25, (180, 180, 180), -1) 
            cv2.circle(frame, (x, y - 30), 12, (180, 180, 180), -1)
            
        cv2.putText(frame, "SIMULASYON: YOLCU KABIN GEÇISI", (15, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
    elif mode == "driver":
        # Draw driver seat background
        cv2.rectangle(frame, (0, 0), (width, height), (20, 24, 30), -1)
        # Draw steering wheel
        cv2.circle(frame, (320, 420), 80, (80, 80, 80), 8)
        
        # Simulate face coordinates
        center_x, center_y = 320, 220
        # Introduce periodic deviations
        cycle = frame_count % 300
        
        # Drowsy state simulation (closed eyes) between frames 80-140
        is_sleeping = 80 <= cycle <= 150
        # Distracted state simulation (looking right) between frames 200-260
        is_distracted = 200 <= cycle <= 270
        
        # Shift face position based on states
        if is_distracted:
            center_x += 60 # head turned right
            yaw = 32.0
            pitch = 4.0
        else:
            yaw = float(np.sin(frame_count * 0.05) * 4.0)
            pitch = float(np.cos(frame_count * 0.05) * 3.0)
            
        # Draw simulated face outline
        cv2.ellipse(frame, (center_x, center_y), (60, 85), 0, 0, 360, (150, 150, 150), 2)
        
        # Draw simulated nose
        cv2.circle(frame, (center_x, center_y + 10), 4, (0, 255, 0), -1)
        
        # Draw eyes (open or closed)
        eye_h = 2 if is_sleeping else 10
        cv2.ellipse(frame, (center_x - 22, center_y - 15), (14, eye_h), 0, 0, 360, (0, 255, 0), 2)
        cv2.ellipse(frame, (center_x + 22, center_y - 15), (14, eye_h), 0, 0, 360, (0, 255, 0), 2)
        
        # Draw mouth
        mar_val = 0.65 if (150 < cycle < 190) else 0.15 # yawn simulation
        mouth_h = int(mar_val * 40)
        cv2.ellipse(frame, (center_x, center_y + 40), (20, max(4, mouth_h)), 0, 0, 360, (255, 255, 0), 2)
        
        cv2.putText(frame, "SIMULASYON: SURUCU ODASI", (15, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
    return frame

# Header Panel
st.markdown("""
<div class="dashboard-header">
    <h1 class="dashboard-title">ASIS ELEKTRONIK — AKILLI ULAŞIM SISTEMLERI</h1>
    <p class="dashboard-subtitle">Kabin İçi Yolcu Sayma ve Sürücü Yorgunluk/Odak Analiz Canlı Kontrol İstasyonu</p>
</div>
""", unsafe_allow_html=True)

# Load config
config = load_config()

# Sidebar Setup
st.sidebar.markdown("""
<div style="background: linear-gradient(135deg, #1E3A8A, #0F172A); border-radius: 10px; padding: 14px 18px; margin-bottom: 12px; border: 1px solid #1E40AF; text-align: center;">
    <div style="color: #38BDF8; font-size: 1.3rem; font-weight: 800; letter-spacing: 0.06em;">ASIS ELEKTRONİK</div>
    <div style="color: #94A3B8; font-size: 0.72rem; letter-spacing: 0.1em; margin-top: 3px;">AKILLI ULAŞIM SİSTEMLERİ</div>
</div>
""", unsafe_allow_html=True)
st.sidebar.markdown("---")
st.sidebar.header("🕹️ Sistem Kontrolleri")

# Run/Stop Trigger
app_active = st.sidebar.toggle("Sistemi Başlat / Canlı Akış", value=False)

st.sidebar.markdown("### 📷 Giriş Kaynakları")
passenger_source_type = st.sidebar.selectbox(
    "Yolcu Kamerası",
    ["Simülasyon Modu (Video Yoksa)", "Yerel Kamera (Webcam 0)", "Dosya Girişi (config.yaml)"]
)

driver_source_type = st.sidebar.selectbox(
    "Sürücü Kamerası",
    ["Simülasyon Modu (Video Yoksa)", "Yerel Kamera (Webcam 0)", "Dosya Girişi (config.yaml)"]
)

st.sidebar.markdown("### ⚠️ Eşik Değerleri Ayarı")
# EAR settings
ear_threshold = st.sidebar.slider(
    "Göz Açıklığı Eşiği (EAR)", 
    0.15, 0.30, 
    float(config["driver_monitor"]["ear_threshold"]), 
    0.01
)
ear_duration = st.sidebar.slider(
    "Yorgunluk Süresi (Saniye)", 
    0.5, 4.0, 
    float(config["driver_monitor"]["ear_time_threshold_seconds"]), 
    0.5
)

# Head Pose settings
yaw_threshold = st.sidebar.slider(
    "Kafa Sağa/Sola Limit (Derece)", 
    10.0, 45.0, 
    float(config["driver_monitor"]["head_pose"]["yaw_threshold"]), 
    1.0
)
pitch_threshold = st.sidebar.slider(
    "Kafa Yukarı/Aşağı Limit (Derece)", 
    10.0, 45.0, 
    float(config["driver_monitor"]["head_pose"]["pitch_threshold"]), 
    1.0
)
pose_duration = st.sidebar.slider(
    "Dikkat Dağınıklığı Süresi (Saniye)", 
    1.0, 5.0, 
    float(config["driver_monitor"]["head_pose"]["time_threshold_seconds"]), 
    0.5
)

# Dynamically override loaded configurations
config["driver_monitor"]["ear_threshold"] = ear_threshold
config["driver_monitor"]["ear_time_threshold_seconds"] = ear_duration
config["driver_monitor"]["head_pose"]["yaw_threshold"] = yaw_threshold
config["driver_monitor"]["head_pose"]["pitch_threshold"] = pitch_threshold
config["driver_monitor"]["head_pose"]["time_threshold_seconds"] = pose_duration

# KPI Metric Cards Placeholders
kpi_slots = st.empty()

# 2-Column layout for feeds
col_pass, col_driver = st.columns(2)

with col_pass:
    st.subheader("🚌 Kanal 1: Yolcu Yoğunluk & Sayım Analizi")
    feed_pass = st.empty()
    
with col_driver:
    st.subheader("🧑‍✈️ Kanal 2: Sürücü Davranış & Yorgunluk Analizi")
    feed_driver = st.empty()
    alert_slot = st.empty()

# Main processing loop
if app_active:
    # Initialize processors
    with st.spinner("Modüller yükleniyor (YOLOv8 & MediaPipe FaceMesh)..."):
        passenger_counter = PassengerCounter(config)
        driver_monitor = DriverMonitor(config)
    st.toast("Sistem başarıyla aktif edildi!", icon="🚀")
    
    # Configure OpenCV Captures if using actual inputs
    cap_pass = None
    cap_driver = None
    
    # Setup Passenger Source
    if passenger_source_type == "Yerel Kamera (Webcam 0)":
        cap_pass = cv2.VideoCapture(0)
    elif passenger_source_type == "Dosya Girişi (config.yaml)":
        video_path = config["video_sources"]["passenger_camera"]
        if os.path.exists(video_path):
            cap_pass = cv2.VideoCapture(video_path)
        else:
            st.sidebar.error(f"HATA: {video_path} bulunamadı! Simülasyona dönülüyor.")
            passenger_source_type = "Simülasyon Modu (Video Yoksa)"
            
    # Setup Driver Source
    if driver_source_type == "Yerel Kamera (Webcam 0)":
        cap_driver = cv2.VideoCapture(0)
    elif driver_source_type == "Dosya Girişi (config.yaml)":
        video_path = config["video_sources"]["driver_camera"]
        if os.path.exists(video_path):
            cap_driver = cv2.VideoCapture(video_path)
        else:
            st.sidebar.error(f"HATA: {video_path} bulunamadı! Simülasyona dönülüyor.")
            driver_source_type = "Simülasyon Modu (Video Yoksa)"
            
    frame_idx = 0
    
    try:
        while True:
            # Get Passenger Frame
            if cap_pass is not None and cap_pass.isOpened():
                ret, frame_p = cap_pass.read()
                # Loop video if source is a file and ends
                if not ret and passenger_source_type == "Dosya Girişi (config.yaml)":
                    cap_pass.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame_p = cap_pass.read()
                if not ret:
                    frame_p = generate_simulation_frame("passenger", frame_idx)
            else:
                frame_p = generate_simulation_frame("passenger", frame_idx)
                
            # Get Driver Frame
            if cap_driver is not None and cap_driver.isOpened():
                ret, frame_d = cap_driver.read()
                if not ret and driver_source_type == "Dosya Girişi (config.yaml)":
                    cap_driver.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame_d = cap_driver.read()
                if not ret:
                    frame_d = generate_simulation_frame("driver", frame_idx)
            else:
                frame_d = generate_simulation_frame("driver", frame_idx)
                
            # Process Passenger Frame
            frame_p_ann, metrics_p = passenger_counter.process_frame(frame_p)
            
            # Process Driver Frame
            frame_d_ann, metrics_d = driver_monitor.process_frame(frame_d)
            
            # Render KPI Metric Cards
            # Driver Alert string
            driver_status_class = "alert-normal"
            driver_status_text = "NORMAL (DİKKATLİ)"
            
            if metrics_d["is_drowsy"]:
                driver_status_class = "alert-danger"
                driver_status_text = "TEHLİKE: UYKULU SÜRÜCÜ!"
            elif metrics_d["is_distracted"]:
                driver_status_class = "alert-warning"
                driver_status_text = "UYARI: DİKKAT DAGINIKLIGI"
            elif metrics_d["is_yawning"]:
                driver_status_class = "alert-warning"
                driver_status_text = "UYARI: SURUCU ESNIYOR"
                
            kpi_slots.markdown(f"""
            <div class="kpi-container">
                <div class="kpi-card">
                    <div class="kpi-val">{metrics_p['in_count']}</div>
                    <div class="kpi-lbl">Toplam Giren Yolcu</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-val">{metrics_p['out_count']}</div>
                    <div class="kpi-lbl">Toplam Çıkan Yolcu</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-val">{metrics_p['current_occupancy']}</div>
                    <div class="kpi-lbl">Anlık Yolcu Sayısı</div>
                </div>
                <div class="kpi-card" style="border: 2px solid {'#EF4444' if 'TEHLİKE' in driver_status_text else '#10B981'}">
                    <div class="kpi-val" style="color: {'#EF4444' if 'TEHLİKE' in driver_status_text else '#10B981'}">
                        {driver_status_text.split(':')[0]}
                    </div>
                    <div class="kpi-lbl">Sürücü Durumu</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # Show Alert details in sidebar or above feeds
            if "TEHLİKE" in driver_status_text:
                alert_slot.markdown(f"""
                <div class="alert-card alert-danger">
                    🚨 ACİL DURUM: SÜRÜCÜ UYUKLUYOR! (Gözler {metrics_d['eye_closed_duration']:.1f} saniyedir kapalı)
                </div>
                """, unsafe_allow_html=True)
            elif "DIKKAT" in driver_status_text or "Esneme" in driver_status_text or metrics_d["is_distracted"]:
                alert_slot.markdown(f"""
                <div class="alert-card alert-warning">
                    ⚠️ UYARI: SÜRÜCÜ DİKKATSİZ! (Yoldan sapma: {metrics_d['distraction_duration']:.1f} sn | Kafa Açısı: Yaw={metrics_d['yaw']:.1f}°, Pitch={metrics_d['pitch']:.1f}°)
                </div>
                """, unsafe_allow_html=True)
            else:
                alert_slot.markdown("""
                <div class="alert-card alert-normal">
                    ✅ SÜRÜCÜ AKTİF & ODAKLANMIŞ DURUMDA (Kafa Açısı Normal, Gözler Açık)
                </div>
                """, unsafe_allow_html=True)
            
            # Display Image Frames
            feed_pass.image(cv2.cvtColor(frame_p_ann, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
            feed_driver.image(cv2.cvtColor(frame_d_ann, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
            
            # Increment and sleep slightly
            frame_idx += 1
            time.sleep(0.01) # Small pause to allow streamlit execution thread sharing
            
    except Exception as e:
        logger.error(f"Error in execution loop: {e}")
        st.error(f"⚠️ İşlem Hatası: {e}")
        st.exception(e)
    finally:
        # Cleanup
        if cap_pass is not None:
            cap_pass.release()
        if cap_driver is not None:
            cap_driver.release()
        logger.info("Application releases captures.")
else:
    st.info("Sistemi çalıştırmak için sol paneldeki 'Sistemi Başlat / Canlı Akış' anahtarını açın.")
    # Show clean placeholders
    kpi_slots.markdown("""
    <div class="kpi-container">
        <div class="kpi-card"><div class="kpi-val">-</div><div class="kpi-lbl">Toplam Giren</div></div>
        <div class="kpi-card"><div class="kpi-val">-</div><div class="kpi-lbl">Toplam Çıkan</div></div>
        <div class="kpi-card"><div class="kpi-val">-</div><div class="kpi-lbl">Anlık Yolcu</div></div>
        <div class="kpi-card"><div class="kpi-val">-</div><div class="kpi-lbl">Sürücü Durumu</div></div>
    </div>
    """, unsafe_allow_html=True)
