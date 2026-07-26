
# ============================================================
# Smart Vision-Based Fall Detection System — Streamlit UI
# PoseGuard AI 
# ============================================================

import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from collections import deque
import time
from datetime import datetime
import os

# ────────────────────────────────────────────────────────────
# PAGE CONFIG
# ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PoseGuard AI — Fall Detection",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ────────────────────────────────────────────────────────────
# CUSTOM CSS
# ────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0d1b2a; }
    .stApp { background-color: #f8fafc; }

    .header-banner {
        background: linear-gradient(135deg, #0d1b2a 0%, #1565c0 100%);
        padding: 24px 32px;
        border-radius: 12px;
        margin-bottom: 20px;
        color: white;
    }
    .header-title { font-size: 28px; font-weight: 800; margin: 0; }
    .header-sub   { font-size: 14px; color: #94a3b8; margin-top: 4px; }

    .status-card {
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        font-weight: 700;
        font-size: 22px;
        color: white;
        margin-bottom: 12px;
    }
    .status-normal  { background-color: #10b981; }
    .status-warning { background-color: #f59e0b; }
    .status-fall    { background-color: #ef4444; animation: pulse 1s infinite; }

    @keyframes pulse {
        0%   { box-shadow: 0 0 0 0 rgba(239,68,68,0.6); }
        70%  { box-shadow: 0 0 0 14px rgba(239,68,68,0); }
        100% { box-shadow: 0 0 0 0 rgba(239,68,68,0); }
    }

    .metric-box {
        background: white;
        border-radius: 10px;
        padding: 14px 18px;
        border-left: 4px solid #1565c0;
        box-shadow: 0 1px 4px rgba(0,0,0,0.08);
        margin-bottom: 10px;
    }
    .metric-label { font-size: 12px; color: #64748b; font-weight: 600; text-transform: uppercase; }
    .metric-value { font-size: 22px; font-weight: 800; color: #1e293b; }

    .alert-log-item {
        background: #fef2f2;
        border-left: 4px solid #ef4444;
        padding: 10px 14px;
        border-radius: 6px;
        margin-bottom: 8px;
        font-size: 13px;
    }
</style>
""", unsafe_allow_html=True)

# ────────────────────────────────────────────────────────────
# HEADER
# ────────────────────────────────────────────────────────────
st.markdown("""
<div class="header-banner">
    <p class="header-title">🛡️ PoseGuard AI</p>
    <p class="header-sub">Smart Vision-Based Fall Detection & Alert System for Home Care</p>
</div>
""", unsafe_allow_html=True)

# ────────────────────────────────────────────────────────────
# SESSION STATE INIT
# ────────────────────────────────────────────────────────────
if "running"      not in st.session_state: st.session_state.running      = False
if "alert_log"    not in st.session_state: st.session_state.alert_log    = []
if "model_loaded" not in st.session_state: st.session_state.model_loaded = False

# ────────────────────────────────────────────────────────────
# SIDEBAR — CONFIGURATION
# ────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")

    # ── Model Paths ──────────────────────────────────────────
    st.markdown("### 📁 Model Paths")
    BASE_PATH = st.text_input(
        "Project folder path",
        value=r"C:\Users\adm\FallDetection_Project"
    )
    NORM_MIN_PATH   = os.path.join(BASE_PATH, "norm_min.npy")
    NORM_MAX_PATH   = os.path.join(BASE_PATH, "norm_max.npy")
    POSE_MODEL_PATH = os.path.join(BASE_PATH, "pose_landmarker.task")
    WEIGHTS_PATH    = os.path.join(BASE_PATH, "model_weights.weights.h5")
    SAVE_PATH       = BASE_PATH

    # ── Detection Settings ───────────────────────────────────
    st.markdown("### 🎯 Detection Settings")
    WEBCAM_INDEX         = st.number_input("Camera index", value=0, min_value=0, max_value=5)
    SEQUENCE_LENGTH      = st.number_input("Sequence length (frames)", value=30, min_value=10, max_value=60)
    FALL_CONFIRM_SECS    = st.slider("Fall confirm duration (sec)", 1.0, 6.0, 3.0, 0.5)
    AUTO_RESET_SECS      = st.slider("Auto-reset after alert (sec)", 3.0, 15.0, 5.0, 1.0)

    st.markdown("### 📊 Detection Threshold")
    FALL_THRESHOLD = st.slider("Fall probability threshold", 0.3, 0.95, 0.75, 0.05)

    st.markdown("---")
    st.caption("PoseGuard AI · Vanshika Mahant · SRHU Dehradun")


# ────────────────────────────────────────────────────────────
# LOAD MODEL (cached)
# ────────────────────────────────────────────────────────────
@st.cache_resource
def load_fall_model(weights_path):
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import (Bidirectional, LSTM, Dense,
                                         Dropout, BatchNormalization)
    model = Sequential([
        Bidirectional(LSTM(128, return_sequences=True), input_shape=(30, 99)),
        BatchNormalization(),
        Dropout(0.3),
        LSTM(64, return_sequences=False),
        BatchNormalization(),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(2, activation='softmax')
    ])
    model.build(input_shape=(None, 30, 99))
    model.load_weights(weights_path)
    return model


@st.cache_resource
def load_pose_landmarker(model_path):
    BaseOptions           = mp.tasks.BaseOptions
    PoseLandmarker        = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    VisionRunningMode     = mp.tasks.vision.RunningMode

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.IMAGE,
        min_pose_detection_confidence=0.5
    )
    return PoseLandmarker.create_from_options(options)


# ────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ────────────────────────────────────────────────────────────
def normalize(kp, x_min, x_max):
    return (kp - x_min) / (x_max - x_min)


def check_body_geometry(keypoints_99):
    if np.all(keypoints_99 == 0):
        return False, "no-detection"

    kp = keypoints_99.reshape(33, 3)
    NOSE, L_SH, R_SH   = 0, 11, 12
    L_HIP, R_HIP        = 23, 24
    L_KNEE, R_KNEE      = 25, 26
    L_ANKLE, R_ANKLE    = 27, 28

    def visible(idx):
        return not np.all(kp[idx] == 0)

    nose_y     = kp[NOSE][1]
    shoulder_y = (kp[L_SH][1]  + kp[R_SH][1])  / 2
    hip_y      = (kp[L_HIP][1] + kp[R_HIP][1]) / 2
    l_sh_x, r_sh_x = kp[L_SH][0], kp[R_SH][0]

    vert_gap            = abs(hip_y - shoulder_y)
    is_horizontal       = vert_gap < 0.15
    shoulder_width      = abs(l_sh_x - r_sh_x)
    wide_body           = shoulder_width > vert_gap * 1.5 if vert_gap > 0 else False
    head_dropped        = abs(nose_y - hip_y) < 0.15
    lower_body_gone     = (not visible(L_KNEE) and not visible(R_KNEE)
                           and not visible(L_ANKLE) and not visible(R_ANKLE))
    hip_above_shoulders = hip_y < shoulder_y - 0.05

    fall_indicators = sum([is_horizontal, wide_body, head_dropped,
                           lower_body_gone, hip_above_shoulders])
    is_fall = fall_indicators >= 2

    reasons = []
    if is_horizontal:       reasons.append("horizontal")
    if wide_body:           reasons.append("wide-body")
    if head_dropped:        reasons.append("head-drop")
    if lower_body_gone:     reasons.append("no-lower-body")
    if hip_above_shoulders: reasons.append("hip-above-shoulder")

    return is_fall, ("+".join(reasons) if reasons else "none")


def draw_skeleton(frame, result):
    if not result.pose_landmarks or len(result.pose_landmarks) == 0:
        return frame
    h, w = frame.shape[:2]
    landmarks = result.pose_landmarks[0]
    connections = [
        (0,1),(1,2),(2,3),(3,7),(0,4),(4,5),(5,6),(6,8),
        (9,10),(11,12),(11,13),(13,15),(15,17),(15,19),(17,19),
        (12,14),(14,16),(16,18),(16,20),(18,20),
        (11,23),(12,24),(23,24),(23,25),(24,26),
        (25,27),(26,28),(27,29),(28,30),(29,31),(30,32),(27,31),(28,32)
    ]
    for s_idx, e_idx in connections:
        if s_idx < len(landmarks) and e_idx < len(landmarks):
            x1 = int(landmarks[s_idx].x * w)
            y1 = int(landmarks[s_idx].y * h)
            x2 = int(landmarks[e_idx].x * w)
            y2 = int(landmarks[e_idx].y * h)
            cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 150), 2)
    for lm in landmarks:
        cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (255, 80, 80), -1)
    return frame


def trigger_alert(frame, save_path):
    timestamp       = time.strftime("%Y%m%d_%H%M%S")
    screenshot_path = os.path.join(save_path, f"fall_{timestamp}.jpg")
    cv2.imwrite(screenshot_path, frame)
    return screenshot_path


# ────────────────────────────────────────────────────────────
# MAIN LAYOUT
# ────────────────────────────────────────────────────────────
col_video, col_status = st.columns([2.2, 1])

with col_video:
    st.markdown("### 📹 Live Camera Feed")
    video_placeholder = st.empty()

    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        start_btn = st.button("▶️ Start Detection", type="primary")
    with btn_col2:
        stop_btn = st.button("⏹️ Stop Detection")

with col_status:
    st.markdown("### 📊 Live Status")
    status_placeholder   = st.empty()
    prob_metric_ph       = st.empty()
    prob_progress_ph     = st.empty()
    geo_placeholder      = st.empty()
    timer_placeholder    = st.empty()

    st.markdown("### 🔔 Alert Log")
    log_placeholder = st.empty()


def render_alert_log():
    if not st.session_state.alert_log:
        log_placeholder.info("No alerts triggered yet.")
    else:
        html = ""
        for entry in reversed(st.session_state.alert_log[-5:]):
            html += f'<div class="alert-log-item">🚨 {entry}</div>'
        log_placeholder.markdown(html, unsafe_allow_html=True)


render_alert_log()

# ────────────────────────────────────────────────────────────
# START / STOP LOGIC
# ────────────────────────────────────────────────────────────
if start_btn:
    st.session_state.running = True
if stop_btn:
    st.session_state.running = False

# ────────────────────────────────────────────────────────────
# DETECTION LOOP
# ────────────────────────────────────────────────────────────
if st.session_state.running:

    if not os.path.exists(WEIGHTS_PATH):
        st.error(f"❌ Model weights not found: {WEIGHTS_PATH}")
        st.session_state.running = False
    elif not os.path.exists(POSE_MODEL_PATH):
        st.error(f"❌ Pose model not found: {POSE_MODEL_PATH}")
        st.session_state.running = False
    else:
        model      = load_fall_model(WEIGHTS_PATH)
        landmarker = load_pose_landmarker(POSE_MODEL_PATH)
        X_min      = np.load(NORM_MIN_PATH)[0]
        X_max      = np.load(NORM_MAX_PATH)[0]

        cap = cv2.VideoCapture(int(WEBCAM_INDEX))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        if not cap.isOpened():
            st.error("❌ Cannot open webcam. Check camera index.")
            st.session_state.running = False
        else:
            # ── State variables ──────────────────────────────
            frame_buffer         = deque(maxlen=int(SEQUENCE_LENGTH))
            fall_prob            = 0.0
            model_fall           = False
            geo_fall             = False
            geo_reason           = "none"
            both_confirmed       = False
            fall_start_time      = None
            countdown_active     = False
            alert_active         = False
            alert_sent           = False
            alert_time           = None
            last_kp              = np.zeros(99)
            normal_streak        = 0
            NORMAL_STREAK_NEEDED = 10

            while st.session_state.running:
                ret, frame = cap.read()
                if not ret:
                    st.warning("⚠️ Failed to read frame from camera.")
                    break

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                result    = landmarker.detect(mp_image)

                # ── Extract keypoints ────────────────────────
                kp_raw = np.zeros(99)
                if result.pose_landmarks and len(result.pose_landmarks) > 0:
                    raw = []
                    for lm in result.pose_landmarks[0]:
                        raw.extend([lm.x, lm.y, lm.z])
                    kp_raw  = np.array(raw)
                    last_kp = kp_raw.copy()

                kp_norm = normalize(kp_raw, X_min, X_max)
                frame_buffer.append(kp_norm)
                frame = draw_skeleton(frame, result)

                # ── Run model when buffer full ───────────────
                if len(frame_buffer) == int(SEQUENCE_LENGTH):
                    sequence   = np.array(frame_buffer)[np.newaxis, :, :]
                    pred       = model.predict(sequence, verbose=0)
                    fall_prob  = float(pred[0][1])
                    model_fall = fall_prob >= FALL_THRESHOLD

                    geo_fall, geo_reason = check_body_geometry(last_kp)
                    both_confirmed       = model_fall and geo_fall

                    if both_confirmed:
                        normal_streak = 0
                        if not countdown_active:
                            countdown_active = True
                            fall_start_time  = time.time()
                            alert_sent       = False

                        elapsed = time.time() - fall_start_time
                        if elapsed >= FALL_CONFIRM_SECS and not alert_sent:
                            alert_active = True
                            alert_sent   = True
                            alert_time   = time.time()
                            screenshot   = trigger_alert(frame, SAVE_PATH)

                            log_entry = (
                                f"{datetime.now().strftime('%H:%M:%S')} — "
                                f"Fall confirmed (prob={fall_prob:.2f}, geo={geo_reason})"
                            )
                            st.session_state.alert_log.append(log_entry)

                    else:
                        if countdown_active and not alert_sent:
                            normal_streak += 1
                            if normal_streak >= NORMAL_STREAK_NEEDED:
                                countdown_active = False
                                fall_start_time  = None
                                normal_streak    = 0
                                alert_active     = False
                        elif not alert_sent:
                            countdown_active = False
                            fall_start_time  = None
                            normal_streak    = 0
                            alert_active     = False

                # ── Auto reset ───────────────────────────────
                if alert_sent and alert_active and alert_time is not None:
                    if time.time() - alert_time >= AUTO_RESET_SECS:
                        alert_active     = False
                        alert_sent       = False
                        alert_time       = None
                        countdown_active = False
                        fall_start_time  = None
                        normal_streak    = 0
                        both_confirmed   = False

                # ── Video frame ──────────────────────────────
                frame_display = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                video_placeholder.image(frame_display, channels="RGB",
                                        use_column_width=True)

                # ── Status card ──────────────────────────────
                if both_confirmed or alert_active:
                    status_placeholder.markdown(
                        '<div class="status-card status-fall">🚨 FALL DETECTED</div>',
                        unsafe_allow_html=True)
                elif model_fall:
                    status_placeholder.markdown(
                        '<div class="status-card status-warning">⚠️ Possible Fall...</div>',
                        unsafe_allow_html=True)
                else:
                    status_placeholder.markdown(
                        '<div class="status-card status-normal">✅ NORMAL</div>',
                        unsafe_allow_html=True)

                # ── Fall probability ─────────────────────────
                prob_metric_ph.markdown(f"""
                <div class="metric-box">
                    <div class="metric-label">Fall Probability</div>
                    <div class="metric-value">{fall_prob*100:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)
                prob_progress_ph.progress(min(fall_prob, 1.0))

                # ── Geometry check ───────────────────────────
                geo_placeholder.markdown(f"""
                <div class="metric-box">
                    <div class="metric-label">Geometry Check</div>
                    <div class="metric-value" style="font-size:15px;">
                        {'⚠️ FALL — ' + geo_reason if geo_fall else '✅ OK'}
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # ── Countdown timer ──────────────────────────
                if countdown_active and fall_start_time is not None and not alert_active:
                    elapsed   = time.time() - fall_start_time
                    remaining = max(0.0, FALL_CONFIRM_SECS - elapsed)
                    timer_placeholder.markdown(f"""
                    <div class="metric-box" style="border-left-color:#f59e0b;">
                        <div class="metric-label">Confirming Fall In</div>
                        <div class="metric-value">{remaining:.1f}s</div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    timer_placeholder.empty()

                render_alert_log()
                time.sleep(0.03)

            cap.release()

else:
    video_placeholder.info("📷 Camera is off. Click 'Start Detection' to begin monitoring.")
    status_placeholder.markdown(
        '<div class="status-card" style="background-color:#94a3b8;">⏸️ STANDBY</div>',
        unsafe_allow_html=True)
