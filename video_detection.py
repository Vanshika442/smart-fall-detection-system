

import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from collections import deque
import time
import os
import tempfile
from datetime import datetime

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
# SESSION STATE — Initialize FIRST before anything else
# ────────────────────────────────────────────────────────────
if "running"   not in st.session_state: st.session_state["running"]   = False
if "alert_log" not in st.session_state: st.session_state["alert_log"] = []

# ────────────────────────────────────────────────────────────
# CUSTOM CSS
# ────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background same as sidebar */
    .stApp { background-color: #0d1b2a; }
    section[data-testid="stMain"] { background-color: #0d1b2a; }
    .main .block-container { background-color: #0d1b2a; }

    /* All text white */
    .stApp p, .stApp label, .stApp span,
    .stApp div, .stApp h1, .stApp h2,
    .stApp h3 { color: #ffffff !important; }

    /* File uploader dark */
    [data-testid="stFileUploader"] {
        background-color: #1e2d3d !important;
        border: 1px solid #2d4a6b !important;
        border-radius: 8px;
    }

    /* Progress bar track */
    [data-testid="stProgress"] > div {
        background-color: #1e2d3d !important;
    }

    .header-banner {
        background: linear-gradient(135deg, #0d1b2a 0%, #1565c0 100%);
        padding: 24px 32px;
        border-radius: 12px;
        margin-bottom: 20px;
        color: white;
    }
    .header-title { font-size: 28px; font-weight: 800; margin: 0; color: white !important; }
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
        background: #1e2d3d;
        border-radius: 10px;
        padding: 14px 18px;
        border-left: 4px solid #1565c0;
        box-shadow: 0 1px 4px rgba(0,0,0,0.3);
        margin-bottom: 10px;
    }
    .metric-label { font-size: 12px; color: #94a3b8; font-weight: 600; text-transform: uppercase; }
    .metric-value { font-size: 22px; font-weight: 800; color: #ffffff; }

    .alert-log-item {
        background: #2d1515;
        border-left: 4px solid #ef4444;
        padding: 10px 14px;
        border-radius: 6px;
        margin-bottom: 8px;
        font-size: 13px;
        color: #ffaaaa;
    }

    h3 { color: #ffffff !important; }

    [data-testid="stInfoBox"] {
        background-color: #1e2d3d !important;
        color: white !important;
    }

    .stCaption { color: #94a3b8 !important; }
</style>
""", unsafe_allow_html=True)

# ────────────────────────────────────────────────────────────
# HEADER
# ────────────────────────────────────────────────────────────
st.markdown("""
<div class="header-banner">
    <p class="header-title">🛡️ PoseGuard AI</p>
    <p class="header-sub">Smart Vision-Based Fall Detection System — Video File Mode</p>
</div>
""", unsafe_allow_html=True)

# ────────────────────────────────────────────────────────────
# SIDEBAR
# ────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")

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

    st.markdown("### 🎯 Detection Settings")
    SEQUENCE_LENGTH   = st.number_input("Sequence length (frames)", value=30, min_value=10, max_value=60)
    FALL_CONFIRM_SECS = st.slider("Fall confirm duration (sec)", 1.0, 6.0, 3.0, 0.5)
    AUTO_RESET_SECS   = st.slider("Auto-reset after alert (sec)", 3.0, 15.0, 5.0, 1.0)
    FRAME_SKIP        = st.slider("Frame skip (1=all, 3=every 3rd)", 1, 5, 3, 1)

    st.markdown("### 📊 Detection Threshold")
    FALL_THRESHOLD = st.slider("Fall probability threshold", 0.3, 0.95, 0.75, 0.05)

    GEO_INDICATORS_NEEDED  = 2
    STANDING_ANKLE_HIP_GAP = 0.20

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
        num_poses=1,
        min_pose_detection_confidence=0.5
    )
    return PoseLandmarker.create_from_options(options)


# ────────────────────────────────────────────────────────────
# HELPER FUNCTIONS — EXACT SAME LOGIC AS ORIGINAL
# ────────────────────────────────────────────────────────────
def normalize(kp, X_min, X_max):
    denom = (X_max - X_min)
    denom = np.where(denom == 0, 1e-8, denom)
    return (kp - X_min) / denom


def check_body_geometry(keypoints_99):
    if np.all(keypoints_99 == 0):
        return False, "no-detection", False
    kp = keypoints_99.reshape(33, 3)
    LEFT_SHOULDER  = 11
    RIGHT_SHOULDER = 12
    LEFT_HIP       = 23
    RIGHT_HIP      = 24
    LEFT_KNEE      = 25
    RIGHT_KNEE     = 26
    LEFT_ANKLE     = 27
    RIGHT_ANKLE    = 28
    NOSE           = 0

    def visible(idx):
        return not np.all(kp[idx] == 0)

    nose_y       = kp[NOSE][1]
    l_shoulder_y = kp[LEFT_SHOULDER][1]
    r_shoulder_y = kp[RIGHT_SHOULDER][1]
    shoulder_y   = (l_shoulder_y + r_shoulder_y) / 2
    l_hip_y      = kp[LEFT_HIP][1]
    r_hip_y      = kp[RIGHT_HIP][1]
    hip_y        = (l_hip_y + r_hip_y) / 2
    l_shoulder_x = kp[LEFT_SHOULDER][0]
    r_shoulder_x = kp[RIGHT_SHOULDER][0]
    l_ankle_y    = kp[LEFT_ANKLE][1]
    r_ankle_y    = kp[RIGHT_ANKLE][1]

    ankle_count = 0
    ankle_y_avg = 0.0
    if visible(LEFT_ANKLE):
        ankle_y_avg += l_ankle_y
        ankle_count += 1
    if visible(RIGHT_ANKLE):
        ankle_y_avg += r_ankle_y
        ankle_count += 1
    if ankle_count > 0:
        ankle_y_avg = ankle_y_avg / ankle_count

    is_standing = False
    if ankle_count > 0:
        ankle_hip_gap = ankle_y_avg - hip_y
        is_standing   = ankle_hip_gap > STANDING_ANKLE_HIP_GAP

    vert_gap       = abs(hip_y - shoulder_y)
    is_horizontal  = vert_gap < 0.15
    shoulder_width = abs(l_shoulder_x - r_shoulder_x)
    wide_body      = (shoulder_width > vert_gap * 1.5) if vert_gap > 0 else False
    head_hip_gap   = abs(nose_y - hip_y)
    head_dropped   = head_hip_gap < 0.15
    knees_missing  = (not visible(LEFT_KNEE))  and (not visible(RIGHT_KNEE))
    ankles_missing = (not visible(LEFT_ANKLE)) and (not visible(RIGHT_ANKLE))
    lower_body_gone     = knees_missing and ankles_missing
    hip_above_shoulders = hip_y < shoulder_y - 0.05

    fall_indicators = sum([
        is_horizontal, wide_body, head_dropped,
        lower_body_gone, hip_above_shoulders
    ])
    geo_fall = (fall_indicators >= GEO_INDICATORS_NEEDED) and (not is_standing)

    reasons = []
    if is_horizontal:       reasons.append("horizontal")
    if wide_body:           reasons.append("wide-body")
    if head_dropped:        reasons.append("head-drop")
    if lower_body_gone:     reasons.append("no-lower-body")
    if hip_above_shoulders: reasons.append("hip-above-shoulder")
    if is_standing:         reasons.append("STANDING-BLOCKED")
    reason_str = "+".join(reasons) if reasons else "none"

    return geo_fall, reason_str, is_standing


def draw_skeleton(frame, result):
    if not result.pose_landmarks or len(result.pose_landmarks) == 0:
        return frame
    h, w      = frame.shape[:2]
    landmarks = result.pose_landmarks[0]
    connections = [
        (0,1),(1,2),(2,3),(3,7),(0,4),(4,5),(5,6),(6,8),
        (9,10),(11,12),(11,13),(13,15),(15,17),(15,19),(17,19),
        (12,14),(14,16),(16,18),(16,20),(18,20),
        (11,23),(12,24),(23,24),(23,25),(24,26),
        (25,27),(26,28),(27,29),(28,30),(29,31),(30,32),(27,31),(28,32)
    ]
    for start_idx, end_idx in connections:
        if start_idx < len(landmarks) and end_idx < len(landmarks):
            x1 = int(landmarks[start_idx].x * w)
            y1 = int(landmarks[start_idx].y * h)
            x2 = int(landmarks[end_idx].x * w)
            y2 = int(landmarks[end_idx].y * h)
            cv2.line(frame, (x1,y1), (x2,y2), (0,255,0), 2)
    for lm in landmarks:
        cv2.circle(frame, (int(lm.x*w), int(lm.y*h)), 4, (0,0,255), -1)
    return frame


def trigger_alert(frame, save_path, label="fall"):
    os.makedirs(save_path, exist_ok=True)
    timestamp  = time.strftime("%Y%m%d_%H%M%S")
    path       = os.path.join(save_path, f"{label}_{timestamp}.jpg")
    save_frame = cv2.resize(frame, (1280, 960))
    cv2.imwrite(path, save_frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return path


def render_alert_log(log_placeholder):
    if "alert_log" not in st.session_state:
        st.session_state["alert_log"] = []
    if not st.session_state["alert_log"]:
        log_placeholder.info("No alerts triggered yet.")
    else:
        html = ""
        for entry in reversed(st.session_state["alert_log"][-5:]):
            html += f'<div class="alert-log-item">🚨 {entry}</div>'
        log_placeholder.markdown(html, unsafe_allow_html=True)


# ────────────────────────────────────────────────────────────
# MAIN LAYOUT
# ────────────────────────────────────────────────────────────
col_video, col_status = st.columns([2.2, 1])

with col_video:
    st.markdown("### 📹 Video Feed")
    video_placeholder = st.empty()

    uploaded_file = st.file_uploader(
        "Upload a video file",
        type=["mp4", "avi", "mov", "mkv", "wmv"]
    )

    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        start_btn = st.button("▶️ Start Detection", type="primary")
    with btn_col2:
        stop_btn = st.button("⏹️ Stop Detection")

    progress_bar  = st.empty()
    progress_text = st.empty()

with col_status:
    st.markdown("### 📊 Live Status")
    status_placeholder = st.empty()
    prob_metric_ph     = st.empty()
    prob_progress_ph   = st.empty()
    geo_placeholder    = st.empty()
    standing_ph        = st.empty()
    timer_placeholder  = st.empty()
    fall_count_ph      = st.empty()

    st.markdown("### 🔔 Alert Log")
    log_placeholder = st.empty()

render_alert_log(log_placeholder)

# ────────────────────────────────────────────────────────────
# START / STOP
# ────────────────────────────────────────────────────────────
if start_btn:
    st.session_state["running"] = True
if stop_btn:
    st.session_state["running"] = False

# ────────────────────────────────────────────────────────────
# DETECTION LOOP
# ────────────────────────────────────────────────────────────
if st.session_state["running"]:

    missing = []
    for fpath, fname in [
        (WEIGHTS_PATH,    'model_weights.weights.h5'),
        (NORM_MIN_PATH,   'norm_min.npy'),
        (NORM_MAX_PATH,   'norm_max.npy'),
        (POSE_MODEL_PATH, 'pose_landmarker.task')
    ]:
        if not os.path.exists(fpath):
            missing.append(fname)

    if missing:
        st.error(f"❌ Missing files: {missing}\nCheck your Base Path in sidebar!")
        st.session_state["running"] = False

    elif uploaded_file is None:
        st.warning("⚠️ Please upload a video file first!")
        st.session_state["running"] = False

    else:
        with st.spinner("Loading model..."):
            model      = load_fall_model(WEIGHTS_PATH)
            landmarker = load_pose_landmarker(POSE_MODEL_PATH)
            X_min      = np.load(NORM_MIN_PATH)[0]
            X_max      = np.load(NORM_MAX_PATH)[0]

        tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        tfile.write(uploaded_file.read())
        tfile.flush()
        video_path = tfile.name

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            st.error("❌ Cannot open video file!")
            st.session_state["running"] = False
        else:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps_video    = cap.get(cv2.CAP_PROP_FPS)

            # ── State variables — EXACT SAME AS ORIGINAL ──
            frame_buffer     = deque(maxlen=int(SEQUENCE_LENGTH))
            frame_count      = 0
            fall_prob        = 0.0
            model_fall       = False
            geo_fall         = False
            geo_reason       = "none"
            is_standing      = False
            both_confirmed   = False
            fall_start_time  = None
            countdown_active = False
            alert_active     = False
            alert_sent       = False
            alert_time       = None
            last_kp          = np.zeros(99)
            last_result      = None
            normal_streak    = 0
            NORMAL_STREAK_NEEDED = 10
            fall_events      = []
            fall_count       = 0

            # Initial standby display
            video_placeholder.info(
                "📂 Video loaded! Processing started...")
            status_placeholder.markdown(
                '<div class="status-card status-normal">⏳ Loading...</div>',
                unsafe_allow_html=True)

            while st.session_state["running"]:
                ret, frame = cap.read()
                if not ret:
                    st.success("✅ Video processing complete!")
                    break

                frame_count += 1
                should_process = (frame_count % FRAME_SKIP == 0)

                if should_process:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image  = mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=frame_rgb
                    )
                    result      = landmarker.detect(mp_image)
                    last_result = result

                    kp_raw = np.zeros(99)
                    if result.pose_landmarks and len(result.pose_landmarks) > 0:
                        raw = []
                        for landmark in result.pose_landmarks[0]:
                            raw.extend([landmark.x, landmark.y, landmark.z])
                        kp_raw  = np.array(raw)
                        last_kp = kp_raw.copy()

                    kp_normalized = normalize(kp_raw, X_min, X_max)
                    frame_buffer.append(kp_normalized)

                    if len(frame_buffer) == int(SEQUENCE_LENGTH):
                        sequence   = np.array(frame_buffer)[np.newaxis, :, :]
                        pred       = model.predict(sequence, verbose=0)
                        fall_prob  = float(pred[0][1])
                        model_fall = fall_prob >= FALL_THRESHOLD

                        geo_fall, geo_reason, is_standing = check_body_geometry(last_kp)
                        both_confirmed = model_fall and geo_fall and (not is_standing)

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
                                fall_count  += 1
                                ts = datetime.now().strftime('%H:%M:%S')
                                fall_events.append(ts)
                                trigger_alert(frame, SAVE_PATH, "fall")
                                log_entry = (
                                    f"{ts} — Fall #{fall_count} confirmed! "
                                    f"(prob={fall_prob:.2f}, geo={geo_reason})"
                                )
                                st.session_state["alert_log"].append(log_entry)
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

                # ── AUTO RESET ──
                if alert_sent and alert_active and alert_time is not None:
                    if time.time() - alert_time >= AUTO_RESET_SECS:
                        alert_active     = False
                        alert_sent       = False
                        alert_time       = None
                        countdown_active = False
                        fall_start_time  = None
                        normal_streak    = 0
                        model_fall       = False
                        geo_fall         = False
                        is_standing      = False
                        both_confirmed   = False

                # ── Draw skeleton ──
                if last_result is not None:
                    frame = draw_skeleton(frame, last_result)

                # ── Display frame ──
                frame_display = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                video_placeholder.image(
                    frame_display,
                    channels="RGB",
                    use_column_width=True
                )

                # ── Progress ──
                if total_frames > 0:
                    pct = frame_count / total_frames
                    progress_bar.progress(min(pct, 1.0))
                    elapsed_s = frame_count/fps_video if fps_video > 0 else 0
                    total_s   = total_frames/fps_video if fps_video > 0 else 0
                    progress_text.caption(
                        f"Frame {frame_count}/{total_frames} | "
                        f"{elapsed_s:.1f}s / {total_s:.1f}s | "
                        f"Falls detected: {fall_count}"
                    )

                # ── Status card ──
                if both_confirmed or alert_active:
                    status_placeholder.markdown(
                        '<div class="status-card status-fall">🚨 FALL DETECTED</div>',
                        unsafe_allow_html=True)
                elif model_fall and is_standing:
                    status_placeholder.markdown(
                        '<div class="status-card status-warning">⚠️ Blocked — Standing</div>',
                        unsafe_allow_html=True)
                elif model_fall:
                    status_placeholder.markdown(
                        '<div class="status-card status-warning">⚠️ Possible Fall...</div>',
                        unsafe_allow_html=True)
                else:
                    status_placeholder.markdown(
                        '<div class="status-card status-normal">✅ NORMAL</div>',
                        unsafe_allow_html=True)

                # ── Fall probability ──
                prob_metric_ph.markdown(f"""
                <div class="metric-box">
                    <div class="metric-label">Fall Probability</div>
                    <div class="metric-value">{fall_prob*100:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)
                prob_progress_ph.progress(min(fall_prob, 1.0))

                # ── Geometry check ──
                geo_placeholder.markdown(f"""
                <div class="metric-box">
                    <div class="metric-label">Geometry Check</div>
                    <div class="metric-value" style="font-size:15px;">
                        {'⚠️ FALL — ' + geo_reason if geo_fall else '✅ OK'}
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # ── Standing guard ──
                standing_ph.markdown(f"""
                <div class="metric-box">
                    <div class="metric-label">Standing Guard</div>
                    <div class="metric-value" style="font-size:15px;">
                        {'🚫 BLOCKING' if is_standing else '✅ OK'}
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # ── Fall count ──
                fall_count_ph.markdown(f"""
                <div class="metric-box"
                     style="border-left-color:{'#ef4444' if fall_count>0 else '#1565c0'};">
                    <div class="metric-label">Falls Detected</div>
                    <div class="metric-value"
                         style="color:{'#ef4444' if fall_count>0 else '#ffffff'};">
                        {fall_count}
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # ── Countdown timer ──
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

                render_alert_log(log_placeholder)

            cap.release()

            # ── Final summary ──
            if fall_events:
                st.error(f"🚨 {fall_count} fall(s) detected at: {', '.join(fall_events)}")
            else:
                st.success("✅ No falls detected in this video!")

else:
    video_placeholder.info(
        "📂 Upload a video file and click 'Start Detection' to begin.")
    status_placeholder.markdown(
        '<div class="status-card" style="background-color:#1e2d3d;">⏸️ STANDBY</div>',
        unsafe_allow_html=True)
