# ============================================================
# Smart Vision-Based Fall Detection System
# VIDEO FILE MODE — For Testing and Judge Demonstration
# Author: Vanshika | SRHU Dehradun | Final Year Project
# ============================================================
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from collections import deque
import time
import os
import tkinter as tk
from tkinter import filedialog
# ─────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────
NORM_MIN_PATH   = r"C:\Users\adm\FallDetection_Project\norm_min.npy"
NORM_MAX_PATH   = r"C:\Users\adm\FallDetection_Project\norm_max.npy"
POSE_MODEL_PATH = r"C:\Users\adm\FallDetection_Project\pose_landmarker.task"
WEIGHTS_PATH    = r"C:\Users\adm\FallDetection_Project\model_weights.weights.h5"
SAVE_PATH       = r"C:\Users\adm\FallDetection_Project"
SEQUENCE_LENGTH   = 30
FALL_CONFIRM_SECS = 3
AUTO_RESET_SECS   = 5
FALL_THRESHOLD    = 0.75
# ── Speed Control ──
# FRAME_SKIP = 1 → process every frame (slowest, most accurate)
# FRAME_SKIP = 2 → process every 2nd frame (2x faster)
# FRAME_SKIP = 3 → process every 3rd frame (3x faster) ← recommended
FRAME_SKIP = 3
# ── Geometry sensitivity ──
STANDING_ANKLE_HIP_GAP = 0.20
GEO_INDICATORS_NEEDED  = 2
# ─────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────
print("=" * 55)
print("  Smart Fall Detection — VIDEO FILE MODE")
print("  Author: Vanshika | SRHU Dehradun")
print("=" * 55)
print("\nLoading model...")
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
model.load_weights(WEIGHTS_PATH)
X_min     = np.load(NORM_MIN_PATH)[0]
X_max     = np.load(NORM_MAX_PATH)[0]
threshold = FALL_THRESHOLD
print(f"✅ Model loaded successfully")
print(f"   Threshold  : {threshold}")
print(f"   Frame Skip : every {FRAME_SKIP} frames")
# ─────────────────────────────────────────
# MEDIAPIPE SETUP
# ─────────────────────────────────────────
BaseOptions           = mp.tasks.BaseOptions
PoseLandmarker        = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode     = mp.tasks.vision.RunningMode
options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=POSE_MODEL_PATH),
    running_mode=VisionRunningMode.IMAGE,
    min_pose_detection_confidence=0.5
)
landmarker = PoseLandmarker.create_from_options(options)
print("✅ MediaPipe loaded")
# ─────────────────────────────────────────
# SELECT VIDEO FILE
# ─────────────────────────────────────────
def select_video_file():
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    file_path = filedialog.askopenfilename(
        title="Select Video File for Fall Detection",
        filetypes=[
            ("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv *.flv *.MP4 *.AVI *.MOV"),
            ("All files", "*.*")
        ]
    )
    root.destroy()
    return file_path
# ─────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────
def normalize(kp):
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
    l_ankle_y   = kp[LEFT_ANKLE][1]
    r_ankle_y   = kp[RIGHT_ANKLE][1]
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
    vert_gap      = abs(hip_y - shoulder_y)
    is_horizontal = vert_gap < 0.15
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
    h, w = frame.shape[:2]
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
            cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    for lm in landmarks:
        cx = int(lm.x * w)
        cy = int(lm.y * h)
        cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
    return frame
def draw_ui(frame, fall_prob, frame_count, total_frames, fps_video,
            model_fall, geo_fall, geo_reason, is_standing,
            both_confirmed, fall_start_time,
            alert_active, countdown_active,
            fall_count, paused, current_fps):
    h, w = frame.shape[:2]
    # ── Status bar ──
    if both_confirmed or alert_active:
        status_color = (0, 0, 220)
        status_text  = "!! FALL DETECTED !!"
    elif model_fall and is_standing:
        status_color = (0, 140, 255)
        status_text  = "Model: Fall — BLOCKED (Standing)"
    elif model_fall:
        status_color = (0, 140, 255)
        status_text  = "WARNING: Possible Fall..."
    else:
        status_color = (0, 150, 0)
        status_text  = "NORMAL"
    cv2.rectangle(frame, (0, 0), (w, 60), status_color, -1)
    cv2.putText(frame, status_text, (15, 43),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
    # ── FPS display top right ──
    fps_text = f"FPS: {current_fps:.1f}"
    cv2.putText(frame, fps_text, (w - 120, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255), 2)
    # ── PAUSED indicator ──
    if paused:
        cv2.rectangle(frame, (w - 130, 35), (w - 5, 58), (0,0,0), -1)
        cv2.putText(frame, "|| PAUSED", (w - 125, 53),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    # ── Fall probability bar ──
    bar_x, bar_y, bar_w, bar_h = 15, 72, 260, 18
    cv2.rectangle(frame, (bar_x, bar_y),
                  (bar_x + bar_w, bar_y + bar_h), (50, 50, 50), -1)
    fill      = int(bar_w * min(fall_prob, 1.0))
    bar_color = (0, 0, 255) if fall_prob >= threshold else (0, 200, 100)
    if fill > 0:
        cv2.rectangle(frame, (bar_x, bar_y),
                      (bar_x + fill, bar_y + bar_h), bar_color, -1)
    cv2.rectangle(frame, (bar_x, bar_y),
                  (bar_x + bar_w, bar_y + bar_h), (200, 200, 200), 1)
    thresh_x = bar_x + int(bar_w * threshold)
    cv2.line(frame, (thresh_x, bar_y),
             (thresh_x, bar_y + bar_h), (255, 255, 0), 2)
    cv2.putText(frame, f"Fall Prob: {fall_prob:.2f}  (threshold={threshold})",
                (bar_x, bar_y - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    # ── Progress bar ──
    if total_frames > 0:
        prog_y = bar_y + bar_h + 8
        prog_w = w - 30
        cv2.rectangle(frame, (bar_x, prog_y),
                      (bar_x + prog_w, prog_y + 10), (50, 50, 50), -1)
        prog_fill = int(prog_w * min(frame_count / total_frames, 1.0))
        if prog_fill > 0:
            cv2.rectangle(frame, (bar_x, prog_y),
                          (bar_x + prog_fill, prog_y + 10), (100, 180, 255), -1)
        cv2.rectangle(frame, (bar_x, prog_y),
                      (bar_x + prog_w, prog_y + 10), (150, 150, 150), 1)
        pct      = int((frame_count / total_frames) * 100)
        elapsed_secs = frame_count / fps_video if fps_video > 0 else 0
        total_secs   = total_frames / fps_video if fps_video > 0 else 0
        cv2.putText(frame,
                    f"Video: {elapsed_secs:.1f}s / {total_secs:.1f}s  ({pct}%)",
                    (bar_x, prog_y - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)
    # ── Info panel ──
    info_y = 126
    buf = min(frame_count, SEQUENCE_LENGTH)
    cv2.putText(frame, f"Buffer: {buf}/{SEQUENCE_LENGTH}  |  Skip: 1/{FRAME_SKIP}",
                (15, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,200), 1)
    mdl_color = (0, 0, 255) if model_fall else (0, 220, 0)
    cv2.putText(frame, f"Model: {'FALL' if model_fall else 'Normal'} ({fall_prob:.2f})",
                (15, info_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, mdl_color, 1)
    guard_color = (0, 140, 255) if is_standing else (0, 220, 0)
    guard_text  = "Standing Guard: BLOCKING" if is_standing else "Standing Guard: OK"
    cv2.putText(frame, guard_text,
                (15, info_y + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.48, guard_color, 1)
    geo_color = (0, 0, 255) if geo_fall else (0, 220, 0)
    cv2.putText(frame, f"Geometry: {'FALL ('+geo_reason+')' if geo_fall else 'OK'}",
                (15, info_y + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.45, geo_color, 1)
    cv2.putText(frame, f"Falls detected: {fall_count}",
                (15, info_y + 82), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 80, 255) if fall_count > 0 else (200, 200, 200), 2)
    if model_fall and is_standing:
        cv2.putText(frame, ">> Blocked by standing guard",
                    (15, info_y + 104),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 140, 255), 1)
    elif both_confirmed:
        cv2.putText(frame, ">> BOTH confirmed — alerting!",
                    (15, info_y + 104),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    # ── Countdown ──
    if countdown_active and fall_start_time is not None and not alert_active:
        elapsed   = time.time() - fall_start_time
        remaining = max(0.0, FALL_CONFIRM_SECS - elapsed)
        cv2.putText(frame, f"Confirming fall... {remaining:.1f}s",
                    (15, info_y + 125),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)
    # ── Alert box ──
    if alert_active:
        cv2.rectangle(frame, (0, h - 65), (w, h), (0, 0, 180), -1)
        cv2.putText(frame, "ALERT TRIGGERED — Fall Confirmed!",
                    (10, h - 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        cv2.putText(frame, "Screenshot saved automatically",
                    (10, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 255), 1)
    # ── Controls ──
    ctrl_y = h - (75 if alert_active else 8)
    cv2.putText(frame, "SPACE: Pause | Q: Quit | S: Screenshot | R: Reset",
                (10, ctrl_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 180, 180), 1)
    return frame
def save_screenshot(frame, label="fall"):
    timestamp  = time.strftime("%Y%m%d_%H%M%S")
    path       = f"{SAVE_PATH}\\{label}_{timestamp}.jpg"
    save_frame = cv2.resize(frame, (1280, 960))
    saved      = cv2.imwrite(path, save_frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if saved:
        print(f"   ✅ Screenshot saved: {path}")
    else:
        print(f"   ❌ Screenshot FAILED: {path}")
    return path
def show_summary(video_name, total_frames, fps_video,
                 fall_events, processing_time):
    video_duration = total_frames / fps_video if fps_video > 0 else 0
    print("\n" + "=" * 55)
    print("  VIDEO PROCESSING COMPLETE — SUMMARY")
    print("=" * 55)
    print(f"  Video File     : {os.path.basename(video_name)}")
    print(f"  Video Duration : {video_duration:.1f} seconds")
    print(f"  Total Frames   : {total_frames}")
    print(f"  Processing Time: {processing_time:.1f} seconds")
    print(f"  Speed Ratio    : {processing_time/video_duration:.1f}x "
          f"({'slower' if processing_time > video_duration else 'faster'} than real-time)")
    print(f"  Fall Events    : {len(fall_events)}")
    if fall_events:
        print(f"\n  Fall Timestamps:")
        for i, t in enumerate(fall_events, 1):
            print(f"    Fall #{i} — at {t}")
    else:
        print(f"\n  ✅ No falls detected in this video!")
    print("=" * 55)
# ─────────────────────────────────────────
# MAIN VIDEO DETECTION LOOP
# ─────────────────────────────────────────
def main():
    print("\n📂 Opening file browser — select your video file...")
    video_path = select_video_file()
    if not video_path:
        print("❌ No file selected. Exiting.")
        return
    print(f"✅ Video selected: {os.path.basename(video_path)}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Cannot open video: {video_path}")
        return
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_video    = cap.get(cv2.CAP_PROP_FPS)
    width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # ── Frame delay for real-time speed ──
    # How many ms to wait between frames to match video FPS
    frame_delay_ms = int(1000.0 / fps_video) if fps_video > 0 else 33
    print(f"\n📹 Video Info:")
    print(f"   Resolution : {width}x{height}")
    print(f"   FPS        : {fps_video:.1f}")
    print(f"   Frames     : {total_frames}")
    print(f"   Duration   : {total_frames/fps_video:.1f} seconds")
    print(f"   Frame delay: {frame_delay_ms}ms per frame")
    print(f"   Frame skip : every {FRAME_SKIP} frames processed")
    print(f"\n▶  Processing at REAL VIDEO SPEED...\n")
    print(f"   SPACE=Pause | Q=Quit | S=Screenshot | R=Reset\n")
    # ── State variables ──
    frame_buffer     = deque(maxlen=SEQUENCE_LENGTH)
    frame_count      = 0
    processed_count  = 0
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
    # ── Statistics ──
    fall_events  = []
    fall_count   = 0
    paused       = False
    frame        = None
    start_time   = time.time()
    # ── FPS tracking ──
    fps_start_time = time.time()
    fps_counter    = 0
    current_fps    = 0.0
    while True:
        # ── Handle pause ──
        if paused:
            if frame is not None:
                cv2.imshow(
                    "Smart Fall Detection — VIDEO MODE | Vanshika | SRHU",
                    frame
                )
            key = cv2.waitKey(30) & 0xFF
            if key == ord('q'):
                print("\n👋 Exiting...")
                break
            elif key == ord(' '):
                paused = False
                print("▶  Resumed")
            elif key == ord('s') and frame is not None:
                save_screenshot(frame, "manual")
            continue
        # ── Frame timing — match real video speed ──
        frame_start = time.time()
        ret, frame = cap.read()
        if not ret:
            print("\n✅ Video ended.")
            break
        frame_count += 1
        # ── FPS calculation ──
        fps_counter += 1
        fps_elapsed  = time.time() - fps_start_time
        if fps_elapsed >= 1.0:
            current_fps    = fps_counter / fps_elapsed
            fps_counter    = 0
            fps_start_time = time.time()
        # ── FRAME SKIP LOGIC ──
        # Only process every Nth frame through MediaPipe + Model
        # But DISPLAY every frame → smooth video playback!
        should_process = (frame_count % FRAME_SKIP == 0)
        if should_process:
            processed_count += 1
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # ── Extract keypoints ──
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=frame_rgb
            )
            result    = landmarker.detect(mp_image)
            last_result = result
            kp_raw = np.zeros(99)
            if result.pose_landmarks and len(result.pose_landmarks) > 0:
                raw = []
                for landmark in result.pose_landmarks[0]:
                    raw.extend([landmark.x, landmark.y, landmark.z])
                kp_raw  = np.array(raw)
                last_kp = kp_raw.copy()
            kp_normalized = normalize(kp_raw)
            frame_buffer.append(kp_normalized)
            # ── Run model when buffer full ──
            if len(frame_buffer) == SEQUENCE_LENGTH:
                sequence   = np.array(frame_buffer)[np.newaxis, :, :]
                pred       = model.predict(sequence, verbose=0)
                fall_prob  = float(pred[0][1])
                model_fall = fall_prob >= threshold
                geo_fall, geo_reason, is_standing = check_body_geometry(last_kp)
                both_confirmed = model_fall and geo_fall and (not is_standing)
                # ── Fall state machine ──
                if both_confirmed:
                    normal_streak = 0
                    if not countdown_active:
                        countdown_active = True
                        fall_start_time  = time.time()
                        alert_sent       = False
                        print(f"⚠  Fall detected! Frame={frame_count} "
                              f"Prob={fall_prob:.3f} | Geo={geo_reason}")
                    elapsed = time.time() - fall_start_time
                    if elapsed >= FALL_CONFIRM_SECS and not alert_sent:
                        alert_active = True
                        alert_sent   = True
                        alert_time   = time.time()
                        fall_count  += 1
                        ts = time.strftime("%H:%M:%S")
                        fall_events.append(ts)
                        print(f"\n🚨 FALL #{fall_count} CONFIRMED at {ts}!")
                        save_screenshot(frame, "fall")
                else:
                    if countdown_active and not alert_sent:
                        normal_streak += 1
                        if normal_streak >= NORMAL_STREAK_NEEDED:
                            print(f"✓  Reset | prob={fall_prob:.3f}")
                            countdown_active = False
                            fall_start_time  = None
                            normal_streak    = 0
                            alert_active     = False
                    elif not alert_sent:
                        countdown_active = False
                        fall_start_time  = None
                        normal_streak    = 0
                        alert_active     = False
        # ── AUTO RESET after alert ──
        if alert_sent and alert_active and alert_time is not None:
            if time.time() - alert_time >= AUTO_RESET_SECS:
                print(f"🔄 Auto-reset after {AUTO_RESET_SECS}s")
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
        # ── Draw skeleton on EVERY frame (smooth display) ──
        if last_result is not None:
            frame = draw_skeleton(frame, last_result)
        # ── Draw UI on every frame ──
        frame = draw_ui(
            frame, fall_prob, frame_count, total_frames, fps_video,
            model_fall, geo_fall, geo_reason, is_standing,
            both_confirmed, fall_start_time,
            alert_active, countdown_active,
            fall_count, paused, current_fps
        )
        cv2.imshow("Smart Fall Detection — VIDEO MODE | Vanshika | SRHU", frame)
        # ── Keys ──
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\n👋 Exiting...")
            break
        elif key == ord(' '):
            paused = True
            print("⏸  Paused")
        elif key == ord('s'):
            save_screenshot(frame, "manual")
        elif key == ord('r'):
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
            print("🔄 Manual reset")
        # ── Timing control — match real video FPS ──
        # Calculate how long processing took
        processing_time_ms = (time.time() - frame_start) * 1000
        # How long to wait to match original video FPS
        wait_ms = max(1, int(frame_delay_ms - processing_time_ms))
        # Extra wait using cv2 (replaces the waitKey(1) above for timing)
        if wait_ms > 1:
            cv2.waitKey(wait_ms)
    processing_time = time.time() - start_time
    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()
    show_summary(video_path, frame_count, fps_video,
                 fall_events, processing_time)
if __name__ == "__main__":
    main()
