# ============================================================
# Smart Vision-Based Fall Detection System
# Real-Time Detection using Webcam
# 
# ============================================================

import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from collections import deque
import time

# ─────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────
NORM_MIN_PATH   = r"C:\Users\adm\FallDetection_Project\norm_min.npy"
NORM_MAX_PATH   = r"C:\Users\adm\FallDetection_Project\norm_max.npy"
THRESHOLD_PATH  = r"C:\Users\adm\FallDetection_Project\best_threshold.npy"
POSE_MODEL_PATH = r"C:\Users\adm\FallDetection_Project\pose_landmarker.task"
WEIGHTS_PATH    = r"C:\Users\adm\FallDetection_Project\model_weights.weights.h5"
SAVE_PATH       = r"C:\Users\adm\FallDetection_Project"

SEQUENCE_LENGTH   = 30    # frames per sequence
FALL_CONFIRM_SECS = 3     # seconds fall must persist before alert
AUTO_RESET_SECS   = 5     # seconds after alert before auto-reset
WEBCAM_INDEX      = 0     # 0 = built-in webcam
FALL_THRESHOLD    = 0.75  # override — raised for real-world webcam

# ─────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────
print("Loading model...")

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
threshold = FALL_THRESHOLD   # use fixed override, not the saved 0.4

print(f" Model loaded")
print(f"   Threshold  : {threshold}")
print(f"   Norm range : {X_min:.4f} to {X_max:.4f}")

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
print(" MediaPipe loaded")

# ─────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────
def normalize(kp):
    return (kp - X_min) / (X_max - X_min)


def check_body_geometry(keypoints_99):
    """
    Geometric rule-based second filter.
    Checks if body landmarks match a fallen posture.
    Returns (is_fall: bool, reason: str)
    """
    if np.all(keypoints_99 == 0):
        return False, "no-detection"

    kp = keypoints_99.reshape(33, 3)

    # Landmark indices
    NOSE           = 0
    LEFT_SHOULDER  = 11
    RIGHT_SHOULDER = 12
    LEFT_HIP       = 23
    RIGHT_HIP      = 24
    LEFT_KNEE      = 25
    RIGHT_KNEE     = 26
    LEFT_ANKLE     = 27
    RIGHT_ANKLE    = 28

    def visible(idx):
        """Check if landmark has non-zero coordinates"""
        return not np.all(kp[idx] == 0)

    # Y coordinates (0=top, 1=bottom of frame)
    nose_y      = kp[NOSE][1]
    l_shoulder_y = kp[LEFT_SHOULDER][1]
    r_shoulder_y = kp[RIGHT_SHOULDER][1]
    shoulder_y  = (l_shoulder_y + r_shoulder_y) / 2
    l_hip_y     = kp[LEFT_HIP][1]
    r_hip_y     = kp[RIGHT_HIP][1]
    hip_y       = (l_hip_y + r_hip_y) / 2

    # X coordinates
    l_shoulder_x = kp[LEFT_SHOULDER][0]
    r_shoulder_x = kp[RIGHT_SHOULDER][0]
    l_hip_x      = kp[LEFT_HIP][0]
    r_hip_x      = kp[RIGHT_HIP][0]

    # ── Check 1: Body is HORIZONTAL ──
    # Vertical distance between shoulder and hip is very small
    # In standing: shoulder_y much less than hip_y (big gap)
    # In fallen:   shoulder_y ≈ hip_y (small gap)
    vert_gap = abs(hip_y - shoulder_y)
    is_horizontal = vert_gap < 0.15

    # ── Check 2: Shoulders are WIDER than tall ──
    # In a fall, person lies sideways — shoulders spread horizontally
    shoulder_width = abs(l_shoulder_x - r_shoulder_x)
    body_height    = vert_gap
    wide_body = shoulder_width > body_height * 1.5 if body_height > 0 else False

    # ── Check 3: Head dropped to hip level ──
    head_hip_gap = abs(nose_y - hip_y)
    head_dropped = head_hip_gap < 0.15

    # ── Check 4: Lower body not visible ──
    knees_missing  = (not visible(LEFT_KNEE)) and (not visible(RIGHT_KNEE))
    ankles_missing = (not visible(LEFT_ANKLE)) and (not visible(RIGHT_ANKLE))
    lower_body_gone = knees_missing and ankles_missing

    # ── Check 5: Hip higher than shoulders (upside down fall) ──
    hip_above_shoulders = hip_y < shoulder_y - 0.05

    # Count how many fall indicators are active
    fall_indicators = sum([
        is_horizontal,
        wide_body,
        head_dropped,
        lower_body_gone,
        hip_above_shoulders
    ])

    # Need at least 2 indicators to confirm fall geometry
    is_fall = fall_indicators >= 2

    reasons = []
    if is_horizontal:    reasons.append("horizontal")
    if wide_body:        reasons.append("wide-body")
    if head_dropped:     reasons.append("head-drop")
    if lower_body_gone:  reasons.append("no-lower-body")
    if hip_above_shoulders: reasons.append("hip-above-shoulder")

    reason_str = "+".join(reasons) if reasons else "none"
    return is_fall, reason_str


def draw_skeleton(frame, result):
    """Draw pose skeleton on frame."""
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


def draw_ui(frame, fall_prob, frame_count,
            model_fall, geo_fall, geo_reason,
            both_confirmed, fall_start_time,
            alert_active, countdown_active):
    """Draw all UI elements on frame."""
    h, w = frame.shape[:2]

    # ── Status bar ──
    # Green  = Normal
    # Orange = Model says fall but geometry not confirmed yet
    # Red    = Both confirmed — FALL
    if both_confirmed or alert_active:
        status_color = (0, 0, 220)      # Red
        status_text  = "!! FALL DETECTED !!"
    elif model_fall:
        status_color = (0, 140, 255)    # Orange — model triggered, geometry not yet
        status_text  = "WARNING: Possible Fall..."
    else:
        status_color = (0, 150, 0)      # Green
        status_text  = "NORMAL"

    cv2.rectangle(frame, (0, 0), (w, 60), status_color, -1)
    cv2.putText(frame, status_text, (15, 43),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)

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

    # Threshold marker on bar
    thresh_x = bar_x + int(bar_w * threshold)
    cv2.line(frame, (thresh_x, bar_y),
             (thresh_x, bar_y + bar_h), (255, 255, 0), 2)

    cv2.putText(frame, f"Fall Prob: {fall_prob:.2f}  (threshold={threshold})",
                (bar_x, bar_y - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    # ── Buffer info ──
    buf = min(frame_count, SEQUENCE_LENGTH)
    cv2.putText(frame, f"Buffer: {buf}/{SEQUENCE_LENGTH}",
                (15, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1)

    # ── Geometry status ──
    geo_color = (0, 0, 255) if geo_fall else (0, 220, 0)
    geo_label = f"Geometry: {'FALL (' + geo_reason + ')' if geo_fall else 'OK'}"
    cv2.putText(frame, geo_label, (15, 128),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, geo_color, 1)

    # ── Model status ──
    mdl_color = (0, 0, 255) if model_fall else (0, 220, 0)
    mdl_label = f"Model: {'FALL' if model_fall else 'Normal'} ({fall_prob:.2f})"
    cv2.putText(frame, mdl_label, (15, 148),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, mdl_color, 1)

    # ── Countdown ──
    if countdown_active and fall_start_time is not None and not alert_active:
        elapsed   = time.time() - fall_start_time
        remaining = max(0.0, FALL_CONFIRM_SECS - elapsed)
        cv2.putText(frame, f"Confirming fall... {remaining:.1f}s remaining",
                    (15, 170),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)

    # ── Alert box at bottom ──
    if alert_active:
        cv2.rectangle(frame, (0, h - 65), (w, h), (0, 0, 180), -1)
        cv2.putText(frame, "ALERT TRIGGERED — Fall Confirmed!",
                    (10, h - 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        cv2.putText(frame, "Screenshot saved to FallDetection_Project folder",
                    (10, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 255), 1)

    # ── Controls ──
    cv2.putText(frame, "Q: Quit | R: Reset Alert",
                (w - 225, h - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

    return frame


def trigger_alert(frame):
    """Save screenshot and print alert."""
    timestamp       = time.strftime("%Y%m%d_%H%M%S")
    screenshot_path = f"{SAVE_PATH}\\fall_{timestamp}.jpg"
    saved = cv2.imwrite(screenshot_path, frame)
    print(f"\n FALL ALERT TRIGGERED!")
    if saved:
        print(f"   Screenshot saved: {screenshot_path}")
    else:
        print(f"    Screenshot FAILED to save at: {screenshot_path}")
    print(f"   (Twilio SMS — not configured yet)\n")
    return screenshot_path


# ─────────────────────────────────────────
# MAIN DETECTION LOOP
# ─────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(WEBCAM_INDEX)

    if not cap.isOpened():
        print(" Cannot open webcam.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\n Webcam opened")
    print(f"   Threshold      : {threshold}")
    print(f"   Confirm time   : {FALL_CONFIRM_SECS}s")
    print(f"   Buffer length  : {SEQUENCE_LENGTH} frames")
    print(f"\n▶  Running... Press Q to quit\n")

    # ── State variables ──
    frame_buffer      = deque(maxlen=SEQUENCE_LENGTH)
    frame_count       = 0
    fall_prob         = 0.0
    model_fall        = False
    geo_fall          = False
    geo_reason        = "none"
    both_confirmed    = False
    fall_start_time   = None
    countdown_active  = False
    alert_active      = False
    alert_sent        = False
    last_kp           = np.zeros(99)
    normal_streak     = 0            # consecutive normal frames after countdown starts
    NORMAL_STREAK_NEEDED = 10        # need 10 straight normal frames to reset countdown

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame")
            break

        frame_count += 1
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # ── Extract keypoints ──
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result   = landmarker.detect(mp_image)

        kp_raw = np.zeros(99)
        if result.pose_landmarks and len(result.pose_landmarks) > 0:
            raw = []
            for landmark in result.pose_landmarks[0]:
                raw.extend([landmark.x, landmark.y, landmark.z])
            kp_raw = np.array(raw)
            last_kp = kp_raw.copy()   # save for geometry check

        kp_normalized = normalize(kp_raw)
        frame_buffer.append(kp_normalized)

        # ── Draw skeleton ──
        frame = draw_skeleton(frame, result)

        # ── Run model when buffer full ──
        if len(frame_buffer) == SEQUENCE_LENGTH:
            sequence   = np.array(frame_buffer)[np.newaxis, :, :]
            pred       = model.predict(sequence, verbose=0)
            fall_prob  = float(pred[0][1])
            model_fall = fall_prob >= threshold

            # ── Geometry check on latest raw keypoints ──
            geo_fall, geo_reason = check_body_geometry(last_kp)

            # ── Both must agree ──
            both_confirmed = model_fall and geo_fall

            # ── Fall state machine ──
            if both_confirmed:
                normal_streak = 0   # reset normal streak — fall is active

                if not countdown_active:
                    # First frame both agree — START countdown
                    countdown_active = True
                    fall_start_time  = time.time()
                    alert_sent       = False
                    print(f"⚠  Fall detected! Prob={fall_prob:.3f} | "
                          f"Geometry={geo_reason} — confirming for {FALL_CONFIRM_SECS}s...")

                # Countdown is running — check if time completed
                elapsed = time.time() - fall_start_time
                if elapsed >= FALL_CONFIRM_SECS and not alert_sent:
                    alert_active = True
                    alert_sent   = True
                    alert_time        = None 
                    trigger_alert(frame)

            else:
                # Model OR geometry says normal
                if countdown_active and not alert_sent:
                    # Countdown in progress — don't reset immediately
                    # Wait for NORMAL_STREAK_NEEDED consecutive normal frames
                    normal_streak += 1
                    if normal_streak >= NORMAL_STREAK_NEEDED:
                        reason = "model-normal" if not model_fall else "geometry-normal"
                        print(f"✓  Reset — {reason} | prob={fall_prob:.3f}")
                        countdown_active = False
                        fall_start_time  = None
                        normal_streak    = 0
                        alert_active     = False
                    # else: keep countdown running — ignore brief normal flash
                elif not alert_sent:
                    # No countdown active — clean reset
                    countdown_active = False
                    fall_start_time  = None
                    normal_streak    = 0
                    alert_active     = False

        # ── AUTO RESET after alert ──
        # If alert was triggered, auto reset after AUTO_RESET_SECS seconds
        if alert_sent and alert_active:
            if alert_time is None:
                alert_time = time.time()
            elif time.time() - alert_time >= AUTO_RESET_SECS:
                print(f"🔄 Auto-reset after {AUTO_RESET_SECS}s")
                alert_active     = False
                alert_sent       = False
                alert_time       = None
                countdown_active = False
                fall_start_time  = None
                normal_streak    = 0
                model_fall       = False
                geo_fall         = False
                both_confirmed   = False

        # ── Draw UI ──
        frame = draw_ui(
            frame, fall_prob, frame_count,
            model_fall, geo_fall, geo_reason,
            both_confirmed, fall_start_time,
            alert_active, countdown_active
        )

        # ── Show ──
        cv2.imshow("Smart Fall Detection System — Vanshika | SRHU", frame)

        # ── Keys ──
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\n👋 Exiting...")
            break
        elif key == ord('r'):
            alert_active     = False
            alert_sent       = False
            countdown_active = False
            fall_start_time  = None
            model_fall       = False
            geo_fall         = False
            both_confirmed   = False
            print("🔄 Alert reset")

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()
    print("System stopped cleanly")


if __name__ == "__main__":
    main()
