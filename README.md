
🛡️ PoseGuard AI — Smart Vision-Based Fall Detection & Alert System

A real-time, non-wearable fall detection system for elderly and home-care monitoring, built using human pose estimation and deep learning.

📺 Watch Demo Video-  https://youtu.be/NT9G6h6zfno

📌 Overview

Accidental falls are one of the leading safety concerns for elderly individuals, post-surgical patients, and persons with limited mobility who live alone or with minimal supervision. Wearable devices are often uncomfortable, forgotten, or removed — precisely when they are needed most.

PoseGuard AI solves this by using an ordinary webcam or CCTV camera — no wearable device required. The system extracts skeletal body landmarks from live video using MediaPipe Pose, classifies motion sequences using a Bidirectional LSTM (BiLSTM) neural network, and cross-verifies every prediction with a rule-based body geometry check before confirming a fall. Once confirmed, the system can trigger an alert and automatically save a screenshot of the event for caregiver review.

✨ Key Features
🎯 Real-time pose-based fall detection — no wearables, no special hardware
🧠 BiLSTM deep learning model trained on 30-frame temporal sequences of 33-point body landmarks
✅ Dual-verification pipeline — deep learning prediction + geometric posture rules must both agree before an alert is raised, reducing false alarms
🚶 Standing guard filter — actively blocks false triggers when the person is clearly upright
⏱️ Configurable fall-confirmation delay — avoids alerting on brief, non-fall postures like bending or sitting quickly
📸 Automatic screenshot capture on confirmed fall events
🖥️ Two operating modes:
Live Webcam Mode (realtime_detection.py) — continuous real-time monitoring
Video Upload Mode (video_detection.py) — test the system on any pre-recorded video file
📊 Interactive Streamlit dashboard with live skeleton overlay, fall-probability meter, geometry status, countdown timer, and alert log
🏗️ How It Works
Camera / Video Input
        │
        ▼
MediaPipe Pose Estimation  →  33 body landmarks per frame (99-D vector)
        │
        ▼
Sliding Window Buffer  →  30 consecutive frames
        │
        ▼
BiLSTM Model  →  Fall probability score
        │
        ▼
Body Geometry Check  →  Independent rule-based posture verification
        │
        ▼
Both agree + persists for N seconds?  →  ✅ CONFIRMED FALL
        │
        ▼
Screenshot saved + Alert logged

The system requires both the deep learning model and the geometric rule layer to agree before escalating to an alert — a person merely bending down or sitting quickly will not trigger a false alarm, since one of the two checks will disagree.

📁 Repository Structure
FallDetection_Project/
├── realtime_detection.py       # Live webcam detection with Streamlit UI
├── video_detection.py          # Upload & analyze a pre-recorded video file
├── model_weights.weights.h5    # Trained BiLSTM model weights
├── fall_detection_model.keras  # Full saved model (alternate format)
├── pose_landmarker.task        # MediaPipe pose estimation model
├── norm_min.npy                # Min values used for feature normalization
├── norm_max.npy                # Max values used for feature normalization
├── best_threshold.npy          # Tuned decision threshold from evaluation
├── confusion_matrix_tuned.png  # Model evaluation result
├── screenshots/                # Auto-saved fall event screenshots
├── requirements.txt            # Python dependencies
└── README.md
⚙️ Installation

1. Clone the repository

bash
git clone https://github.com/Vanshika442/smart-fall-detection-system.git
cd smart-fall-detection-system

2. Install dependencies

bash
pip install -r requirements.txt

3. Verify required files are present

Make sure the following files exist in your project folder (already included in this repo):

model_weights.weights.h5
norm_min.npy
norm_max.npy
pose_landmarker.task

▶️ How to Run
Option 1 — Live Webcam Detection

Use this mode for continuous, real-time monitoring through your webcam or a connected CCTV camera.

bash
streamlit run realtime_detection.py

Once the app opens in your browser:

In the sidebar, set Project folder path to the folder containing your model files
Adjust detection settings if needed (camera index, sequence length, fall confirmation duration, detection threshold)

Click ▶️ Start Detection
The live feed will display the skeleton overlay, fall probability, geometry check status, and countdown timer
On a confirmed fall, an alert entry appears in the log and a screenshot is saved automatically

Click ⏹️ Stop Detection to end the session.

Option 2 — Video Upload Detection

Use this mode to test the system on a pre-recorded video file — useful for demos and evaluation without needing to perform a live fall.

bash
streamlit run video_detection.py

Once the app opens in your browser:

Set the Project folder path in the sidebar as above
Upload a video file (.mp4, .avi, .mov, .mkv, or .wmv) using the file uploader
Optionally adjust the frame skip setting to speed up processing on longer videos
Click ▶️ Start Detection

Watch the video processed frame-by-frame with live status, fall probability, geometry check, and a running fall counter
At the end of processing, a summary reports how many falls were detected and their timestamps
🔧 Configuration Options (Sidebar)
Setting	Description	Default
Project folder path	Directory containing model weights and support files	—
Camera index (live mode only)	Which connected camera to use	0
Sequence length	Number of frames per prediction window	30
Fall confirm duration	Seconds a fall posture must persist before alert	3.0s
Auto-reset duration	Seconds after an alert before the system resets	5.0s
Frame skip (video mode only)	Process every Nth frame for faster analysis	3
Fall probability threshold	Model confidence required to flag a possible fall	0.75

🧠 Model Details
Architecture: Bidirectional LSTM (128 units) → LSTM (64 units) → Dense layers → Softmax output
Input: 30-frame sequences of 99-dimensional pose vectors (33 MediaPipe landmarks × x, y, z)
Dataset: UR Fall Detection Dataset
Verification layer: Independent geometric rule check using shoulder/hip/knee/ankle landmark relationships (horizontal body, wide body, head drop, missing lower body, inverted hip position, and a standing-posture guard)

🎥 Demo

Watch the full working demonstration here: https://youtu.be/NT9G6h6zfno

📌 Notes
This system is a research/academic project and is not intended as a certified medical device.
Detection performance depends on camera angle, lighting, and distance from the subject; results may vary across different real-world camera setups compared to the training dataset.
Ensure adequate lighting and an unobstructed view of the monitored area for best results.
👩‍💻 Author

Vanshika Mahant B.Tech CSE (AI & ML), Swami Rama Himalayan University, Dehradun
![Fall Detection 2](screenshots/falldetect2.jpg)
