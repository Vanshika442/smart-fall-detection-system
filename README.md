# Smart Vision-Based Fall Detection and Alert System for Home Care

## Overview
This project is an AI-powered fall detection system designed for elderly and patient monitoring in home environments. The system uses computer vision and deep learning techniques to detect human falls in real-time using a webcam or uploaded video.

## Features
- Real-time fall detection using webcam
- Fall detection from uploaded video files
- Pose estimation using MediaPipe
- Deep learning-based classification model
- Alert-oriented monitoring system

## Technologies Used
- Python
- OpenCV
- MediaPipe
- TensorFlow/Keras
- NumPy
- Scikit-learn

## Files Description

### realtime_detection.py
Detects falls in real-time using laptop webcam/live camera feed.

### video_detection.py
Detects falls from uploaded video files.

## Model Files
- fall_detection_model.keras
- model_weights.weights.h5
- pose_landmarker.task

## How to Run

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Run Real-Time Detection
```bash
python realtime_detection.py
```

### Run Video Detection
```bash
python video_detection.py
```

## Future Improvements
- SMS/Email alert integration
- Mobile application support
- Cloud-based monitoring
- Multi-person fall detection

## Project Screenshots

### Fall Detection Output 1
![Fall Detection 1](screenshots/falldetect1.jpg)

### Fall Detection Output 2
![Fall Detection 2](screenshots/falldetect2.jpg)