import streamlit as st
import cv2
import numpy as np
import tempfile
import time
import pickle
import mediapipe as mp
from collections import deque

# =========================
# CONFIG
# =========================
PREDICTION_INTERVAL = 5
WINDOW_SIZE = 30
VOTING_WINDOW = 40
VIOLENCE_RATIO = 0.7
MIN_MOTION = 2.0
FRAME_RESIZE = (640, 360)

MODEL_PATH = "violence_model_svm.pkl"

# =========================
# LOAD MODEL
# =========================
with open(MODEL_PATH, "rb") as f:
    data = pickle.load(f)

svm_model = data["model"]
scaler = data["scaler"]

# =========================
# MEDIAPIPE
# =========================
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

# =========================
# FEATURE FUNCTIONS
# =========================
def extract_motion(prev_frame, frame):
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
    )

    magnitude = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
    return np.array([magnitude.mean(), magnitude.std()])


def extract_centroid(prev_frame, frame):
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    diff = cv2.absdiff(prev_gray, gray)
    moments = cv2.moments(diff)

    if moments["m00"] != 0:
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
    else:
        cx, cy = 0, 0

    return np.array([np.sqrt(cx**2 + cy**2)])

# =========================
# POSE FEATURE
# =========================
def get_pose_movement(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)

    if results.pose_landmarks:
        pts = []
        for lm in results.pose_landmarks.landmark:
            pts.append([lm.x, lm.y])
        pts = np.array(pts)
        spread = np.std(pts)
        return spread
    return 0

# =========================
# UI
# =========================
st.title("🎥 Violence Detection (Pose Enhanced)")

video_file = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])

if video_file:

    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(video_file.read())

    cap = cv2.VideoCapture(tfile.name)

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0:
        fps = 25

    frame_delay = 1 / fps
    frame_placeholder = st.empty()

    ret, prev_frame = cap.read()

    if not ret:
        st.error("Error reading video")

    else:
        prev_frame = cv2.resize(prev_frame, FRAME_RESIZE)

        feature_window = []
        vote_queue = deque(maxlen=VOTING_WINDOW)

        label = "NON-VIOLENCE"
        color = (0, 255, 0)

        frame_count = 0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        for _ in range(total_frames):

            start_time = time.time()

            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.resize(frame, FRAME_RESIZE)
            frame_count += 1

            if frame_count % PREDICTION_INTERVAL == 0:

                motion = extract_motion(prev_frame, frame)
                centroid = extract_centroid(prev_frame, frame)
                pose_movement = get_pose_movement(frame)

                # -------------------------
                # FILTER: ignore low motion
                # -------------------------
                if motion[0] < MIN_MOTION:
                    vote_queue.append(0)

                else:
                    feature_window.append((motion, centroid))
                    if len(feature_window) > WINDOW_SIZE:
                        feature_window.pop(0)

                    motion_avg = np.mean([f[0] for f in feature_window], axis=0)
                    centroid_avg = np.mean([f[1] for f in feature_window], axis=0)

                    features = np.concatenate([motion_avg, centroid_avg]).reshape(1, -1)
                    features_scaled = scaler.transform(features)

                    pred = svm_model.predict(features_scaled)[0]

                    # -------------------------
                    # POSE CONDITION (KEY)
                    # -------------------------
                    if pose_movement < 0.015:
                        pred = int(pred * 0.5)

                    vote_queue.append(pred)

                # -------------------------
                # TEMPORAL VOTING
                # -------------------------
                if len(vote_queue) > 10:
                    ratio = sum(vote_queue) / len(vote_queue)

                    if ratio > VIOLENCE_RATIO:
                        label = "VIOLENCE"
                        color = (0, 0, 255)
                    else:
                        label = "NON-VIOLENCE"
                        color = (0, 255, 0)

                prev_frame = frame

            # -------------------------
            # DISPLAY
            # -------------------------
            display_frame = frame.copy()

            cv2.rectangle(display_frame, (0, 0), (350, 60), color, -1)
            cv2.putText(display_frame, label, (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            frame_placeholder.image(display_frame, channels="BGR")

            elapsed = time.time() - start_time
            if elapsed < frame_delay:
                time.sleep(frame_delay - elapsed)

        cap.release()