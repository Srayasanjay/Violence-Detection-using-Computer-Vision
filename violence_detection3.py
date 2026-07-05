import streamlit as st
import cv2
import torch
import torch.nn as nn
import numpy as np
import tempfile
import time
from sklearn.preprocessing import StandardScaler

# =========================
# CONFIG (TUNE THESE)
# =========================
PREDICTION_INTERVAL = 5
WINDOW_SIZE = 30
SMOOTH_SIZE = 40
VIOLENCE_THRESHOLD = 25

CONF_THRESHOLD = 0.7
MARGIN = 0.2

SMALL_CENTROID = 5
LOW_MOTION = 2.0

FRAME_RESIZE = (640, 360)

MODEL_PATH = "violence_model_attention.pth"
TRAIN_FEATURES_PATH = "rwf_features.pt"

# =========================
# MODEL
# =========================
class ViolenceModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.motion_fc = nn.Linear(2, 32)
        self.centroid_fc = nn.Linear(1, 32)

        self.attention = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
            nn.Softmax(dim=1)
        )

        self.classifier = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2)
        )

    def forward(self, motion, centroid):

        m = self.motion_fc(motion)
        c = self.centroid_fc(centroid)

        combined = torch.cat([m, c], dim=1)

        weights = self.attention(combined)

        m_weighted = m * weights[:, 0:1]
        c_weighted = c * weights[:, 1:2]

        fusion = torch.cat([m_weighted, c_weighted], dim=1)

        return self.classifier(fusion)

# =========================
# LOAD MODEL + SCALERS
# =========================
model = ViolenceModel()
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

train_data = torch.load(TRAIN_FEATURES_PATH)
motion_train = train_data["motion"].numpy()
centroid_train = train_data["centroid"].numpy()

scaler_motion = StandardScaler().fit(motion_train)
scaler_centroid = StandardScaler().fit(centroid_train)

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

    distance = np.sqrt(cx**2 + cy**2)

    return np.array([distance])

# =========================
# UI
# =========================
st.title("🎥 Violence Detection (Improved + Stable + Reduced False Positives)")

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
        prob_history = []
        violence_counter = 0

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

                feature_window.append((motion, centroid))
                if len(feature_window) > WINDOW_SIZE:
                    feature_window.pop(0)

                motion_avg = np.mean([f[0] for f in feature_window], axis=0)
                centroid_avg = np.mean([f[1] for f in feature_window], axis=0)

                motion_scaled = scaler_motion.transform(motion_avg.reshape(1, -1))
                centroid_scaled = scaler_centroid.transform(centroid_avg.reshape(1, -1))

                motion_tensor = torch.tensor(motion_scaled, dtype=torch.float32)
                centroid_tensor = torch.tensor(centroid_scaled, dtype=torch.float32)

                # =========================
                # MODEL PREDICTION
                # =========================
                with torch.no_grad():
                    outputs = model(motion_tensor, centroid_tensor)
                    probs = torch.softmax(outputs, dim=1)

                    violence_prob = probs[0][1].item()
                    non_violence_prob = probs[0][0].item()

                # =========================
                # FALSE POSITIVE FILTERS
                # =========================
                if centroid_avg[0] < SMALL_CENTROID and motion_avg[0] < LOW_MOTION:
                    violence_prob *= 0.5

                # =========================
                # SMOOTHING
                # =========================
                prob_history.append(violence_prob)
                if len(prob_history) > SMOOTH_SIZE:
                    prob_history.pop(0)

                avg_prob = np.mean(prob_history)

                # =========================
                # FINAL DECISION (margin-based)
                # =========================
                if avg_prob > CONF_THRESHOLD and (violence_prob - non_violence_prob) > MARGIN:
                    smooth_pred = 1
                else:
                    smooth_pred = 0

                # =========================
                # TEMPORAL STABILITY
                # =========================
                if smooth_pred == 1:
                    violence_counter += 1
                else:
                    violence_counter = 0

                if violence_counter > VIOLENCE_THRESHOLD:
                    label = "VIOLENCE"
                    color = (0, 0, 255)
                else:
                    label = "NON-VIOLENCE"
                    color = (0, 255, 0)

                prev_frame = frame

            # =========================
            # DISPLAY
            # =========================
            display_frame = frame.copy()

            cv2.rectangle(display_frame, (0, 0), (400, 60), color, -1)
            cv2.putText(display_frame, label, (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            # Debug confidence
            if len(prob_history) > 0:
                cv2.putText(display_frame, f"Conf: {avg_prob:.2f}",
                            (250, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (255, 255, 255), 2)


            
            frame_placeholder.image(display_frame, channels="BGR")

            elapsed = time.time() - start_time
            if elapsed < frame_delay:
                time.sleep(frame_delay - elapsed)

        cap.release()