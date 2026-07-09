import cv2
import pyautogui
import mediapipe as mp
import numpy as np
import torch
import time
import keyboard
import joblib
from torch import nn
from collections import deque
import warnings
import os

# ===================== CONFIG =====================
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message="Trying to unpickle estimator"
)

CAM_INDEX = 1
SEQ_LEN = 5
IMG_W, IMG_H = 128, 32

MODEL_PATH = r"D:\Eye_Gaze_Control\models\gaze_model.pth"
CALIB_PATH = r"D:\Eye_Gaze_Control\models\calibration_cnn_lstm_ui.npz"
SVM_PATH   = r"D:\Eye_Gaze_Control\models\blink_svm.pkl"

SMOOTHING = 0.85
MAX_MOVE = 18
DEADZONE = 0.05
CLICK_COOLDOWN = 0.8

pyautogui.FAILSAFE = False
SCREEN_W, SCREEN_H = pyautogui.size()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= CNN + LSTM =====================

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU()
        )

    def forward(self, x):
        return self.net(x).view(x.size(0), -1)

class GazeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = CNN()
        self.lstm = nn.LSTM(64 * 4 * 16, 128, batch_first=True)
        self.fc = nn.Linear(128, 2)

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)
        f = self.cnn(x)
        f = f.view(B, T, -1)
        o, _ = self.lstm(f)
        return self.fc(o[:, -1])

# ================= LOAD MODELS ====================

model = GazeModel().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

calib = np.load(CALIB_PATH)
ax, bx = calib["ax"], calib["bx"]
ay, by = calib["ay"], calib["by"]

blink_data = joblib.load(SVM_PATH)
svm = blink_data["clf"]
BLINK_FEATURES = svm.n_features_in_

# ================= MEDIAPIPE ======================

mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

LEFT_EYE_IDX  = [33,133,160,159,158,144,145,153]
RIGHT_EYE_IDX = [362,263,387,386,385,373,374,380]

LEFT_EAR = (159,145,33,133)
RIGHT_EAR = (386,374,362,263)

# ================= HELPERS ========================

def crop_eye(frame, lm, idx):
    h, w, _ = frame.shape
    pts = np.array([(int(lm[i].x * w), int(lm[i].y * h)) for i in idx])
    x, y, w2, h2 = cv2.boundingRect(pts)
    pad = int(0.4 * w2)
    eye = frame[max(0,y-pad):min(h,y+h2+pad),
                max(0,x-pad):min(w,x+w2+pad)]
    if eye.size == 0:
        return None
    return cv2.resize(eye, (IMG_W // 2, IMG_H))

def preprocess_eyes(le, re):
    both = np.hstack([le, re]).astype(np.float32) / 255.0
    return np.transpose(both, (2,0,1))

def ear(lm, w, h, t, b, l, r):
    p1 = np.array([lm[t].x*w, lm[t].y*h])
    p2 = np.array([lm[b].x*w, lm[b].y*h])
    p3 = np.array([lm[l].x*w, lm[l].y*h])
    p4 = np.array([lm[r].x*w, lm[r].y*h])
    return np.linalg.norm(p1-p2) / np.linalg.norm(p3-p4)

# ================= MAIN ===========================

def main():
    cap = cv2.VideoCapture(CAM_INDEX)
    WINDOW = "CNN-LSTM Eye Gaze Cursor"
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    eye_seq = deque(maxlen=SEQ_LEN)
    ear_seq = deque(maxlen=BLINK_FEATURES)

    neutral_H = None
    neutral_V = None

    cursor_x, cursor_y = pyautogui.position()
    cursor_x, cursor_y = float(cursor_x), float(cursor_y)

    smooth_dx = smooth_dy = 0.0
    last_click = 0
    preview_visible = True

    print("LOOK STRAIGHT → PRESS SPACE")
    print("BLINK = CLICK")
    print("CTRL + ALT + Q = EXIT")

    while cap.isOpened():

        if keyboard.is_pressed("ctrl+alt+q"):
            break

        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        res = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        # ---------- NO FACE ----------
        if not res.multi_face_landmarks:
            cv2.putText(frame, "NO FACE - PAUSED",
                        (30,40), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0,0,255), 3)
            cv2.imshow(WINDOW, frame)
            cv2.waitKey(1)
            continue

        lm = res.multi_face_landmarks[0].landmark

        # ---------- EYES ----------
        le = crop_eye(frame, lm, LEFT_EYE_IDX)
        re = crop_eye(frame, lm, RIGHT_EYE_IDX)
        if le is None or re is None:
            continue

        eye_seq.append(preprocess_eyes(le, re))

        # ---------- BLINK ----------
        e = (ear(lm,w,h,*LEFT_EAR) + ear(lm,w,h,*RIGHT_EAR)) / 2
        ear_seq.append(e)

        blink_text = "OPEN"
        if len(ear_seq) == BLINK_FEATURES:
            X = np.array(ear_seq).reshape(1, BLINK_FEATURES)
            if svm.predict(X)[0] == 1 and time.time() - last_click > CLICK_COOLDOWN:
                pyautogui.click()
                last_click = time.time()
                blink_text = "CLICK"

        # ---------- GAZE ----------
        if len(eye_seq) == SEQ_LEN:
            inp = torch.tensor(np.array(eye_seq)).unsqueeze(0).to(device)
            with torch.no_grad():
                H, V = model(inp).cpu().numpy()[0]

            if keyboard.is_pressed("space"):
                neutral_H, neutral_V = H, V
                smooth_dx = smooth_dy = 0
                time.sleep(0.4)

            if neutral_H is not None:
                dx = H - neutral_H
                dy = V - neutral_V

                smooth_dx = SMOOTHING * smooth_dx + (1 - SMOOTHING) * dx
                smooth_dy = SMOOTHING * smooth_dy + (1 - SMOOTHING) * dy

                cursor_x += np.clip(ax * smooth_dx, -MAX_MOVE, MAX_MOVE)
                cursor_y += np.clip(ay * smooth_dy, -MAX_MOVE, MAX_MOVE)

                cursor_x = np.clip(cursor_x, 0, SCREEN_W)
                cursor_y = np.clip(cursor_y, 0, SCREEN_H)

                pyautogui.moveTo(int(cursor_x), int(cursor_y))

        # ---------- UI ----------
        cv2.putText(frame, "CNN-LSTM Eye Gaze Cursor",
                    (20,30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0,255,0), 2)

        cv2.putText(frame,
                    "SPACE = Calibrate | BLINK = Click | CTRL+ALT+Q = Exit",
                    (20,60), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0,255,255), 2)

        cv2.putText(frame,
                    f"Cursor: X={int(cursor_x)}  Y={int(cursor_y)}",
                    (20,90), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255,255,0), 2)

        status = "CALIBRATED" if neutral_H is not None else "NOT CALIBRATED"
        cv2.putText(frame,
                    f"Status: {status} | Blink: {blink_text}",
                    (20,120), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0,255,0), 2)

        cv2.imshow(WINDOW, frame)
        cv2.waitKey(1)

    cap.release()
    cv2.destroyAllWindows()
    print("Exited cleanly.")

if __name__ == "__main__":
    main()
