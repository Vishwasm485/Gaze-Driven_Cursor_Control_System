import os
import cv2
import torch
import numpy as np
import mediapipe as mp
from torch import nn

# =============== CONFIG =================

BASE = r"D:\Eye_Gaze_Control"
MODEL_PATH = r"D:\Eye_Gaze_Control\models\gaze_model.pth"
CALIB_SAVE = r"D:\Eye_Gaze_Control\models\calibration_cnn_lstm_ui.npz"
EYE_SAVE_DIR = r"D:\Eye_Gaze_Control\calibration_eyes"

IMG_W, IMG_H = 128, 32
SEQ_LEN = 5
WIDTH, HEIGHT = 1280, 720

LEFT_EYE_IDX = [33,133,160,159,158,144,145,153]

os.makedirs(EYE_SAVE_DIR, exist_ok=True)
CAM_INDEX = 1
WINDOW_NAME = "Eye Calibration"
CAM_WINDOW = "Camera"

TOP_BAR = 60
BOTTOM_BAR = 60
SIDE_MARGIN = 80


# =======================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------- MODEL (EXACT COPY FROM TRAINING) --------

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.ReLU()
        )

    def forward(self, x):
        x = self.net(x)
        return x.view(x.size(0), -1)

class GazeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = CNN()
        self.lstm = nn.LSTM(64 * 4 * 16, 128, batch_first=True)
        self.fc = nn.Linear(128, 2)

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.view(B*T, C, H, W)
        feat = self.cnn(x)
        feat = feat.view(B, T, -1)
        out, _ = self.lstm(feat)
        return self.fc(out[:, -1])

# -------- LOAD MODEL --------

model = GazeModel().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

# -------- MEDIAPIPE --------

mp_face = mp.solutions.face_mesh.FaceMesh(refine_landmarks=True)

# -------- SCREEN POINTS --------

def build_grid():
    l = SIDE_MARGIN
    r = WIDTH - SIDE_MARGIN
    t = TOP_BAR + 40
    b = HEIGHT - BOTTOM_BAR - 40

    # 4 columns
    x1 = l
    x2 = l + (r - l) // 3
    x3 = l + 2 * (r - l) // 3
    x4 = r

    # 3 rows
    y1 = t
    y2 = (t + b) // 2
    y3 = b

    return [
        (x1,y1),(x2,y1),(x3,y1),(x4,y1),
        (x1,y2),(x2,y2),(x3,y2),(x4,y2),
        (x1,y3),(x2,y3),(x3,y3),(x4,y3)
    ]


# -------- EYE CROP --------

RIGHT_EYE_IDX = [362,263,387,386,385,373,374,380]

def crop_both_eyes(frame, lm):
    h,w,_ = frame.shape

    def crop(idx):
        pts = np.array([(int(lm[i].x*w), int(lm[i].y*h)) for i in idx])
        x,y,w2,h2 = cv2.boundingRect(pts)
        pad = int(0.4*w2)
        eye = frame[max(0,y-pad):min(h,y+h2+pad),
                    max(0,x-pad):min(w,x+w2+pad)]
        if eye.size == 0:
            return None
        return cv2.resize(eye, (IMG_W//2, IMG_H))

    left = crop(LEFT_EYE_IDX)
    right = crop(RIGHT_EYE_IDX)

    if left is None or right is None:
        return None

    both = np.hstack([left, right])
    both = both.astype(np.float32) / 255.0
    return np.transpose(both, (2,0,1))

def draw_header(ui):
    cv2.rectangle(ui, (0,0), (WIDTH,TOP_BAR), (240,240,240), -1)
    cv2.putText(
        ui, "GAZE Calibration",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9, (0,0,0), 2
    )

def draw_footer(ui, txt):
    cv2.rectangle(
        ui,
        (0, HEIGHT-BOTTOM_BAR),
        (WIDTH, HEIGHT),
        (240,240,240),
        -1
    )
    cv2.putText(
        ui, txt,
        (20, HEIGHT-20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (0,0,0), 2
    )


# -------- MAIN CALIBRATION --------

def main():
    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        print("Camera not accessible")
        return


    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(
        WINDOW_NAME,
        cv2.WND_PROP_FULLSCREEN,
        cv2.WINDOW_FULLSCREEN
    )
    cv2.namedWindow(CAM_WINDOW, cv2.WINDOW_NORMAL)

    feats = []
    xs = []
    ys = []
    img_id = 0

    points = build_grid()

    for i, (tx, ty) in enumerate(points):

        while True:
            ret, frame = cap.read()
            frame = cv2.flip(frame, 1)
            res = mp_face.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            # -------- UI --------
            ui = np.ones((HEIGHT, WIDTH, 3), np.uint8) * 255
            draw_header(ui)
            draw_footer(
                ui,
                f"Point {i+1}/{len(points)}   Look at the red dot and press ENTER"
            )

            cv2.circle(ui, (tx,ty), 18, (0,0,255), 2)
            cv2.circle(ui, (tx,ty), 5, (0,0,255), -1)

            cv2.imshow(WINDOW_NAME, ui)
            cv2.imshow(CAM_WINDOW, frame)

            key = cv2.waitKey(1) & 0xFF

            # -------- CAPTURE ONLY ON ENTER --------
            if key in (13,10) and res.multi_face_landmarks:
                seq = []

                for _ in range(SEQ_LEN):
                    ret, f = cap.read()
                    f = cv2.flip(f, 1)
                    r = mp_face.process(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
                    if not r.multi_face_landmarks:
                        continue

                    eye = crop_both_eyes(
                        f,
                        r.multi_face_landmarks[0].landmark
                    )
                    if eye is not None:
                        seq.append(eye)

                if len(seq) == SEQ_LEN:
                    inp = torch.tensor(np.array(seq)).unsqueeze(0).to(device)
                    with torch.no_grad():
                        gaze = model(inp).cpu().numpy()[0]

                    feats.append(gaze)
                    xs.append(tx)
                    ys.append(ty)

                    for e in seq:
                        img_id += 1
                        cv2.imwrite(
                            os.path.join(EYE_SAVE_DIR, f"eye_{img_id:03d}.jpg"),
                            np.transpose(e, (1,2,0)) * 255
                        )

                    break

            if key == 27:
                cap.release()
                cv2.destroyAllWindows()
                return

    cap.release()
    cv2.destroyAllWindows()

    # -------- RMSE --------
    feats = np.array(feats)
    xs = np.array(xs)
    ys = np.array(ys)

    ax, bx = np.polyfit(feats[:,0], xs, 1)
    ay, by = np.polyfit(feats[:,1], ys, 1)

    px = ax*feats[:,0] + bx
    py = ay*feats[:,1] + by

    rmse = np.sqrt(np.mean((px-xs)**2 + (py-ys)**2))

    np.savez(
        CALIB_SAVE,
        ax=ax, bx=bx,
        ay=ay, by=by,
        rmse=rmse
    )

    print(f"Calibration completed | RMSE = {rmse:.2f}px")


if __name__ == "__main__":
    main()
