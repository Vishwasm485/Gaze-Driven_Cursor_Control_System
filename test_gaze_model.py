import os
import cv2
import torch
import pandas as pd
import numpy as np
from train_gaze_model import GazeModel, IMG_W, IMG_H, SEQ_LEN

BASE = r"D:\gaze_driven_cursor"
EYE_DIR = os.path.join(BASE, "data", "eyes")
LABELS = os.path.join(BASE, "dataset", "gaze", "labels.csv")
MODEL = os.path.join(BASE, "models", "gaze_model.pth")

df = pd.read_csv(LABELS)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = GazeModel().to(device)
model.load_state_dict(torch.load(MODEL, map_location=device))
model.eval()

print("\nTesting model on random samples\n")

for idx in [10, 100, 500, 1000, 2000]:
    images = []

    for i in range(SEQ_LEN):
        img = cv2.imread(os.path.join(EYE_DIR, f"{idx+i+1:05d}.jpg"))
        img = cv2.resize(img, (IMG_W, IMG_H))
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2,0,1))
        images.append(img)

    x = torch.tensor([images], dtype=torch.float32).to(device)

    with torch.no_grad():
        pred = model(x).cpu().numpy()[0]

    real_yaw = df.iloc[idx]["yaw"]
    real_pitch = df.iloc[idx]["pitch"]

    print(f"Sample {idx}")
    print(" Real     :", round(real_yaw,2), round(real_pitch,2))
    print(" Predicted:", round(pred[0],2), round(pred[1],2))
    print("-"*40)
