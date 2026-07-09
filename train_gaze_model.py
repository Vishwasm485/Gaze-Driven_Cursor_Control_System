import os
import cv2
import torch
import pandas as pd
import numpy as np
from torch import nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ---------------- CONFIG ----------------
BASE = r"D:\gaze_driven_cursor"
EYE_DIR = os.path.join(BASE, "data", "eyes")
LABELS = os.path.join(BASE, "dataset", "gaze", "labels.csv")
MODEL_DIR = os.path.join(BASE, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

IMG_W, IMG_H = 128, 32
SEQ_LEN = 5
BATCH = 32
EPOCHS = 10
LR = 1e-3
# ----------------------------------------

class GazeDataset(Dataset):
    def __init__(self):
        self.df = pd.read_csv(LABELS)

    def __len__(self):
        return len(self.df) - SEQ_LEN

    def __getitem__(self, idx):
        images = []
        labels = []

        for i in range(SEQ_LEN):
            img_path = os.path.join(EYE_DIR, f"{idx+i+1:05d}.jpg")
            img = cv2.imread(img_path)
            img = cv2.resize(img, (IMG_W, IMG_H))
            img = img.astype(np.float32) / 255.0
            img = np.transpose(img, (2, 0, 1))
            images.append(img)

            yaw = self.df.iloc[idx+i]["yaw"]
            pitch = self.df.iloc[idx+i]["pitch"]
            labels.append([yaw, pitch])

        return torch.tensor(np.array(images), dtype=torch.float32), torch.tensor(labels[-1], dtype=torch.float32)


# ---------------- MODEL ----------------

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


# ---------------- TRAIN ----------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ds = GazeDataset()
dl = DataLoader(ds, batch_size=BATCH, shuffle=True)

model = GazeModel().to(device)
opt = torch.optim.Adam(model.parameters(), lr=LR)
loss_fn = nn.MSELoss()

if __name__ == "__main__":
    print("Training started...")

    for epoch in range(EPOCHS):
        total = 0
        for x, y in tqdm(dl):
            x, y = x.to(device), y.to(device)

            pred = model(x)
            loss = loss_fn(pred, y)

            opt.zero_grad()
            loss.backward()
            opt.step()

            total += loss.item()

        print(f"Epoch {epoch+1} | Loss: {total/len(dl):.5f}")

    torch.save(model.state_dict(), os.path.join(MODEL_DIR, "gaze_model.pth"))
    print("Model saved: models/gaze_model.pth")
