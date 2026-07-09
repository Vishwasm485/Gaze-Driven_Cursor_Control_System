import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, accuracy_score
from sklearn.svm import SVC
import matplotlib.pyplot as plt
import pickle

CSV = Path("blink_data.csv")
assert CSV.exists(), "Run collect_blink_data.py first."

df = pd.read_csv(CSV)

# Build windowed features over EAR time series
#  - mean, std, min, max, delta, range over 0.25s window (adjust fps estimate)
dt = df["t"].diff().median()
fps = 1.0 / max(dt, 1e-3)
win = max(int(0.25 * fps), 3)  # ~0.25 sec window

ears = df["ear"].values.astype(np.float32)
labels = df["label"].values

def rolling_feats(x, w):
    out = []
    for i in range(len(x)):
        j0 = max(0, i - w + 1)
        winx = x[j0:i+1]
        f = [
            np.mean(winx), np.std(winx), np.min(winx), np.max(winx),
            winx[-1]-winx[0], np.ptp(winx)  # delta & peak-to-peak
        ]
        out.append(f)
    return np.array(out, dtype=np.float32)

X = rolling_feats(ears, win)
y = labels

# Basic cleaning: drop rows with NaN
mask = np.isfinite(X).all(axis=1)
X, y = X[mask], y[mask]

# Split (stratify on y)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# SVM with RBF kernel (works well on small feature sets)
clf = SVC(kernel="rbf", C=10, gamma="scale", class_weight="balanced")
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Accuracy: {acc*100:.2f}%")
print(classification_report(y_test, y_pred, digits=3))

cm = confusion_matrix(y_test, y_pred, labels=["O","L","D"])
disp = ConfusionMatrixDisplay(cm, display_labels=["Open","Long","Double"])
disp.plot(values_format="d")
plt.title("Blink SVM — Confusion Matrix")
plt.tight_layout()
plt.savefig("blink_confusion_matrix.png")
plt.show()

# Save model + meta (for realtime use)
with open("blink_svm.pkl", "wb") as f:
    pickle.dump({"clf": clf, "win": win}, f)

print("✅ Saved: blink_svm.pkl and blink_confusion_matrix.png")
