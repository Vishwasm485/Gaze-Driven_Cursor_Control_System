# train_blink_svm_v2.py
import pandas as pd, numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, accuracy_score
from sklearn.svm import SVC
import matplotlib.pyplot as plt
import pickle

CSV = Path("blink_data.csv")
assert CSV.exists(), "Run collect_blink_data.py first."
df = pd.read_csv(CSV).dropna()

# Infer fps & window (~0.35s)
dt = df["t"].diff().median()
fps = 1.0 / max(dt, 1e-3)
win = max(int(0.35 * fps), 5)

# Dynamic EAR threshold from OPEN frames (rough eye-closed detector)
muO = df[df.label=="O"]["ear"].mean()
sdO = df[df.label=="O"]["ear"].std()
thr = float(max(0.02, muO - 2.0*sdO))  # ensure not tiny

ears = df["ear"].values.astype(np.float32)
labels = df["label"].values

def rolling_feats(x, w, thr):
    out = []
    for i in range(len(x)):
        j0 = max(0, i-w+1)
        winx = x[j0:i+1]
        n = len(winx)

        # basic stats
        mean = float(np.mean(winx))
        std  = float(np.std (winx))
        vmin = float(np.min (winx))
        vmax = float(np.max (winx))
        delta = float(winx[-1]-winx[0])
        ptp = float(np.ptp(winx))
        slope = float(delta / max(n-1,1))  # per-sample slope

        # below-threshold dynamics
        b = (winx < thr).astype(np.int8)
        frac_below = float(b.mean())
        # number of "runs" below threshold (captures double closures)
        runs = int(((b[1:]-b[:-1])==1).sum() + (b[0]==1))

        # position of minimum (normalized)
        minpos = float(np.argmin(winx) / max(n-1,1))

        out.append([mean,std,vmin,vmax,delta,ptp,slope,frac_below,runs,minpos])
    return np.array(out, dtype=np.float32)

X = rolling_feats(ears, win, thr)
y = labels

mask = np.isfinite(X).all(axis=1)
X, y = X[mask], y[mask]

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Slightly upweight Double so it stops collapsing into Long
clf = SVC(kernel="rbf", C=12, gamma="scale", class_weight={"O":1.0, "L":1.0, "D":1.3}, probability=True)
clf.fit(X_tr, y_tr)

y_pr = clf.predict(X_te)
acc = accuracy_score(y_te, y_pr)
print(f"Accuracy: {acc*100:.2f}%")
print(classification_report(y_te, y_pr, digits=3))

cm = confusion_matrix(y_te, y_pr, labels=["O","L","D"])
ConfusionMatrixDisplay(cm, display_labels=["Open","Long","Double"]).plot(values_format="d")
plt.title("Blink SVM v2 — Confusion Matrix")
plt.tight_layout()
plt.savefig("blink_confusion_matrix_v2.png")
plt.show()

with open("blink_svm.pkl", "wb") as f:
    pickle.dump({"clf": clf, "win": win, "thr": thr}, f)

print(f"Saved: blink_svm.pkl (win={win}, thr={thr:.3f}) and blink_confusion_matrix_v2.png")
