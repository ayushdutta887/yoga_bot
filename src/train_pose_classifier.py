import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

df = pd.read_csv("outputs/clean_dataset.csv")
NOT_FEATURES = {"asana", "step", "is_correct", "error_parts", "step_folder", "filename", "path",
                "detect_method", "md5", "t", "date", "clip_id", "vis_mean"}
FEATS = [c for c in df.columns if c not in NOT_FEATURES]
X, y, groups = df[FEATS].values, df["asana"].values, df["step_folder"].values
print(f"{len(df)} rows, {len(FEATS)} features, {len(set(groups))} source recordings\n")

models = {
    "RandomForest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                           random_state=42, n_jobs=-1),
    "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=10, class_weight="balanced")),
}
schemes = {
    "random split (leaky)": StratifiedKFold(5, shuffle=True, random_state=42),
    "split by recording (honest)": StratifiedGroupKFold(5, shuffle=True, random_state=42),
}

honest_pred = None
print(f"{'model':<14}{'split':<26}{'accuracy':>9}{'macro-F1':>10}")
for mname, model in models.items():
    for sname, cv in schemes.items():
        pred = cross_val_predict(model, X, y, cv=cv, groups=groups)
        print(f"{mname:<14}{sname:<26}{accuracy_score(y, pred):>9.3f}{f1_score(y, pred, average='macro'):>10.3f}")
        if mname == "RandomForest" and "honest" in sname:
            honest_pred = pred

print("\nRandomForest, split by clip:\n")
print(classification_report(y, honest_pred, digits=3))

labels = sorted(set(y))
cm = confusion_matrix(y, honest_pred, labels=labels, normalize="true")
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", xticklabels=labels, yticklabels=labels)
plt.title("Pose classifier (RandomForest, clip-wise CV)")
plt.ylabel("true")
plt.xlabel("predicted")
plt.tight_layout()
plt.savefig("outputs/pose_confusion.png", dpi=150)

rf = models["RandomForest"].fit(X, y)
imp = pd.Series(rf.feature_importances_, index=FEATS).sort_values(ascending=False)
print("Top 8 features:\n", imp.head(8).round(3).to_string())
joblib.dump({"model": rf, "features": FEATS}, "models/pose_rf.joblib")
print("\nSaved models/pose_rf.joblib and outputs/pose_confusion.png")