import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, recall_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold, cross_val_predict

from features import compute_features

ASANAS = ["Parvatasana", "Tadasana", "Marjariasana", "Anantasana", "Bhujangasana"]

clean = pd.read_csv("outputs/clean_dataset.csv", parse_dates=["t"])
lm = pd.read_csv("outputs/landmarks_all.csv")
wcols = [c for c in lm.columns if c.startswith("w_")]
df = clean.merge(lm[["path"] + wcols], on="path")

# A "burst" = consecutive frames (<= 5 s apart) from the same source folder
df = df.sort_values(["step_folder", "t"]).reset_index(drop=True)
gap = df.groupby("step_folder")["t"].diff().dt.total_seconds()
df["burst_id"] = (gap.isna() | (gap > 5)).cumsum()

X_all = compute_features(df)
for c in ["left_knee", "trunk_tilt", "wrist_dist"]:
    print(f"parity {c}: max abs diff = {np.abs(X_all[c] - df[c]).max():.2e}")


def rf(seed=42, n=200):
    return RandomForestClassifier(n_estimators=n, class_weight="balanced",
                                  random_state=seed, n_jobs=-1)


fig, axes = plt.subplots(1, 5, figsize=(21, 4))
print(f"\n{'asana':<14}{'bursts':>7}{'majority':>10} | {'BURST SPLIT acc':>17}{'bal.acc':>9}"
      f"{'R(wrong)':>10} | {'UNSEEN-STAGE acc':>17}{'bal.acc':>9}")

for ax, asana in zip(axes, ASANAS):
    m = (df["asana"] == asana).values
    X, y = X_all[m].values, df.loc[m, "is_correct"].values
    bursts, stages = df.loc[m, "burst_id"].values, df.loc[m, "step"].values

    accs, first = [], None
    for seed in range(5):
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        pred = cross_val_predict(rf(seed), X, y, cv=cv, groups=bursts)
        accs.append(accuracy_score(y, pred))
        if seed == 0:
            first = pred
    pred_stage = cross_val_predict(rf(), X, y, cv=LeaveOneGroupOut(), groups=stages)

    majority = max(y.mean(), 1 - y.mean())
    print(f"{asana:<14}{len(set(bursts)):>7}{majority:>10.3f} | "
          f"{np.mean(accs):>9.3f} ± {np.std(accs):.3f}{balanced_accuracy_score(y, first):>9.3f}"
          f"{recall_score(y, first, pos_label=0):>10.3f} | "
          f"{accuracy_score(y, pred_stage):>17.3f}{balanced_accuracy_score(y, pred_stage):>9.3f}")

    cm = confusion_matrix(y, first, labels=[0, 1], normalize="true")
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["wrong", "correct"], yticklabels=["wrong", "correct"])
    ax.set_title(f"{asana} (burst split)")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")

    final = rf(42, 300).fit(X, y)
    joblib.dump({"model": final, "features": list(X_all.columns)}, f"models/correct_{asana}.joblib")

plt.tight_layout()
plt.savefig("outputs/correctness_confusion.png", dpi=140)
print("\nSaved models/correct_<asana>.joblib and outputs/correctness_confusion.png")