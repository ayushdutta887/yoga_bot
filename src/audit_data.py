import hashlib
from collections import Counter
from itertools import combinations
import pandas as pd
from tqdm import tqdm

df = pd.read_csv("outputs/features.csv")
df["folder_id"] = df["asana"] + "/" + df["step_folder"]


def md5(path):
    with open(path, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


df["md5"] = [md5(p) for p in tqdm(df["path"], desc="hashing")]

# ---- 1. Duplicate images across folders ----
for key in ["md5", "filename"]:
    agg = df.groupby(key).agg(rows=("path", "size"), folders=("folder_id", "nunique"),
                              asanas=("asana", "nunique"), labels=("is_correct", "nunique"))
    dup = agg[agg.folders > 1]
    print(f"\n[{key}] values appearing in 2+ folders: {len(dup)}")
    print(f"   with BOTH correct and wrong labels: {(dup.labels > 1).sum()}")
    print(f"   spanning different asanas:          {(dup.asanas > 1).sum()}")

pairs = Counter()
multi = df.groupby("md5")["folder_id"].nunique()
for h in multi[multi > 1].index:
    fs = sorted(df.loc[df.md5 == h, "folder_id"].unique())
    for a, b in combinations(fs, 2):
        pairs[(a, b)] += 1
print("\nMost-overlapping folder pairs (identical image files):")
for (a, b), n in pairs.most_common(15):
    print(f"  {n:4d}  {a}  <->  {b}")

# ---- 2. Recording sessions and clips, from filename timestamps ----
ts = df["filename"].str.extract(r"(\d{8})_(\d{6})")
df["date"] = ts[0]
df["t"] = pd.to_datetime(ts[0] + ts[1], format="%Y%m%d%H%M%S", errors="coerce")
print(f"\nFilenames with a parseable timestamp: {df['t'].notna().mean():.1%}")
print(f"Distinct recording dates: {df['date'].nunique()}")
print(df.groupby("date").size().sort_values(ascending=False).head(8).to_string())

times = df["t"].dropna().drop_duplicates().sort_values()
print("\nNumber of separate clips if a new clip starts after a gap of:")
for gap in [5, 10, 30, 60]:
    n = int((times.diff().dt.total_seconds().fillna(1e9) > gap).sum())
    print(f"  > {gap:>2}s  ->  {n} clips")