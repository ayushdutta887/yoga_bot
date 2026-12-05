import hashlib
import pandas as pd
from tqdm import tqdm

ASANAS = ["Parvatasana", "Tadasana", "Marjariasana", "Anantasana", "Bhujangasana"]
GAP_SECONDS = 30  # a new clip starts after this many seconds without a frame

df = pd.read_csv("outputs/features.csv")


def md5(p):
    with open(p, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


df["md5"] = [md5(p) for p in tqdm(df["path"], desc="hashing")]

ts = df["filename"].str.extract(r"(\d{8})_(\d{6})")
df["date"] = ts[0]
df["t"] = pd.to_datetime(ts[0] + ts[1], format="%Y%m%d%H%M%S")
times = df["t"].drop_duplicates().sort_values()
clip_no = (times.diff().dt.total_seconds().fillna(1e9) > GAP_SECONDS).cumsum()
df["clip_id"] = df["t"].map(dict(zip(times, clip_no)))

print(f"All rows: {len(df)}")
df = df[df["asana"].isin(ASANAS)].copy()
print(f"Selected asanas: {len(df)}")

n = df.groupby("md5")["is_correct"].nunique()
df = df[~df["md5"].isin(n[n > 1].index)]
print(f"After removing images labelled both correct and wrong: {len(df)}")

n = df.groupby("md5")["asana"].nunique()
df = df[~df["md5"].isin(n[n > 1].index)]
print(f"After removing images shared between asanas: {len(df)}")

df = df.drop_duplicates(subset=["md5", "asana", "is_correct"])
print(f"After dropping exact duplicate images: {len(df)}")

df.to_csv("outputs/clean_dataset.csv", index=False)

print("\nRows per asana (0 = wrong, 1 = correct):")
print(df.groupby(["asana", "is_correct"]).size().unstack(fill_value=0))
print("\nIndependent clips per asana:")
print(df.groupby("asana")["clip_id"].nunique().to_string())
print("\nRecording date vs asana (rows):")
print(pd.crosstab(df["date"], df["asana"]))