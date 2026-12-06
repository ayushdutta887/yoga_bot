from pathlib import Path
import pandas as pd

root = Path(".")

# 1. what files exist (skip the raw images)
print("== Files (non-image) ==")
for p in sorted(root.rglob("*")):
    if p.is_file() and p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        print(f"{p.relative_to(root)}  ({p.stat().st_size/1024:.0f} KB)")

# 2. peek into every CSV found
for csv in root.rglob("*.csv"):
    df = pd.read_csv(csv)
    print(f"\n== {csv.relative_to(root)} ==")
    print("shape:", df.shape)
    print("columns:", list(df.columns[:8]), "...", list(df.columns[-4:]))
    print(df.head(3).to_string(max_cols=10))
    for col in df.columns:
        if df[col].dtype == object and df[col].nunique() < 40:
            print(f"\nvalue counts for '{col}':")
            print(df[col].value_counts())
            