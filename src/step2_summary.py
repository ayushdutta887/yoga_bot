import pandas as pd

df = pd.read_csv(r"outputs\clean_dataset.csv")

print("All columns:")
print(list(df.columns))

summary = (
    df.groupby("asana")
      .agg(images=("path", "size"),
           clips=("clip_id", "nunique"),
           correct=("is_correct", "sum"))
      .assign(wrong=lambda d: d["images"] - d["correct"])
      .sort_values("images", ascending=False)
)
print("\nPer-asana summary:")
print(summary)

na = df.drop(columns="error_parts").isna().sum()
print("\nColumns with missing values:")
print(na[na > 0])