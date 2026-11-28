import os
from collections import Counter

ROOT = "data/raw"
IMG_EXT = (".jpg", ".jpeg", ".png")

# Print the folder tree, with image counts per folder
for dirpath, dirnames, filenames in os.walk(ROOT):
    imgs = [f for f in filenames if f.lower().endswith(IMG_EXT)]
    depth = dirpath.replace(ROOT, "").count(os.sep)
    print("  " * depth + os.path.basename(dirpath) + f"/   ({len(imgs)} images)")

# Show the file extensions in use
exts = Counter(os.path.splitext(f)[1].lower()
               for _, _, fs in os.walk(ROOT) for f in fs)
print("\nFile types:", dict(exts))