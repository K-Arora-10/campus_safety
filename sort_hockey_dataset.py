import os
import shutil

# CHANGE THIS to the folder where your downloaded crowd dataset is stored
SOURCE_DIR = "/Users/manavjotsingh/Downloads/L1/Time_12-34/View_008"    # Example: you can rename to your path

# This is where we want to move the unknown videos
TARGET_DIR = "data/raw_videos/unknown"

# Create target folder if it doesn't exist
os.makedirs(TARGET_DIR, exist_ok=True)

count = 0

for filename in os.listdir(SOURCE_DIR):
    if filename.lower().endswith((".avi", ".mp4", ".mov", ".mkv")):
        src = os.path.join(SOURCE_DIR, filename)
        dst = os.path.join(TARGET_DIR, filename)
        shutil.move(src, dst)
        count += 1
        print(f"Moved UNKNOWN: {filename}")

print("\nDONE!")
print(f"Total unknown videos moved: {count}")
