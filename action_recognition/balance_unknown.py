import os
import shutil

SRC = "/Users/manavjotsingh/Desktop/CampusSafetyProject/data/processed_sequences/unknown"
TARGET_COUNT = 9000  

seqs = sorted(os.listdir(SRC))
current = len(seqs)

print(f"Unknown current count: {current}")

if current >= TARGET_COUNT:
    print("Already balanced or too many unknown.")
    exit()

i = 0
while current < TARGET_COUNT:
    src_folder = os.path.join(SRC, seqs[i % len(seqs)])
    new_name = f"seq_up_{current:05d}"
    dst_folder = os.path.join(SRC, new_name)
    shutil.copytree(src_folder, dst_folder)
    
    current += 1
    i += 1

print(f" Balanced unknown to {current} sequences!")
