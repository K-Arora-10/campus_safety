import os
import numpy as np
import cv2
from PIL import Image

ROOT = "data/raw_videos"
OUT = "data/processed_sequences"

SEQ_LEN = 4          
STEP = 2              


def process_video(video_path, out_dir, seq_count):
    """ Extract sequences from video files """
    cap = cv2.VideoCapture(video_path)
    frames = []

    success, frame = cap.read()
    while success:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
        success, frame = cap.read()

    cap.release()
    return save_sequences(frames, out_dir, seq_count)


def process_image_folder(folder_path, out_dir, seq_count):
    """ Extract sequences from image folders (JPEG frames) """
    frames = []
    image_files = sorted([f for f in os.listdir(folder_path)
                          if f.lower().endswith((".jpg", ".jpeg", ".png"))])

    for img_name in image_files:
        img_path = os.path.join(folder_path, img_name)
        img = Image.open(img_path).convert("RGB")
        frames.append(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))

    return save_sequences(frames, out_dir, seq_count)


def save_sequences(frames, out_dir, seq_count):
    if len(frames) < SEQ_LEN:
        return seq_count  

    total = len(frames)
    for start in range(0, total - SEQ_LEN + 1, STEP):
        seq_path = os.path.join(out_dir, f"seq_{seq_count:05d}")
        os.makedirs(seq_path, exist_ok=True)

        for i in range(SEQ_LEN):
            frame = frames[start + i]
            out_name = os.path.join(seq_path, f"frame_{i:04d}.jpg")
            cv2.imwrite(out_name, frame)

        seq_count += 1

    return seq_count


if __name__ == "__main__":
    for cls in ["fight", "normal", "unknown"]:
        in_dir = os.path.join(ROOT, cls)
        out_dir = os.path.join(OUT, cls)
        os.makedirs(out_dir, exist_ok=True)

        seq_count = 0
        print(f"\n=== Processing {cls.upper()} ===")

        for item in os.listdir(in_dir):
            path = os.path.join(in_dir, item)

            if os.path.isfile(path) and item.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
                print(f"Video: {item}")
                seq_count = process_video(path, out_dir, seq_count)

            elif os.path.isdir(path):
                print(f"Image Folder: {item}")
                seq_count = process_image_folder(path, out_dir, seq_count)

        print(f"Total sequences for {cls}: {seq_count}")
