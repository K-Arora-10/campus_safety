import cv2
import os

input_folder = "data/raw_videos"
output_folder = "data/processed_frames"
os.makedirs(output_folder, exist_ok=True)

FRAME_SKIP = 10

for root, dirs, files in os.walk(input_folder):
    for filename in files:
        if filename.lower().endswith((".mp4", ".avi", ".mov")):
            video_path = os.path.join(root, filename)
        
            rel_path = os.path.relpath(root, input_folder)
            save_dir = os.path.join(output_folder, rel_path, os.path.splitext(filename)[0])
            os.makedirs(save_dir, exist_ok=True)

            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                print(f"Could not open {filename}")
                continue

            frame_count = 0
            saved = 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_count % FRAME_SKIP == 0:
                    frame_filename = os.path.join(save_dir, f"frame_{saved:04d}.jpg")
                    cv2.imwrite(frame_filename, frame)
                    saved += 1

                frame_count += 1

            cap.release()
            print(f"Extracted {saved} frames from {video_path}")


