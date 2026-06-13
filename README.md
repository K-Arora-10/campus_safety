# Campus Safety

A small campus-safety action recognition project that combines computer vision and deep learning to detect suspicious or unsafe activity from images and webcam input.

## What this project does

- Runs a Streamlit web app for image upload or live webcam inference.
- Uses a PyTorch action-recognition model to classify frames/sequences.
- Includes helper scripts for dataset preparation, frame extraction, and sequence generation.

## Project structure

- `app.py` — Streamlit interface for the demo app.
- `run_inference.py` — simple command-line inference script.
- `action_recognition/` — model code, training, inference, and video-processing utilities.
- `detectors/` — YOLO-based detection experiments.
- `sort_hockey_dataset.py` — utility for organizing raw video data.

## Prerequisites

- Python 3.9+
- A CUDA-capable GPU is optional; CPU inference also works.
- A trained model file at:
  - `action_recognition/action_recognition_model.pth`

## Installation

1. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   .\.venv\Scripts\activate
   ```

2. Install dependencies:

   ```bash
   pip install streamlit torch torchvision opencv-python pillow
   ```

   If you plan to use the YOLO detector utilities in `detectors/`, also install:

   ```bash
   pip install ultralytics
   ```

## Run the app

From the project root:

```bash
streamlit run app.py
```

This opens the web interface where you can:
- upload an image and get a prediction, or
- start webcam-based detection.

## Training and data preparation

The training pipeline is under `action_recognition/`.

Typical workflow:

1. Place raw videos in `data/raw_videos/`
2. Extract frames:
   ```bash
   python action_recognition/extract_frames.py
   ```
3. Generate sequence samples:
   ```bash
   python action_recognition/generate_sequences.py
   ```
4. Train the model:
   ```bash
   python action_recognition/train.py
   ```

## Notes

- Model weights are intentionally ignored by Git (`.pth`, `.pt`, etc.) because they are usually large.
- The app expects the trained model file to exist before running inference.
- The dataset and training scripts are organized for experimentation and may need to be adapted to your own video folder layout.

## Next steps

If you want to improve this project further, consider:
- adding a proper `requirements.txt`,
- adding real dataset labels and evaluation metrics,
- improving the webcam inference loop and alert logging.
