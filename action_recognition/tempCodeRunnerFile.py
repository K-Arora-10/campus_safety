import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os
import sys

sys.path.append(os.path.dirname(__file__))  

from action_recognition_model import ActionRecognitionModel


def load_model(model_path):
    model = ActionRecognitionModel(num_classes=4)
    if os.path.exists(model_path):
        try:
            model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
        except RuntimeError:
            print("Model structure mismatch, using untrained model.")
    else:
        print("Model file not found, using untrained model.")
    model.eval()
    return model

def load_frames_from_folder(folder_path, num_frames=10):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    frames = []
    for filename in sorted(os.listdir(folder_path)):
        if filename.endswith(('.jpg', '.png')):
            img = Image.open(os.path.join(folder_path, filename)).convert('RGB')
            frames.append(transform(img))
    if len(frames) == 0:
        raise ValueError(f"No frames found in {folder_path}")
    if len(frames) < num_frames:
        frames += [frames[-1]] * (num_frames - len(frames))
    else:
        frames = frames[:num_frames]
    return torch.stack(frames)

def predict_action(model, folder_path, num_frames=10):
    frames = load_frames_from_folder(folder_path, num_frames)
    frames = frames.unsqueeze(0)
    with torch.no_grad():
        outputs = model(frames)
        _, predicted = torch.max(outputs, 1)
    classes = ["fight", "crowd", "normal", "other"]
    return classes[predicted.item()]

if __name__ == "__main__":
    base_folder = "/Users/manavjotsingh/Desktop/CampusSafetyProject/data/processed_frames/Basketball"
    model_path = "/Users/manavjotsingh/Desktop/CampusSafetyProject/action_recognition/action_recognition_model.pth"
    model = load_model(model_path)

    results = []
    for subfolder in os.listdir(base_folder):
        folder_path = os.path.join(base_folder, subfolder)
        if not os.path.isdir(folder_path):
            continue
        try:
            prediction = predict_action(model, folder_path)
            print(f"{subfolder}: {prediction}")
            results.append((subfolder, prediction))
        except Exception as e:
            print(f"Skipping {subfolder}: {e}")

    import csv
    with open("predictions.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Video Folder", "Predicted Action"])
        writer.writerows(results)
