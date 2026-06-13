import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os

from action_recognition.action_recognition_model import ActionRecognitionModel


def load_model(model_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at: {model_path}")

    model = ActionRecognitionModel(num_classes=4)
    state_dict = torch.load(model_path, map_location=torch.device("cpu"))
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    print("Model loaded successfully.")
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
    frames = frames.unsqueeze(0)  # [1, seq_len, C, H, W]

    with torch.no_grad():
        outputs = model(frames)
        _, predicted = torch.max(outputs, 1)

    classes = ["fight", "crowd", "normal", "other"]
    return classes[predicted.item()]


if __name__ == "__main__":
    print("=== Campus Safety Action Recognition ===")

    folder_path = input("Enter the folder path containing extracted frames: ").strip()
    model_path = "/Users/manavjotsingh/Desktop/CampusSafetyProject/action_recognition/action_recognition_model.pth"

    if not os.path.exists(folder_path):
        print("Error: Provided folder path does not exist.")
        exit()

    model = load_model(model_path)

    prediction = predict_action(model, folder_path)
    print(f"Predicted Action: {prediction}")
