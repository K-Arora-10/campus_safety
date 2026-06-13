import cv2
import torch
from collections import deque
from torchvision import transforms
from PIL import Image
from action_recognition.infer import ActionRecognitionModel  
from ultralytics import YOLO   

model_path = "action_recognition_model.pth"
classes = ["fight", "normal", "crowd", "other"]

action_model = ActionRecognitionModel(num_classes=len(classes))
action_model.load_state_dict(torch.load(model_path, map_location='cpu'))
action_model.eval()

yolo = YOLO("yolov8n.pt")   


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

cap = cv2.VideoCapture(0)
frame_buffer = deque(maxlen=10)

print("Starting real-time campus safety monitoring... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = yolo(frame, verbose=False)
    detections = results[0]
    person_count = 0

    for obj in detections.boxes:
        if int(obj.cls[0]) == 0:  
            person_count += 1

    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    frame_tensor = transform(img)
    frame_buffer.append(frame_tensor)

    final_label = "normal"


    if len(frame_buffer) == 10:
        frames = torch.stack(list(frame_buffer)).unsqueeze(0)
        with torch.no_grad():
            outputs = action_model(frames)
            _, predicted = torch.max(outputs, 1)
            action_label = classes[predicted.item()]
    else:
        action_label = "normal"

    

    if action_label == "fight":
        final_label = "fight"

    elif person_count >= 25:
        final_label = "crowd"

   
    else:
        final_label = "normal"

  
    color = (0,255,0) if final_label == "normal" else (0,0,255)

    cv2.putText(frame, f"Action: {final_label}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    cv2.putText(frame, f"People Count: {person_count}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,0), 2)

    cv2.imshow("Campus Safety System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()





#cd /Users/manavjotsingh/Desktop/CampusSafetyProject
#python -m action_recognition.live_detection
