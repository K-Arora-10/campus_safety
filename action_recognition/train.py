import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms
from PIL import Image
import csv



class SequenceDataset(Dataset):
    def __init__(self, csv_file, label_map, seq_len=4, transform=None):
        self.items = []
        self.label_map = label_map
        self.seq_len = seq_len
        self.transform = transform

        with open(csv_file, "r") as f:
            for row in csv.DictReader(f):
                self.items.append((row["path"], row["label"]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        seq_path, label = self.items[idx]
        label = self.label_map[label]

        frames = sorted(os.listdir(seq_path))
        frame_list = []

        for i in range(self.seq_len):
            img_path = os.path.join(seq_path, frames[i % len(frames)])
            img = Image.open(img_path).convert("RGB")

            if self.transform:
                img = self.transform(img)

            frame_list.append(img)

        frames_tensor = torch.stack(frame_list)      
        return frames_tensor, torch.tensor(label, dtype=torch.long)



class ConvBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),

           
            nn.AdaptiveAvgPool2d((5, 5))
        )

    def forward(self, x):
        return self.features(x)



class ActionRecognitionModel(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()

        self.backbone = ConvBackbone()
        self.feature_size = 128 * 5 * 5 

        self.lstm = nn.LSTM(self.feature_size, 128, batch_first=True)

       
        self.fc = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)

        feats = self.backbone(x)
        feats = feats.view(B, T, -1)

        lstm_out, _ = self.lstm(feats)
        out = self.fc(lstm_out[:, -1, :])
        return out


def train(
    csv_path="data/dataset.csv",
    checkpoints_dir="experiments/checkpoints",
    num_epochs=20,
    batch_size=10,      
    seq_len=4,      
    lr=1e-4
):

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")

    label_map = {"fight": 0, "normal": 1, "unknown": 2}

    
    transform = transforms.Compose([
        transforms.Resize((160, 160)),   
        transforms.ToTensor(),
    ])

    dataset = SequenceDataset(csv_path, label_map, seq_len=seq_len, transform=transform)

    print("Dataset size:", len(dataset))
    if len(dataset) == 0:
        print("ERROR: Dataset empty!")
        return

  
    val_size = int(0.2 * len(dataset))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, num_workers=0)

    model = ActionRecognitionModel(num_classes=3).float().to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    os.makedirs(checkpoints_dir, exist_ok=True)

    
    for epoch in range(1, num_epochs + 1):

        print(f"\n---- Epoch {epoch}/{num_epochs} ----")

        model.train()
        total_loss, total_correct = 0, 0

        for batch_idx, (frames, labels) in enumerate(train_loader):

            frames = frames.float().to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(frames)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * frames.size(0)
            total_correct += (outputs.argmax(1) == labels).sum().item()

            if batch_idx % 5 == 0:
                print(f"Batch {batch_idx}/{len(train_loader)}  Loss: {loss.item():.4f}")

        train_loss = total_loss / train_size
        train_acc = total_correct / train_size

        
        model.eval()
        val_loss, val_correct = 0, 0

        with torch.no_grad():
            for frames, labels in val_loader:
                frames = frames.float().to(device)
                labels = labels.to(device)

                outputs = model(frames)

                val_loss += criterion(outputs, labels).item() * frames.size(0)
                val_correct += (outputs.argmax(1) == labels).sum().item()

        val_loss /= val_size
        val_acc = val_correct / val_size

        print(
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.3f}"
        )

       
        ckpt_path = f"{checkpoints_dir}/epoch{epoch}_val{val_acc:.3f}.pth"
        torch.save(model.state_dict(), ckpt_path)

    print("\n🎉 Training Completed!")


if __name__ == "__main__":
    train()
