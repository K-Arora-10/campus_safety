import torch
import torch.nn as nn

# --------------------------
# CNN BACKBONE
# --------------------------
class ConvBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((5, 5))   # important for MPS
        )

    def forward(self, x):
        return self.features(x)


# --------------------------
# ACTION RECOGNITION MODEL
# --------------------------
class ActionRecognitionModel(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()

        self.backbone = ConvBackbone()

        self.feature_size = 128 * 5 * 5  

        # LSTM Input = 3200, Hidden = 128
        self.lstm = nn.LSTM(self.feature_size, 128, batch_first=True)

        self.fc = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        B, T, C, H, W = x.shape

        # Merge batch and timestep for CNN
        x = x.view(B * T, C, H, W)
        cnn_feats = self.backbone(x)          

        cnn_feats = cnn_feats.view(B, T, -1)    

        lstm_out, _ = self.lstm(cnn_feats)

        out = self.fc(lstm_out[:, -1, :])

        return out


# --------------------------
# LOAD MODEL FUNCTION
# --------------------------
def load_model(weights_path, num_classes=3, device="cpu"):
    model = ActionRecognitionModel(num_classes).to(device)
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model
