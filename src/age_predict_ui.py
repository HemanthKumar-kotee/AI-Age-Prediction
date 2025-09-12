import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
import cv2
from PIL import Image

# ----------------------------
# Load your trained model
# ----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class VggNet(nn.Module):

    def __init__(self, input_shape, hidden_units, output_shape):
        super().__init__()
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(in_channels=input_shape, out_channels=hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=hidden_units, out_channels=hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )

        self.conv_block2 = nn.Sequential(
            nn.Conv2d(in_channels=hidden_units, out_channels=hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=hidden_units, out_channels=hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=hidden_units*61*61, out_features=output_shape),
        )

    def forward(self, x):

        x = self.conv_block1(x)

        x = self.conv_block2(x)

        x = self.classifier(x)

        return x

# Load model


class AgeNet(nn.Module):
    def __init__(self, num_age_classes, pretrained=True):
        super(AgeNet, self).__init__()
        # Load MobileNetV3 Large pretrained on ImageNet
        backbone = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None)

        # The classifier usually ends with something like: classifier = [Dropout, Linear(in, out)]
        in_feats = backbone.classifier[-1].in_features

        # Replace the final layer with our age classification layer
        backbone.classifier[-1] = nn.Linear(in_feats, num_age_classes)

        self.model = backbone

    def forward(self, x):
        return self.model(x)


device = torch.device("cpu")
model = AgeNet(num_age_classes=100, pretrained=False)

state_dict = torch.load("../modelpth/mobileNetStateDict.pth", map_location=device)

model.load_state_dict(state_dict)
model.to(device)

model.eval()
# ----------------------------
# Define preprocessing
# ----------------------------
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],  # Imagenet mean
        std=[0.229, 0.224, 0.225]
    )
])

# ----------------------------
# Streamlit UI
# ----------------------------
st.title("🎥 Real-time Age Prediction")
st.write("This app uses webcam to predict your age.")

run = st.checkbox("Run Webcam")
FRAME_WINDOW = st.image([])

# Initialize webcam
cap = cv2.VideoCapture(0)

while run:
    ret, frame = cap.read()
    if not ret:
        st.write("Failed to capture image")
        break

    # Convert BGR (OpenCV) → RGB (Streamlit/PIL)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Convert to PIL Image
    img_pil = Image.fromarray(frame_rgb)

    # Preprocess
    img_tensor = transform(img_pil).unsqueeze(0).to(device)

    # Inference
    with torch.no_grad():
        output = model(img_tensor)
        pred_age = torch.argmax(output, dim=1).item()

    # Display webcam feed
    FRAME_WINDOW.image(frame_rgb)

    # Show prediction
    st.write(f"👶👴 Predicted Age: **{int(pred_age)} years**")

cap.release()
