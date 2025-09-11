import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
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


vgg_net = VggNet(input_shape=3, hidden_units=10, output_shape=100)

state_dict = torch.load("../modelpth/vgg_net_0_to_100.pth", map_location=device, weights_only=True)

vgg_net.load_state_dict(state_dict)

vgg_net.eval()
# ----------------------------
# Define preprocessing
# ----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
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
        pred_age = vgg_net(img_tensor).item()

    # Display webcam feed
    FRAME_WINDOW.image(frame_rgb)

    # Show prediction
    st.write(f"👶👴 Predicted Age: **{int(pred_age)} years**")

cap.release()
