import streamlit as st
import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from ultralytics import YOLO
import numpy as np

# PAGE CONFIG pehle
st.set_page_config(page_title="🍎 Apple Detector 🍎", layout="wide")

# ---------------- PASSWORD SETTINGS ----------------
PASSWORD = "b.tech3rdsem"  # Apna password yaha set karo

if "password_correct" not in st.session_state:
    st.session_state.password_correct = False

if not st.session_state.password_correct:
    st.title("🔒 Secure Access")
    password_input = st.text_input("Enter password:", type="password")
    if st.button("Login"):
        if password_input == PASSWORD:
            st.session_state.password_correct = True
            st.success("✅ Access Granted!")
            st.rerun()  # Naya rerun function
        else:
            st.error("❌ Wrong password!")
    st.stop()

# ---------------- MAIN APP CODE ----------------
st.markdown("""
    <style>
        body { background: linear-gradient(to right, #f7f8fa, #e2ebf0); }
        .big-title { font-size: 40px; text-align: center; color: #ff4b4b; font-weight: bold; margin-bottom: 10px; }
        .prediction-box {
            padding: 15px; background-color: #fff3cd; border: 2px solid #ffeeba;
            border-radius: 10px; font-size: 20px; text-align: center; color: #856404; font-weight: bold;
        }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="big-title">🍎 Apple Detection & Ripeness Classification</div>', unsafe_allow_html=True)
st.markdown("---")

# MODEL PATHS
yolo_model_path = "yolov8n.pt"
classifier_path = "apple_classifier.pth"
classes = ["Ripe", "Unripe", "Overripe"]

# Load Models
with st.sidebar:
    st.subheader("Loading Models...")
    st.text("YOLOv8 - Apple Detection")
    st.text("ResNet50 - Ripeness Classifier")

yolo_model = YOLO(yolo_model_path)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
resnet = models.resnet50(pretrained=False)
resnet.fc = nn.Linear(resnet.fc.in_features, len(classes))
resnet.load_state_dict(torch.load(classifier_path, map_location=device))
resnet = resnet.to(device)
resnet.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Layout
col1, col2 = st.columns([2, 1])
frame_window = col1.empty()
prediction_area = col2.empty()

# Camera Start
if st.sidebar.button("📷 Start Camera"):
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)

        results = yolo_model(frame, verbose=False)
        prediction_label = None

        for r in results:
            boxes = r.boxes
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].cpu().numpy())
                class_name = yolo_model.names[cls_id]
                if class_name.lower() != "apple":
                    continue

                x1, y1, x2, y2 = map(int, boxes.xyxy[i].cpu().numpy())
                crop = frame[y1:y2, x1:x2]

                if crop.size > 0:
                    img_pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                    img_tensor = transform(img_pil).unsqueeze(0).to(device)
                    with torch.no_grad():
                        outputs = resnet(img_tensor)
                        _, pred = torch.max(outputs, 1)
                        prediction_label = classes[pred.item()]

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, prediction_label, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # Show Prediction
        if prediction_label:
            prediction_area.markdown(f'<div class="prediction-box">Prediction: {prediction_label} 🍏</div>', unsafe_allow_html=True)
        else:
            prediction_area.markdown("")

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_window.image(frame_rgb)

    cap.release()
