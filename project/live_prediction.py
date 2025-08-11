# import streamlit as st
# import cv2
# import torch
# import torch.nn as nn
# from torchvision import models, transforms
# from PIL import Image
# from ultralytics import YOLO

# # ---------------- PASSWORD SETTINGS ----------------
# PASSWORD = "1234"  # Apna password yaha set karo

# # Session state me password status store karna
# if "password_correct" not in st.session_state:
#     st.session_state.password_correct = False

# # Agar password correct nahi hai to sirf login form dikhana
# if not st.session_state.password_correct:
#     st.title("🔒 Secure Access")
#     password_input = st.text_input("Enter password:", type="password")
#     if st.button("Login"):
#         if password_input == PASSWORD:
#             st.session_state.password_correct = True
#             st.success("✅ Access Granted! Please restart camera if needed.")
#             st.experimental_rerun()  # Page ko reload karega taaki next section load ho
#         else:
#             st.error("❌ Wrong password!")
#     st.stop()

# # ---------------- YOLO + CLASSIFIER LOADING ----------------
# st.title("🍎 Apple Detection & Ripeness Classification")

# # Load YOLOv8 for apple detection
# yolo_model = YOLO('yolov8n.pt')  # Or yolov8s.pt for better accuracy

# # Load ripeness classifier
# model_path = "apple_classifier.pth"
# classes = ["ripe", "unripe", "overripe"]

# classifier = models.resnet18()
# classifier.fc = nn.Linear(classifier.fc.in_features, len(classes))
# classifier.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
# classifier.eval()

# # Preprocessing
# transform = transforms.Compose([
#     transforms.Resize((224, 224)),
#     transforms.ToTensor(),
# ])

# # Camera logic
# run_camera = st.checkbox("📷 Start Camera")

# if run_camera:
#     cap = cv2.VideoCapture(0)
#     stframe = st.empty()

#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             break

#         results = yolo_model(frame)

#         for result in results:
#             boxes = result.boxes.xyxy.cpu().numpy()
#             for box in boxes:
#                 x1, y1, x2, y2 = map(int, box)
#                 apple_img = frame[y1:y2, x1:x2]
#                 if apple_img.size != 0:
#                     pil_img = Image.fromarray(cv2.cvtColor(apple_img, cv2.COLOR_BGR2RGB))
#                     input_tensor = transform(pil_img).unsqueeze(0)
#                     with torch.no_grad():
#                         outputs = classifier(input_tensor)
#                         _, predicted = torch.max(outputs, 1)
#                         label = classes[predicted]
#                     cv2.putText(frame, label, (x1, y1 - 10),
#                                 cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
#                 cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

#         stframe.image(frame, channels="BGR")

#     cap.release()

