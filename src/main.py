import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import warnings
warnings.filterwarnings("ignore")

from sort_tracker import Sort
import cv2
import time
import numpy as np
import onnxruntime as ort
from ultralytics import YOLO
import argparse
import torch

# ✅ FIXED MEDIAPIPE IMPORT
import mediapipe as mp

from collections import defaultdict, deque

prediction_history = defaultdict(lambda: deque(maxlen=10))

face_mesh = None

# ==========================================================
# Configuration
# ==========================================================
FACE_MODEL_PATH = "models/yolov8n-face.pt"
GENDER_MODEL_PATH = "models/fairface_gender.onnx"

CONF_THRESHOLD = 0.65
MARGIN_THRESHOLD = 0.20

# ==========================================================
# Model Loading
# ==========================================================

def load_models():

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on device: {device}")

    # YOLO models
    face_model = YOLO(FACE_MODEL_PATH)
    face_model.to(device)

    # ONNX model
    gender_session = ort.InferenceSession(GENDER_MODEL_PATH)
    input_name = gender_session.get_inputs()[0].name
    output_name = "gender_output"

    return face_model, gender_session, input_name, output_name


# ==========================================================
# Face Alignment
# ==========================================================

def align_face(face):

    global face_mesh

    if face_mesh is None:
        import mediapipe as mp
        mp_face = mp.solutions.face_mesh
        face_mesh = mp_face.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=False
        )

    rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if not results.multi_face_landmarks:
        return face

    landmarks = results.multi_face_landmarks[0]

    h, w, _ = face.shape

    left_eye = landmarks.landmark[33]
    right_eye = landmarks.landmark[263]

    lx, ly = int(left_eye.x * w), int(left_eye.y * h)
    rx, ry = int(right_eye.x * w), int(right_eye.y * h)

    angle = np.degrees(np.arctan2(ry - ly, rx - lx))
    center = (w // 2, h // 2)

    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    aligned = cv2.warpAffine(face, M, (w, h))

    return aligned


# ==========================================================
# Face Detection
# ==========================================================

def detect_faces(face_model, frame):

    results = face_model(frame, conf=0.40, imgsz=640, verbose=False)

    boxes = []

    for r in results:
        for b in r.boxes:
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            conf = float(b.conf[0])
            boxes.append((x1, y1, x2, y2, conf))

    return boxes


# ==========================================================
# Preprocessing
# ==========================================================

def preprocess_face(face):

    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    face = cv2.resize(face, (224, 224))

    face = face.astype(np.float32) / 255.0

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    face = (face - mean) / std

    face = np.transpose(face, (2, 0, 1))
    face = np.expand_dims(face, axis=0)

    return face


# ==========================================================
# Gender Classification
# ==========================================================

def classify_face(session, input_name, output_name, face):

    logits = session.run([output_name], {input_name: face})[0][0]

    exp = np.exp(logits - np.max(logits))
    probs = exp / exp.sum()

    male_prob, female_prob = probs

    confidence = max(probs)
    margin = abs(male_prob - female_prob)

    if confidence < CONF_THRESHOLD or margin < MARGIN_THRESHOLD:
        return "Uncertain", confidence

    return ("Male" if male_prob > female_prob else "Female"), confidence


# ==========================================================
# Frame Processing
# ==========================================================

def process_frame(frame, models):

    face_model, gender_session, input_name, output_name = models

    boxes = detect_faces(face_model, frame)

    for i, (x1, y1, x2, y2, conf) in enumerate(boxes):

        face_crop = frame[y1:y2, x1:x2]
        if face_crop.size == 0:
            continue

        face_crop = align_face(face_crop)
        face_tensor = preprocess_face(face_crop)

        label, conf = classify_face(gender_session, input_name, output_name, face_tensor)

        short = "M" if label == "Male" else "F" if label == "Female" else "UC"
        color = (255,0,0) if label=="Male" else (0,0,255) if label=="Female" else (0,255,255)

        cv2.rectangle(frame,(x1,y1),(x2,y2),color,1)
        cv2.putText(frame,f"{i+1}.{short}",(x1,y1-5),
                    cv2.FONT_HERSHEY_SIMPLEX,0.5,color,1)

    return frame


# ==========================================================
# Modes
# ==========================================================

def run_image(path, models, detect_mode):

    frame = cv2.imread(path)
    if frame is None:
        print("Image not found.")
        return

    output = process_frame(frame, models)

    cv2.imshow("Gender Detection", output)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_live(models, detect_mode):

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Webcam not accessible.")
        return

    while True:

        ret, frame = cap.read()
        if not ret:
            break

        output = process_frame(frame, models)

        cv2.imshow("Live", output)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# ==========================================================
# Main
# ==========================================================

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["image","live"])
    parser.add_argument("--path", type=str)

    args = parser.parse_args()

    models = None

    print("Program started")

    if models is None:
        print("Loading models...")
        models = load_models()

    if args.mode == "image":
        run_image(args.path, models, "face")

    elif args.mode == "live":
        run_live(models, "face")


if __name__ == "__main__":
    main()