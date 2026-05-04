import cv2
import os
import numpy as np
from tensorflow.keras.models import load_model
import time

# Load trained CNN model
model = load_model('ml_models/cnn_model.h5')

# Gesture to action mapping
gesture_map = {
    0: 'Next Slide',       # Palm
    1: 'Pointer Mode',     # L
    2: 'Previous Slide',   # Thumb Up
    3: 'Draw Mode',        # Index
    4: 'Clear Drawing'     # C
}

# Load slide images from Images folder
slide_folder = 'Images'
slides = sorted([f for f in os.listdir(slide_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
current_slide = 0
drawing_points = []

# Setup webcam
cap = cv2.VideoCapture(0)

def preprocess(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (96, 96))
    norm = resized / 255.0
    return norm.reshape(1, 96, 96, 1)

mode = None
last_pred = -1
pointer_position = (100, 100)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Predict every 1 second
    if int(time.time()) % 1 == 0:
        input_frame = preprocess(frame)
        pred = np.argmax(model.predict(input_frame, verbose=0))
        if pred != last_pred:
            mode = gesture_map[pred]
            last_pred = pred
            print(f"Detected: {mode}")

            if mode == 'Next Slide' and current_slide < len(slides) - 1:
                current_slide += 1
                drawing_points = []
            elif mode == 'Previous Slide' and current_slide > 0:
                current_slide -= 1
                drawing_points = []
            elif mode == 'Clear Drawing':
                drawing_points = []

    # Load and display current slide
    slide_path = os.path.join(slide_folder, slides[current_slide])
    slide = cv2.imread(slide_path)
    slide = cv2.resize(slide, (640, 480))

    if mode == 'Pointer Mode':
        pointer_position = (pointer_position[0] + 1, pointer_position[1] + 1)
        cv2.circle(slide, pointer_position, 10, (0, 0, 255), -1)

    elif mode == 'Draw Mode':
        pointer_position = (pointer_position[0] + 1, pointer_position[1] + 1)
        drawing_points.append(pointer_position)
        for pt in drawing_points:
            cv2.circle(slide, pt, 5, (0, 0, 255), -1)

    # Overlay mode name
    cv2.putText(slide, f"Mode: {mode}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

    cv2.imshow('AirSlides - CNN Gesture Control', slide)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
