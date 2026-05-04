import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

# Set constants
DATA_DIR = os.path.join("..", "data", "leapGestRecog")  # Adjusted to match actual name
IMAGE_SIZE = 96
OUTPUT_DIR = os.path.join("..", "ml_models")

# Define the 5 allowed gesture folders
ALLOWED_CLASSES = ['01_palm', '02_l', '05_thumb', '06_index', '09_c']
label_map = {gesture: idx for idx, gesture in enumerate(ALLOWED_CLASSES)}

# Initialize data
X = []
y = []

print("[INFO] Starting preprocessing...")

# Traverse all user folders (00 to 09)
for user_folder in sorted(os.listdir(DATA_DIR)):
    user_path = os.path.join(DATA_DIR, user_folder)
    if not os.path.isdir(user_path):
        continue

    for gesture_folder in sorted(os.listdir(user_path)):
        if gesture_folder not in ALLOWED_CLASSES:
            continue  # Skip unwanted gestures

        gesture_path = os.path.join(user_path, gesture_folder)
        label = label_map[gesture_folder]

        print(f"[INFO] Reading '{gesture_folder}' from user '{user_folder}' as label {label}")

        for file in os.listdir(gesture_path):
            if file.endswith(".jpg") or file.endswith(".png"):
                img_path = os.path.join(gesture_path, file)
                img = cv2.imread(img_path)
                if img is None:
                    continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
                X.append(img)
                y.append(label)

# Final conversion
X = np.array(X, dtype=np.float32) / 255.0
X = X.reshape(-1, IMAGE_SIZE, IMAGE_SIZE, 1)
y = np.array(y)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Save preprocessed data
np.save(os.path.join(OUTPUT_DIR, "X_train.npy"), X_train)
np.save(os.path.join(OUTPUT_DIR, "X_test.npy"), X_test)
np.save(os.path.join(OUTPUT_DIR, "y_train.npy"), y_train)
np.save(os.path.join(OUTPUT_DIR, "y_test.npy"), y_test)
np.save(os.path.join(OUTPUT_DIR, "class_names.npy"), np.array(ALLOWED_CLASSES))

print("[DONE] Preprocessing complete. Classes used:")
for idx, cls in label_map.items():
    print(f"{cls}: {idx}")
