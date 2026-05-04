# ml_models/evaluate_models.py

import os
import time
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tensorflow.keras.models import load_model
import joblib

# Load test data
DATA_PATH = os.path.dirname(__file__)
X_test = np.load(os.path.join(DATA_PATH, "X_test.npy"))
y_test = np.load(os.path.join(DATA_PATH, "y_test.npy"))
class_names = np.load(os.path.join(DATA_PATH, "class_names.npy"))

X_test_flat = X_test.reshape(len(X_test), -1)  # For SVM & KNN

# Dictionary to hold results
results = []

# ---------------- CNN ---------------- #
print("[INFO] Evaluating CNN...")
cnn_model = load_model(os.path.join(DATA_PATH, "cnn_model.h5"))

start = time.time()
y_pred_cnn = cnn_model.predict(X_test)
end = time.time()

y_pred_cnn_cls = np.argmax(y_pred_cnn, axis=1)
latency_cnn = (end - start) * 1000

results.append({
    "Model": "CNN",
    "Accuracy": accuracy_score(y_test, y_pred_cnn_cls),
    "Precision": precision_score(y_test, y_pred_cnn_cls, average='macro'),
    "Recall": recall_score(y_test, y_pred_cnn_cls, average='macro'),
    "F1-Score": f1_score(y_test, y_pred_cnn_cls, average='macro'),
    "Latency (ms)": round(latency_cnn, 2)
})

# ---------------- SVM ---------------- #
print("[INFO] Evaluating SVM...")
svm_model = joblib.load(os.path.join(DATA_PATH, "svm_model.pkl"))

start = time.time()
y_pred_svm = svm_model.predict(X_test_flat)
end = time.time()

latency_svm = (end - start) * 1000

results.append({
    "Model": "SVM",
    "Accuracy": accuracy_score(y_test, y_pred_svm),
    "Precision": precision_score(y_test, y_pred_svm, average='macro'),
    "Recall": recall_score(y_test, y_pred_svm, average='macro'),
    "F1-Score": f1_score(y_test, y_pred_svm, average='macro'),
    "Latency (ms)": round(latency_svm, 2)
})

# ---------------- KNN ---------------- #
print("[INFO] Evaluating KNN...")
knn_model = joblib.load(os.path.join(DATA_PATH, "knn_model.pkl"))

start = time.time()
y_pred_knn = knn_model.predict(X_test_flat)
end = time.time()

latency_knn = (end - start) * 1000

results.append({
    "Model": "KNN",
    "Accuracy": accuracy_score(y_test, y_pred_knn),
    "Precision": precision_score(y_test, y_pred_knn, average='macro'),
    "Recall": recall_score(y_test, y_pred_knn, average='macro'),
    "F1-Score": f1_score(y_test, y_pred_knn, average='macro'),
    "Latency (ms)": round(latency_knn, 2)
})

# ---------------- Final Output ---------------- #
df_results = pd.DataFrame(results)
print("\n=== Model Comparison Summary ===\n")
print(df_results)

# Save as CSV for report
csv_path = os.path.join(DATA_PATH, "model_comparison_results.csv")
df_results.to_csv(csv_path, index=False)
print(f"\n[INFO] Results saved to {csv_path}")
