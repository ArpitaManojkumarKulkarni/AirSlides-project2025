# ml_models/train_svm.py

import numpy as np
import os
import time
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load preprocessed data
print("[INFO] Loading data...")
DATA_PATH = os.path.dirname(__file__)
X_train = np.load(os.path.join(DATA_PATH, "X_train.npy"))
X_test = np.load(os.path.join(DATA_PATH, "X_test.npy"))
y_train = np.load(os.path.join(DATA_PATH, "y_train.npy"))
y_test = np.load(os.path.join(DATA_PATH, "y_test.npy"))
class_names = np.load(os.path.join(DATA_PATH, "class_names.npy"))

# Flatten images for SVM input (96x96 -> 9216)
X_train_flat = X_train.reshape(len(X_train), -1)
X_test_flat = X_test.reshape(len(X_test), -1)

# Define SVM parameter grid
param_grid = {
    'C': [0.1, 1, 10],
    'kernel': ['linear', 'rbf']
}

print("[INFO] Starting GridSearchCV...")
start_train = time.time()
grid = GridSearchCV(SVC(), param_grid, cv=3, scoring='accuracy', verbose=2, n_jobs=1)
grid.fit(X_train_flat, y_train)
end_train = time.time()

print(f"[INFO] Best parameters: {grid.best_params_}")
print(f"[INFO] Training time: {end_train - start_train:.2f} seconds")

# Save best model
best_model = grid.best_estimator_
joblib.dump(best_model, os.path.join(DATA_PATH, "svm_model.pkl"))
print("[INFO] SVM model saved to svm_model.pkl")

# Plot Validation Curve (C vs. Accuracy)
results = grid.cv_results_
C_values = param_grid['C']
kernel_types = param_grid['kernel']

for kernel in kernel_types:
    mean_scores = [results['mean_test_score'][i]
                   for i in range(len(results['params']))
                   if results['params'][i]['kernel'] == kernel]
    plt.plot(C_values, mean_scores, label=f'kernel={kernel}')

plt.title("SVM Validation Accuracy vs. C")
plt.xlabel("C (Regularization Parameter)")
plt.ylabel("Mean CV Accuracy")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(DATA_PATH, "svm_validation_curve.png"))
plt.show()

# Test Evaluation
start_test = time.time()
y_pred = best_model.predict(X_test_flat)
end_test = time.time()

acc = accuracy_score(y_test, y_pred)
print(f"\n[INFO] Test Accuracy: {acc:.4f}")
print(f"[INFO] Prediction time: {(end_test - start_test)*1000:.2f} ms")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=class_names))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Purples',
            xticklabels=class_names, yticklabels=class_names)
plt.title("SVM Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.savefig(os.path.join(DATA_PATH, "svm_confusion_matrix.png"))
plt.show()
