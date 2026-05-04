import numpy as np
import os
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

# Load data and model
print("[INFO] Loading data...")
DATA_PATH = os.path.dirname(__file__)
X_test = np.load(os.path.join(DATA_PATH, "X_test.npy"))
y_test = np.load(os.path.join(DATA_PATH, "y_test.npy"))
class_names = np.load(os.path.join(DATA_PATH, "class_names.npy"))

model = load_model(os.path.join(DATA_PATH, "cnn_model.h5"))
y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)

# Find correct and incorrect predictions
correct_indices = np.where(y_pred_classes == y_test)[0]
incorrect_indices = np.where(y_pred_classes != y_test)[0]

# How many examples to show per category
num_examples = 3

# Handle limited or empty incorrect predictions
correct_samples = np.random.choice(correct_indices, min(num_examples, len(correct_indices)), replace=False)

if len(incorrect_indices) == 0:
    print("[WARNING] No misclassified samples found — CNN predicted all gestures correctly!")
    incorrect_samples = []
else:
    incorrect_samples = np.random.choice(incorrect_indices, min(num_examples, len(incorrect_indices)), replace=False)

# Set up figure
fig, axs = plt.subplots(2, num_examples, figsize=(12, 5))
fig.suptitle("Qualitative Examples: CNN Gesture Classification", fontsize=16)

# Plot correct predictions
for i in range(num_examples):
    if i < len(correct_samples):
        idx = correct_samples[i]
        axs[0, i].imshow(X_test[idx].squeeze(), cmap='gray')
        axs[0, i].set_title(f"✓ True: {class_names[y_test[idx]]}\nPred: {class_names[y_pred_classes[idx]]}")
    axs[0, i].axis('off')

# Plot incorrect predictions or show empty
for i in range(num_examples):
    if i < len(incorrect_samples):
        idx = incorrect_samples[i]
        axs[1, i].imshow(X_test[idx].squeeze(), cmap='gray')
        axs[1, i].set_title(f"✗ True: {class_names[y_test[idx]]}\nPred: {class_names[y_pred_classes[idx]]}", color='red')
    else:
        axs[1, i].axis('off')

axs[0, 0].set_ylabel("✔️ Correct", size=14)
axs[1, 0].set_ylabel("❌ Wrong", size=14)

plt.tight_layout()
plt.subplots_adjust(top=0.8)
output_path = os.path.join(DATA_PATH, "qualitative_examples.png")
plt.savefig(output_path)
plt.show()

print(f"[INFO] Saved figure: {output_path}")
