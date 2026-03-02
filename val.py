import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, jaccard_score
import os

# Set TensorFlow to use less verbose logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

print("--- Calculating Professional Metrics (F1-Score & IoU) ---")

# ==========================================================
# 1. CONFIGURATION
# ==========================================================
MODEL_PATH = 'best_attention_unet_model.keras'
TRAIN_STATS_PATH = 'X_train_maps.npy'
TEST_X_PATH = 'X_test_maps.npy'
TEST_Y_PATH = 'Y_test_maps.npy'

CLASS_NAMES = ["Severe Drought", "Moderate Drought", "Mild Drought", "No Drought"]

# ==========================================================
# 2. DEFINE CUSTOM FUNCTIONS
# (These MUST match what you used during training)
# ==========================================================
def sparse_categorical_crossentropy_with_ignore(y_true, y_pred):
    return 0 # Placeholder for loading
def masked_sparse_categorical_accuracy(y_true, y_pred):
    return 0 # Placeholder for loading

# ==========================================================
# 3. LOAD DATA & MODEL
# ==========================================================
try:
    print("Loading Test Data...")
    X_test_raw = np.load(TEST_X_PATH)
    Y_test_raw = np.load(TEST_Y_PATH)
    
    print("Loading Training Stats for Normalization...")
    # We need min/max to scale the test data exactly like training data
    if os.path.exists(TRAIN_STATS_PATH):
        X_train_raw = np.load(TRAIN_STATS_PATH)
        X_MIN = X_train_raw.min()
        X_MAX = X_train_raw.max()
    else:
        # Fallback if train file is missing (approximate values)
        print("Warning: X_train_maps.npy not found. Using default normalization.")
        X_MIN, X_MAX = 0.0, 1.0 

    print(f"Loading Model: {MODEL_PATH}...")
    model = load_model(MODEL_PATH, custom_objects={
        'sparse_categorical_crossentropy_with_ignore': sparse_categorical_crossentropy_with_ignore,
        'masked_sparse_categorical_accuracy': masked_sparse_categorical_accuracy
    })

except Exception as e:
    print(f"Error: {e}")
    print("Make sure you are running this in Colab where your .npy files are!")
    exit()

# ==========================================================
# 4. PREDICT
# ==========================================================
print("Running Predictions on Test Set...")

# Normalize using the training stats
X_test = (X_test_raw - X_MIN) / (X_MAX - X_MIN)
# Transpose: (N, 2, 128, 128) -> (N, 128, 128, 2)
X_test = np.transpose(X_test, (0, 2, 3, 1))

# Predict
Y_pred_probs = model.predict(X_test, verbose=1)
Y_pred_classes = np.argmax(Y_pred_probs, axis=-1)

# ==========================================================
# 5. FLATTEN & MASK (Crucial Step)
# ==========================================================
print("Calculating Metrics...")

# Flatten to 1D arrays (lists of pixels)
y_true_flat = Y_test_raw.flatten()
y_pred_flat = Y_pred_classes.flatten()

# Remove "No Data" (Class 255) pixels
# We strictly evaluate only valid pixels
valid_mask = (y_true_flat != 255)

y_true_clean = y_true_flat[valid_mask]
y_pred_clean = y_pred_flat[valid_mask]

# ==========================================================
# 6. CALCULATE SCORES
# ==========================================================

# F1-Score Report
report = classification_report(y_true_clean, y_pred_clean, target_names=CLASS_NAMES, digits=4)

# IoU Score (Intersection over Union)
iou_scores = jaccard_score(y_true_clean, y_pred_clean, average=None)

# ==========================================================
# 7. PRINT REPORT
# ==========================================================
print("\n" + "="*60)
print("FINAL SCIENTIFIC EVALUATION REPORT")
print("="*60)

print("\n--- CLASSIFICATION REPORT (Precision/Recall/F1) ---")
print(report)

print("\n--- INTERSECTION OVER UNION (IoU) ---")
print(f"{'Class Name':<20} | {'IoU Score':<10}")
print("-" * 35)
for i, name in enumerate(CLASS_NAMES):
    print(f"{name:<20} | {iou_scores[i]:.4f}")
print("-" * 35)
print(f"{'Mean IoU':<20} | {np.mean(iou_scores):.4f}")
print("="*60)