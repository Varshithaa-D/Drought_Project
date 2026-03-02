# ==============================================================================
# FILE NAME: generate_final_graph.py
# DESCRIPTION: Generates 4-panel analysis with improved layout alignment.
#              ACTUAL = Black (Solid)
#              PREDICTED = Class Color (Dashed) -> Green, Yellow, Orange, Red
# ==============================================================================

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
import os
import gc

# --- CONFIGURATION ---
# Make sure these paths exactly match your files
MODEL_PATH = 'best_attention_unet_model.keras'
X_TEST_PATH = 'X_test_maps.npy'
Y_TEST_PATH = 'Y_test_maps.npy'
OUTPUT_FILENAME = "final_drought_analysis_colored.png"

# --- COLOR SETTINGS ---
ACTUAL_COLOR = '#000000' # Black for ALL Actual lines

# Prediction Colors (Matches the drought severity)
CLASS_INFO = [
    {"id": 0, "name": "No Drought",       "pred_color": "#228B22"}, # Forest Green
    {"id": 1, "name": "Mild Drought",     "pred_color": "#DAA520"}, # Goldenrod (Dark Yellow)
    {"id": 2, "name": "Moderate Drought", "pred_color": "#FF8C00"}, # Dark Orange
    {"id": 3, "name": "Severe Drought",   "pred_color": "#CC0000"}  # Strong Red
]

# --- SETUP CUSTOM OBJECTS FOR LOADING ---
def categorical_focal_loss(gamma=2.0, alpha=0.25):
    def focal_loss_fixed(y_true, y_pred): return tf.keras.losses.categorical_crossentropy(y_true, y_pred)
    return focal_loss_fixed

# Define both possible names for the metric just in case
def masked_accuracy(y_true, y_pred): return 1.0
def masked_sparse_categorical_accuracy(y_true, y_pred): return 1.0

print("--- Generating Final Colored Analysis Graph ---")

# 1. Load Data & Model
try:
    print("Loading Data...")
    X_test = np.load(X_TEST_PATH)
    Y_test = np.load(Y_TEST_PATH).astype(np.int32)

    # Handle Normalization
    if os.path.exists('X_train_maps.npy'):
        stats = np.load('X_train_maps.npy')
        g_min, g_max = stats.min(), stats.max()
        del stats
    elif os.path.exists('X_train.npy'):
         stats = np.load('X_train.npy')
         g_min, g_max = stats.min(), stats.max()
         del stats
    else:
        # Fallback to test data stats if train stats not found
        g_min, g_max = X_test.min(), X_test.max()
    
    X_test = (X_test - g_min) / (g_max - g_min + 1e-7) # Add epsilon to avoid div by zero

    # Handle Shape Transposition (ensure channels-last)
    if X_test.ndim == 4 and X_test.shape[1] < X_test.shape[3]:
        X_test = np.transpose(X_test, (0, 2, 3, 1))
    
    # Handle Ground Truth Shape
    if Y_test.ndim == 4: 
        Y_test = np.squeeze(Y_test)
    if Y_test.ndim == 3 and Y_test.shape[-1] == 1:
        Y_test = np.squeeze(Y_test, axis=-1)

    print("Loading Model...")
    # Dictionary containing all potential custom objects needed for loading
    custom_objects_dict = {
        'focal_loss_fixed': categorical_focal_loss(),
        'masked_accuracy': masked_accuracy,
        'masked_sparse_categorical_accuracy': masked_sparse_categorical_accuracy,
        'sparse_categorical_crossentropy_with_ignore': categorical_focal_loss() # Placeholder if needed
    }
    model = load_model(MODEL_PATH, custom_objects=custom_objects_dict, compile=False)

except Exception as e:
    print(f"\nCRITICAL ERROR loading data or model: {e}")
    print("Please verify file paths and names in the CONFIGURATION section.")
    exit()

# 2. Predict & Calculate Coverage Histories
print("Calculating predictions (this may take a moment)...")
BATCH_SIZE = 32
y_pred_maps = []
# Use batches to prevent OOM errors on large datasets
for i in range(0, len(X_test), BATCH_SIZE):
    batch_x = X_test[i:i+BATCH_SIZE]
    # Predict and get class index (argmax)
    preds = np.argmax(model.predict(batch_x, verbose=0), axis=-1)
    y_pred_maps.append(preds)
y_pred = np.concatenate(y_pred_maps, axis=0)

# Initialize storage for coverage percentages over time
history = {0: {'true': [], 'pred': []}, 1: {'true': [], 'pred': []}, 
           2: {'true': [], 'pred': []}, 3: {'true': [], 'pred': []}}

print("Processing temporal coverage data...")
# Iterate through each time step (each map)
for i in range(len(Y_test)):
    true_map = Y_test[i]
    pred_map = y_pred[i]
    
    # Create mask for valid pixels (ignoring background value 255)
    valid_mask = (true_map != 255)
    total_valid = np.sum(valid_mask)
    
    if total_valid == 0:
        # If map is entirely background, record 0% for all classes
        for cid in range(4): history[cid]['true'].append(0); history[cid]['pred'].append(0)
        continue

    # Calculate percentage coverage for each class
    for cls in CLASS_INFO:
        cid = cls['id']
        # Count pixels belonging to class 'cid' within the valid area
        t_count = np.sum((true_map == cid) & valid_mask)
        p_count = np.sum((pred_map == cid) & valid_mask)
        
        # Convert to percentage
        history[cid]['true'].append((t_count / total_valid) * 100)
        history[cid]['pred'].append((p_count / total_valid) * 100)

# 3. Plotting with Improved Alignment
print("Generating graphs...")
# Create 2x2 grid of subplots
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
# Add an overall title to the figure
fig.suptitle("Drought Severity Coverage Analysis", fontsize=16, fontweight='bold', y=0.98)
axes = axes.flatten()
time_steps = np.arange(len(Y_test))

for i, cls in enumerate(CLASS_INFO):
    cid = cls['id']
    name = cls['name']
    pred_color = cls['pred_color'] # Specific color for this class
    ax = axes[i]
    
    # PLOT ACTUAL (Always solid Black)
    ax.plot(time_steps, history[cid]['true'], color=ACTUAL_COLOR, linestyle='-', linewidth=2, label='Actual (Ground Truth)', alpha=0.8)
    
    # PLOT PREDICTED (Dashed specific class color)
    ax.plot(time_steps, history[cid]['pred'], color=pred_color, linestyle='--', linewidth=2.5, label='Attention U-Net Prediction')
    
    # Fill area between lines for visual emphasis of divergence
    ax.fill_between(time_steps, history[cid]['true'], history[cid]['pred'], color=pred_color, alpha=0.15)

    # Styling
    ax.set_title(f"{name}", fontsize=14, fontweight='bold') 
    ax.set_ylabel('% Areal Coverage', fontsize=10)
    ax.set_xlabel('Time Step (Image Index)', fontsize=10)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # Ensure Y-axis starts at 0 for accurate representation
    ax.set_ylim(bottom=0)
    
    # Add legend with a white background for readability
    ax.legend(loc='best', frameon=True, facecolor='white', framealpha=1.0, fontsize=9)

# IMPROVED ALIGNMENT: Use tight_layout with padding to prevent overlaps
# rect=[0, 0.03, 1, 0.95] reserves space at the top for the suptitle
plt.tight_layout(rect=[0, 0.03, 1, 0.95], w_pad=3.0, h_pad=3.0)

# Save and display
plt.savefig(OUTPUT_FILENAME, dpi=300, bbox_inches='tight')
print(f"\n✅ Success! Saved final colored graph to: {OUTPUT_FILENAME}")
plt.show()