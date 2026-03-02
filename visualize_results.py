# ==============================================================================
# Script: visualize_4_classes.py
# Purpose: Finds a test sample that contains ALL 4 drought classes and visualizes
#          it to ensure the legend and maps show the complete classification scheme.
# ==============================================================================

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from tensorflow.keras.models import load_model
import os

print("--- Visualizing a Sample containing ALL 4 Drought Classes ---")

# ==========================================================
# 1. CONFIGURATION
# ==========================================================
MODEL_PATH = 'best_attention_unet_model.keras'
X_TEST_PATH = 'X_test_maps.npy'
Y_TEST_PATH = 'Y_test_maps.npy'

# Colors: Red (Severe), Orange (Moderate), Yellow (Mild), Green (None)
# Class order MUST be 0, 1, 2, 3
colors_hex = ['#ff0000', '#ffa500', "#ffff00", '#008000']
CLASS_NAMES = ['Severe', 'Moderate', 'Mild', 'No Drought']
drought_cmap = ListedColormap(colors_hex)
# Define boundaries for the colormap so 0 maps to red, 1 to orange, etc.
bounds = [0, 1, 2, 3, 4]
drought_norm = BoundaryNorm(bounds, drought_cmap.N)

# Custom objects needed for loading model
def sparse_categorical_crossentropy_with_ignore(y_true, y_pred):return tf.keras.losses.sparse_categorical_crossentropy(y_true, y_pred)
def masked_sparse_categorical_accuracy(y_true, y_pred): return tf.keras.metrics.sparse_categorical_accuracy(y_true, y_pred)
custom_objects_dict = {'sparse_categorical_crossentropy_with_ignore': sparse_categorical_crossentropy_with_ignore,
                       'masked_sparse_categorical_accuracy': masked_sparse_categorical_accuracy}

# ==========================================================
# 2. LOAD DATA & MODEL
# ==========================================================
try:
    print("Loading Data...")
    # Handle normalization stats
    if os.path.exists('X_train_maps.npy'): stats_path = 'X_train_maps.npy'
    elif os.path.exists('X_train.npy'): stats_path = 'X_train.npy'
    else: stats_path = X_TEST_PATH
    
    stats = np.load(stats_path)
    X_min, X_max = stats.min(), stats.max()
    del stats

    X_test_raw = np.load(X_TEST_PATH)
    Y_test_raw = np.load(Y_TEST_PATH)

    # Normalize and transpose Input
    X_test = (X_test_raw - X_min) / (X_max - X_min + 1e-7)
    if X_test.ndim == 4 and X_test.shape[1] < X_test.shape[3]:
         X_test = np.transpose(X_test, (0, 2, 3, 1))
    
    print("Loading Model...")
    model = load_model(MODEL_PATH, custom_objects=custom_objects_dict, compile=False)

except Exception as e:
    print(f"Critical Error: {e}")
    exit()

# ==========================================================
# 3. SEARCH FOR A DIVERSE SAMPLE (Containing all 4 classes)
# ==========================================================
print("\nSearching dataset for an image containing ALL 4 classes (Severe, Moderate, Mild, No Drought)...")
sample_index = -1

for i in range(len(Y_test_raw)):
    # Get ground truth map & handle shapes
    gt_map = Y_test_raw[i]
    if gt_map.ndim == 3: gt_map = np.squeeze(gt_map)
    
    # Create a mask for valid pixels (not background 255)
    valid_mask = (gt_map != 255)
    valid_pixels = gt_map[valid_mask]
    
    if len(valid_pixels) == 0: continue

    # Check presence of all 4 classes (using threshold of 20 pixels to ensure visibility)
    threshold = 20
    has_c0 = np.sum(valid_pixels == 0) > threshold # Severe
    has_c1 = np.sum(valid_pixels == 1) > threshold # Moderate
    has_c2 = np.sum(valid_pixels == 2) > threshold # Mild
    has_c3 = np.sum(valid_pixels == 3) > threshold # No Drought

    if has_c0 and has_c1 and has_c2 and has_c3:
        sample_index = i
        print(f"Found diverse sample at Index: {i}")
        print(f"Class counts - Severe: {np.sum(valid_pixels==0)}, Mod: {np.sum(valid_pixels==1)}, Mild: {np.sum(valid_pixels==2)}, None: {np.sum(valid_pixels==3)}")
        break

if sample_index == -1:
    print("\nWARNING: Could not find a single image with significant amounts of ALL 4 classes simultaneously.")
    print("Falling back to a default index. The legend will still show all 4 classes, but some colors might be missing in the map.")
    sample_index = 20 # Default fallback

# ==========================================================
# 4. PREDICT & PLOT
# ==========================================================
print(f"\nVisualizing Sample Index: {sample_index}")

# Prepare Input
sample_x = X_test[sample_index:sample_index+1]

# Prepare Ground Truth
y_true_raw = Y_test_raw[sample_index]
if y_true_raw.ndim == 3: y_true_map = np.squeeze(y_true_raw)
else: y_true_map = y_true_raw

# Create Mask for background
mask = (y_true_map == 255)

# Generate Prediction
print("Generating prediction...")
pred_probs = model.predict(sample_x, verbose=0)
pred_map = np.argmax(pred_probs, axis=-1)[0]

# Apply masks for visualization
masked_true = np.ma.masked_where(mask, y_true_map)
masked_pred = np.ma.masked_where(mask, pred_map)

# Calculate Accuracy Map
correct_pixels = (pred_map == y_true_map)
masked_accuracy = np.ma.masked_where(mask, correct_pixels)

# --- PLOT ---
fig, axes = plt.subplots(1, 3, figsize=(15, 6))
fig.suptitle(f'4-Class Drought Classification Analysis (Sample Index {sample_index})', fontsize=16, fontweight='bold')

# 1. Ground Truth
im1 = axes[0].imshow(masked_true, cmap=drought_cmap, norm=drought_norm)
axes[0].set_title("Ground Truth (Actual)", fontsize=12)
axes[0].axis('off')

# 2. Model Prediction
im2 = axes[1].imshow(masked_pred, cmap=drought_cmap, norm=drought_norm)
axes[1].set_title("Attention U-Net Prediction", fontsize=12)
axes[1].axis('off')

# 3. Accuracy Map
axes[2].imshow(masked_accuracy, cmap='gray', vmin=0, vmax=1)
axes[2].set_title("Prediction Accuracy\n(Black = Error, White = Correct)", fontsize=12)
axes[2].axis('off')

# --- FORCE 4-CLASS LEGEND ---
# Create a dedicated axis for the legend at the bottom
# CHANGE: Moved the 'bottom' position up from 0.08 to 0.12
cbar_ax = fig.add_axes([0.2, 0.12, 0.6, 0.04]) # [left, bottom, width, height]
# Explicitly set ticks at the center of each color bin (0.5, 1.5, 2.5, 3.5)
cb = fig.colorbar(im1, cax=cbar_ax, orientation='horizontal', ticks=[0.5, 1.5, 2.5, 3.5])
# Explicitly set the labels for those ticks
cb.set_ticklabels(CLASS_NAMES)
cb.set_label('Drought Severity Classification', fontsize=12, labelpad=10)
cb.ax.tick_params(labelsize=11)

# CHANGE: Increased bottom margin from 0.2 to 0.25 to make room for the text
plt.subplots_adjust(bottom=0.25, wspace=0.15)

save_path = "Final_4Class_Visualization.png"
# Added pad_inches to ensure the saved file also doesn't cut off text
plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.2)
print(f"\n✅ Success! Graph saved to: {save_path}")
plt.show()