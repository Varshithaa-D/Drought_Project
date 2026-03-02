import numpy as np
import tensorflow as tf
import rasterio
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

print("--- Starting Phase 7: Final 2016 Drought Map ---")

# ==========================================================
# 1. CONFIGURATION
# ==========================================================
NEW_IMAGE_PATH = 'InputMap_2016_05_05.tif' 
OUTPUT_FILENAME = 'FINAL_SEVERE_DROUGHT_2016.tif'
MODEL_PATH = 'best_attention_unet_model.keras'
STATS_PATH = 'X_train_maps.npy' 

# Sensitivity: Lower = More Red. 0.35 is a good balance.
SEVERE_CONFIDENCE_THRESHOLD = 0.35 

CLASS_NAMES = ["Severe", "Moderate", "Mild", "No Drought"]
colors = ['#FF0000', '#FFA500', '#FFFF00', '#00FF00'] 
custom_cmap = mcolors.ListedColormap(colors)
bounds = [0, 1, 2, 3, 4]
norm = mcolors.BoundaryNorm(bounds, custom_cmap.N)

def sparse_categorical_crossentropy_with_ignore(y_true, y_pred): return 0 
def masked_sparse_categorical_accuracy(y_true, y_pred): return 0 

try:
    print("Loading resources...")
    model = load_model(MODEL_PATH, custom_objects={
        'sparse_categorical_crossentropy_with_ignore': sparse_categorical_crossentropy_with_ignore,
        'masked_sparse_categorical_accuracy': masked_sparse_categorical_accuracy
    })
    X_train_raw = np.load(STATS_PATH)
    X_min, X_max = X_train_raw.min(), X_train_raw.max()
    
    # ==========================================================
    # 2. LOAD & CHECK IMAGE (The Red Square Fix)
    # ==========================================================
    print(f"Processing {NEW_IMAGE_PATH}...")
    with rasterio.open(NEW_IMAGE_PATH) as src:
        new_image_raw = src.read()
        profile = src.profile
        
        # 1. Check if image is empty (All NaNs or All Zeros)
        if np.isnan(new_image_raw).all() or np.all(new_image_raw == 0):
            print(f"\n❌ ERROR: {NEW_IMAGE_PATH} is EMPTY (Clouds/No Data).")
            print("Please download a DIFFERENT date from Google Drive (e.g., May 15, May 20).")
            exit()

        # 2. Create a Robust Mask (Handles both 0 and NaN)
        # If a pixel is 0 or NaN in any band, it is background
        nodata_mask = np.isnan(new_image_raw).any(axis=0) | (new_image_raw == 0).all(axis=0)
        
        # 3. Fix NaNs for prediction (Replace NaN with 0 to prevent crash)
        new_image_fixed = np.nan_to_num(new_image_raw, nan=X_min)

    # Normalize
    new_image_transposed = np.transpose(new_image_fixed, (1, 2, 0))
    new_image_norm = (new_image_transposed - X_min) / (X_max - X_min)
    input_data = np.expand_dims(new_image_norm, axis=0)

    # ==========================================================
    # 3. PREDICT WITH CALIBRATION
    # ==========================================================
    print("Running prediction...")
    pred_probs = model.predict(input_data, verbose=1)[0] 
    
    # Calibration Logic
    prob_severe = pred_probs[:, :, 0]
    final_class_map = np.argmax(pred_probs, axis=-1)
    
    # Force Severe if confidence > 35% (and not Green)
    mask_force_severe = (prob_severe > SEVERE_CONFIDENCE_THRESHOLD) & (final_class_map != 3)
    final_class_map[mask_force_severe] = 0 
    
    # Apply Background Mask (-9999)
    final_map = np.where(nodata_mask, -9999, final_class_map).astype(np.int32)

    # Save
    profile.update(count=1, dtype=rasterio.int32, nodata=-9999, compress='lzw')
    with rasterio.open(OUTPUT_FILENAME, 'w', **profile) as dst:
        dst.write(final_map, 1)
    print(f"Saved {OUTPUT_FILENAME}")

    # ==========================================================
    # 4. VISUALIZE CORRECTLY
    # ==========================================================
    print("Displaying Map...")
    plt.figure(figsize=(10, 8))
    
    # Mask the -9999 values so they are TRANSPARENT
    final_map_masked = np.ma.masked_where(final_map == -9999, final_map)
    
    plt.imshow(final_map_masked, cmap=custom_cmap, norm=norm, interpolation='nearest')
    cbar = plt.colorbar(ticks=[0.5, 1.5, 2.5, 3.5])
    cbar.ax.set_yticklabels(CLASS_NAMES)
    plt.title(f"2016 Severe Drought Map (Calibrated)")
    plt.axis('off')
    plt.show()

except Exception as e:
    print(f"Error: {e}")