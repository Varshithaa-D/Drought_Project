import numpy as np
import tensorflow as tf
import rasterio
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import os

# Set TensorFlow to use less verbose logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

print("--- Starting Phase 7: Generating 2025 Drought Map ---")

# !!! UPDATE THIS WITH A 'GOOD' FILE NAME !!!
NEW_IMAGE_PATH = 'InputMap_2025_02_20.tif'
OUTPUT_FILENAME = 'FINAL_DROUGHT_PREDICTION_202.tif'
MODEL_PATH = 'best_attention_unet_model.keras'
STATS_PATH = 'X_train_maps.npy' 

CLASS_NAMES = ["Severe", "Moderate", "Mild", "No Drought"]
colors = ['#FF0000', '#FFA500', '#FFFF00', '#00FF00'] 
custom_cmap = mcolors.ListedColormap(colors)
bounds = [0, 1, 2, 3, 4]
norm = mcolors.BoundaryNorm(bounds, custom_cmap.N)

# Custom functions for loading
def sparse_categorical_crossentropy_with_ignore(y_true, y_pred): return 0 
def masked_sparse_categorical_accuracy(y_true, y_pred): return 0 

try:
    print("Loading model and stats...")
    model = load_model(MODEL_PATH, custom_objects={
        'sparse_categorical_crossentropy_with_ignore': sparse_categorical_crossentropy_with_ignore,
        'masked_sparse_categorical_accuracy': masked_sparse_categorical_accuracy
    })
    
    X_train_raw = np.load(STATS_PATH)
    X_min = X_train_raw.min()
    X_max = X_train_raw.max()
    
    print(f"Processing {NEW_IMAGE_PATH}...")
    with rasterio.open(NEW_IMAGE_PATH) as src:
        new_image_raw = src.read()
        profile = src.profile
        
        # 1. Identify NoData (NaN or 0)
        # Create a mask where True = Bad Data
        nodata_mask = np.isnan(new_image_raw).any(axis=0) | (new_image_raw == 0).all(axis=0)

        # 2. Fix NaNs (Convert to 0 so math doesn't break)
        new_image_fixed = np.nan_to_num(new_image_raw, nan=X_min)

    # Normalize
    new_image_transposed = np.transpose(new_image_fixed, (1, 2, 0))
    new_image_norm = (new_image_transposed - X_min) / (X_max - X_min)
    input_data = np.expand_dims(new_image_norm, axis=0)

    # Predict
    print("Running prediction...")
    pred_probs = model.predict(input_data, verbose=1)
    pred_map = np.argmax(pred_probs, axis=-1)[0] 

    # Apply Mask (-9999 for background)
    final_map = np.where(nodata_mask, -9999, pred_map).astype(np.int32)

    # Save
    profile.update(count=1, dtype=rasterio.int32, nodata=-9999, compress='lzw')
    with rasterio.open(OUTPUT_FILENAME, 'w', **profile) as dst:
        dst.write(final_map, 1)
    print(f"Saved {OUTPUT_FILENAME}")

    # Visualize
    print("Displaying Map...")
    plt.figure(figsize=(10, 8))
    final_map_masked = np.ma.masked_where(final_map == -9999, final_map)
    
    plt.imshow(final_map_masked, cmap=custom_cmap, norm=norm, interpolation='nearest')
    cbar = plt.colorbar(ticks=[0.5, 1.5, 2.5, 3.5])
    cbar.ax.set_yticklabels(CLASS_NAMES)
    plt.title(f"Drought Prediction: {NEW_IMAGE_PATH}")
    plt.axis('off')
    plt.show()

except Exception as e:
    print(f"Error: {e}")