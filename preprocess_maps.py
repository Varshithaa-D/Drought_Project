import numpy as np
import rasterio
import os
import glob
from tqdm import tqdm
from sklearn.model_selection import train_test_split

print("--- Starting Phase 2: Map Preprocessing ---")

# --- 1. CONFIGURATION ---

DATA_FOLDER = "GEE_Drought_Maps_2003_2024"
IMG_HEIGHT = 128
IMG_WIDTH = 128
VHI_BINS = [0.3, 0.4, 0.5] # Cutoff points for 4 classes
# Class 0: VHI < 0.3 (Severe)
# Class 1: 0.3 <= VHI < 0.4 (Moderate)
# Class 2: 0.4 <= VHI < 0.5 (Mild)
# Class 3: VHI >= 0.5 (No Drought)

# --- 2. FIND ALL YOUR IMAGE FILES ---
all_image_paths = glob.glob(os.path.join(DATA_FOLDER, "*.tif"))
all_image_paths.sort() 

total_files = len(all_image_paths)
print(f"Found {total_files} GeoTIFF images.") # This should print 841
if total_files == 0:
    print(f"ERROR: No .tif files found in folder '{DATA_FOLDER}'.")
    print("Please make sure you have downloaded your files and the folder name is correct.")
    exit()

# --- 3. PREPARE LISTS TO HOLD THE DATA ---
X_data_list = [] 
Y_data_list = [] 

# --- 4. MAIN PROCESSING LOOP ---
print(f"Processing all {total_files} maps...")
for path in tqdm(all_image_paths): # tqdm shows a progress bar
    try:
        with rasterio.open(path) as src:
            # Check if file has 3 bands (LST, NDVI, VHI)
            if src.count != 3:
                print(f"\nSkipping file {path}: Expected 3 bands, found {src.count}")
                continue

            # --- a. Create X (Input) Data ---
            # Read bands 1 (LST) and 2 (NDVI)
            input_bands = src.read(
                [1, 2], 
                out_shape=(2, IMG_HEIGHT, IMG_WIDTH), # Resize to 128x128
                resampling=rasterio.enums.Resampling.bilinear
            )
            
            # --- b. Create Y (Answer) Data ---
            # Read band 3 (VHI)
            vhi_band = src.read(
                3, 
                out_shape=(1, IMG_HEIGHT, IMG_WIDTH), # Resize to 128x128
                resampling=rasterio.enums.Resampling.bilinear
            )
            
            # --- c. Classify the Y (Answer) Map ---
            # This converts VHI numbers (like 0.35) into classes (like 1)
            classified_map = np.digitize(vhi_band, VHI_BINS)
            
            # --- d. Handle Missing Data (NaNs) ---
            # Find where the original VHI data was missing (NaN)
            nan_mask = np.isnan(vhi_band)
            
            # Set X data NaNs to -99 (a placeholder)
            input_bands = np.nan_to_num(input_bands, nan=-99)
            
            # Set Y data NaNs to 255 (our 'ignore' class)
            classified_map[nan_mask] = 255
            
            X_data_list.append(input_bands)
            Y_data_list.append(classified_map)

    except Exception as e:
        print(f"\nError processing file {path}: {e}")

print("All maps processed.")

# --- 5. STACK ALL DATA INTO FINAL NUMPY ARRAYS ---
if not X_data_list:
    print("\n--- FATAL ERROR ---")
    print("No data was processed. X_data_list is empty.")
    exit()
    
print("Stacking all data into final .npy arrays...")
X_data = np.stack(X_data_list, axis=0)
Y_data = np.stack(Y_data_list, axis=0)

# --- 6. SPLIT DATA (TRAIN, VALIDATION, TEST) ---
# We split into 70% Train, 15% Validation, 15% Test
X_train, X_temp, Y_train, Y_temp = train_test_split(
    X_data, Y_data, test_size=0.3, random_state=42
)
X_val, X_test, Y_val, Y_test = train_test_split(
    X_temp, Y_temp, test_size=0.5, random_state=42
)

print("\nData splitting complete:")
print(f"X_train shape: {X_train.shape} | Y_train shape: {Y_train.shape}")
print(f"X_val shape:   {X_val.shape}   | Y_val shape: {Y_val.shape}")
print(f"X_test shape:  {X_test.shape}  | Y_test shape: {Y_test.shape}")

# --- 7. SAVE THE FINAL .NPY FILES ---
print("Saving final .npy files...")
np.save('X_train_maps.npy', X_train)
np.save('Y_train_maps.npy', Y_train)
np.save('X_val_maps.npy', X_val)
np.save('Y_val_maps.npy', Y_val)
np.save('X_test_maps.npy', X_test)
np.save('Y_test_maps.npy', Y_test)

print("\n--- Phase 2: Map Preprocessing COMPLETE ---")
print("Your .npy map files are ready for training.")