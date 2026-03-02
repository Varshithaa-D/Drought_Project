
## Project Overview
This repository contains the codebase for generating pixel-level drought severity maps for the Bagalkot District.It leverages an Attention U-Net architecture optimized by a Hybrid Whale Optimization Algorithm and Grey Wolf Optimizer (WOA-GWO). 

By processing a 21-year harmonized dataset (2003-2024) of Landsat 5, 7, 8, and 9 imagery, the model evaluates the Vegetation Health Index (VHI) derived from Land Surface Temperature (LST) and NDVI.It classifies regions into four categories: Severe, Moderate, Mild, and No Drought.

---

## 🛠️ Prerequisites & Installation
Ensure you have Python 3.8+ installed. You will need the following key libraries:
* `tensorflow`
* `earthengine-api` 
* `rasterio`
* `numpy`
* `matplotlib`
* `scikit-learn`

---

## 🚀 How to Run the Project Pipeline

### Phase 1: Data Extraction (Google Earth Engine)
1. **Historical Data (2003-2024):** Run `export.py`.
2. **2016 Severe Drought Validation:** Run `export_2016_drought.py`.
3. **2025 Recent Data:** Run `export_2025_inputs.py`.

### Phase 2: Data Preprocessing
* Run `preprocess_maps.py`. 

### Phase 3: Hyperparameter Optimization (Optional)
* Run `train_maps.py`.

### Phase 4: Model Training
* Run `train_final.py`.This trains the model using the optimal 49 filters and a learning rate of 0.000788.

### Phase 5: Evaluation & Validation
* **Metrics:** Run `val.py`.
***Baseline Comparison:** Run `baseline_comparison.py`.

### Phase 6: Visualization & Mapping
1. **Temporal Coverage:** Run `graph.py`.
2. **4-Class Visualization:** Run `visualize_results.py`.
3. **Generate Final Maps:** Use `predict_calibrated.py` and `predict_new_image.py`.

---

## 📊 Key Results
* **Accuracy:** Achieved an 84.7% validation accuracy.
* **Improvement:** Demonstrated a +76.6% improvement in accuracy compared to the standard U-Net baseline.
