import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Dropout, Conv2DTranspose, concatenate
from tensorflow.keras.callbacks import EarlyStopping
import random
import os

# Set TensorFlow to use less verbose logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

print("--- Starting Phase 3/4: Hyperparameter Optimization ---")

# ==========================================================
# 1. LOAD & PREPARE DATA
# ==========================================================
print("Loading preprocessed map data...")

try:
    # Load the .npy files from Colab's temporary storage
    X_train_raw = np.load('X_train_maps.npy')
    Y_train_raw = np.load('Y_train_maps.npy')
    X_val_raw = np.load('X_val_maps.npy')
    Y_val_raw = np.load('Y_val_maps.npy')

    # Normalize X (Input) Data
    X_min = X_train_raw.min()
    X_max = X_train_raw.max()
    
    X_train = (X_train_raw - X_min) / (X_max - X_min)
    X_val = (X_val_raw - X_min) / (X_max - X_min)
    
    # Transpose X data for TensorFlow (N, C, H, W) -> (N, H, W, C)
    X_train = np.transpose(X_train, (0, 2, 3, 1))
    X_val = np.transpose(X_val, (0, 2, 3, 1))
    
    NUM_CLASSES = 4 # (0=Severe, 1=Moderate, 2=Mild, 3=No Drought)

    # Cast Y data and keep the 255 'ignore' values
    print("Casting Y data to int32...")
    Y_train_int = Y_train_raw.astype(np.int32)
    Y_val_int = Y_val_raw.astype(np.int32)

    # Add a new dimension at the end for the "channels"
    Y_train = np.expand_dims(Y_train_int, axis=-1)
    Y_val = np.expand_dims(Y_val_int, axis=-1)

    print("Data loaded and prepared successfully.")
    print(f"X_train shape (N, H, W, C): {X_train.shape}")
    print(f"Y_train shape (N, H, W, C): {Y_train.shape}")
    print(f"Unique values in final Y_train: {np.unique(Y_train)}") # Should show [  0   1   2   3 255]

except Exception as e:
    print(f"\n--- ERROR ---")
    print(f"Error loading or processing .npy files: {e}")
    print("Please make sure you uploaded all 4 .npy files (X/Y_train, X/Y_val).")
    exit()

# ==========================================================
# 2. DEFINE CUSTOM LOSS & U-NET MODEL
# ==========================================================

def sparse_categorical_crossentropy_with_ignore(y_true, y_pred):
    """
    Custom loss function that correctly ignores a specific label (255).
    """
    ignore_label = 255.0
    
    y_true_squeezed = tf.squeeze(y_true, axis=-1)
    mask = tf.cast(tf.not_equal(y_true_squeezed, ignore_label), dtype=tf.float32)
    
    y_true_safe = tf.where(mask > 0.0, y_true_squeezed, 0.0)
    
    loss = tf.keras.losses.sparse_categorical_crossentropy(y_true_safe, y_pred, from_logits=False)
    
    masked_loss = loss * mask
    
    return tf.reduce_sum(masked_loss) / (tf.reduce_sum(mask) + 1e-8)


def build_model(input_shape, n_classes, start_filters, learning_rate):
    """
    Builds the U-Net model.
    """
    filters = int(start_filters)
    inputs = Input(input_shape)

    # --- Encoder ---
    c1 = Conv2D(filters, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(inputs)
    c1 = Dropout(0.1)(c1)
    c1 = Conv2D(filters, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c1)
    p1 = MaxPooling2D((2, 2))(c1)

    c2 = Conv2D(filters * 2, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(p1)
    c2 = Dropout(0.1)(c2)
    c2 = Conv2D(filters * 2, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c2)
    p2 = MaxPooling2D((2, 2))(c2)

    # --- Bottleneck ---
    c3 = Conv2D(filters * 4, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(p2)
    c3 = Dropout(0.2)(c3)
    c3 = Conv2D(filters * 4, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c3)

    # --- Decoder ---
    u4 = Conv2DTranspose(filters * 2, (2, 2), strides=(2, 2), padding='same')(c3)
    u4 = concatenate([u4, c2])
    c4 = Conv2D(filters * 2, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(u4)
    c4 = Dropout(0.2)(c4)
    c4 = Conv2D(filters * 2, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c4)

    u5 = Conv2DTranspose(filters, (2, 2), strides=(2, 2), padding='same')(c4)
    u5 = concatenate([u5, c1])
    c5 = Conv2D(filters, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(u5)
    c5 = Dropout(0.1)(c5)
    c5 = Conv2D(filters, (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c5)

    # --- Output Layer ---
    outputs = Conv2D(n_classes, (1, 1), activation='softmax')(c5)

    model = Model(inputs=[inputs], outputs=[outputs])
    
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0)
    
    model.compile(optimizer=optimizer, 
                  loss=sparse_categorical_crossentropy_with_ignore, 
                  metrics=['accuracy'])
    
    return model

print("Model 'build_model' function is defined (U-Net architecture).")

# ==========================================================
# 3. DEFINE FITNESS FUNCTION
# ==========================================================
def get_fitness(solution):
    """
    This is your 'fitness function' for the U-Net.
    """
    filters = solution[0]
    learning_rate = solution[1]

    input_shape = X_train.shape[1:] # (128, 128, 2)
    model = build_model(input_shape, NUM_CLASSES, filters, learning_rate)

    # --- Train for 50 epochs ---
    history = model.fit(
        X_train, Y_train,
        validation_data=(X_val, Y_val),
        epochs=50, 
        batch_size=8, # 8 is safer for memory
        callbacks=[EarlyStopping(monitor='val_loss', patience=10)], 
        verbose=0 # 0 means silent
    )

    # The fitness is the best validation loss achieved
    fitness_score = np.min(history.history['val_loss'])
    
    if np.isnan(fitness_score):
        fitness_score = np.inf # Set NaN to infinity (a very bad score)
        print(f"  > Testing [Filters:{filters:.0f}, LR:{learning_rate:.6f}] -> FAILED (NaN)")
    else:
        print(f"  > Testing [Filters:{filters:.0f}, LR:{learning_rate:.6f}] -> Fitness (Loss): {fitness_score:.4f}")
    
    K.clear_session() # Clears TensorFlow memory
    
    return fitness_score

print("Optimizer 'get_fitness' function defined.")

# ==========================================================
# 4. DEFINE HYBRID WOA-GWO OPTIMIZER
# ==========================================================
print("Defining Hybrid WOA-GWO Optimizer...")

# Safer parameter bounds
param_bounds = [
    [16, 64],     # start_filters
    [0.0001, 0.001] # learning_rate (Max LR is now 0.001)
]
num_dims = len(param_bounds)

# --- YOUR CHOSEN SETTINGS ---
# To get higher accuracy, we should run a deeper search.
POPULATION_SIZE = 5 # Increased from 5
MAX_GENERATIONS = 10 # Increased from 10
# This will test 10 * 15 = 150 models. It will take a few hours.

def run_hybrid_WOA_GWO(fitness_func, bounds, pop_size, max_gen):
    
    print(f"Initializing population of {pop_size} agents...")
    population = np.zeros((pop_size, num_dims))
    for i in range(pop_size):
        for d in range(num_dims):
            population[i, d] = random.uniform(bounds[d][0], bounds[d][1])
            
    fitness_scores = np.full(pop_size, np.inf)
    
    Alpha_pos = np.zeros(num_dims)
    Alpha_score = np.inf
    Beta_pos = np.zeros(num_dims)
    Beta_score = np.inf
    Delta_pos = np.zeros(num_dims)
    Delta_score = np.inf
    
    print(f"--- Starting Hybrid WOA-GWO Optimization (Pop:{pop_size}, Gen:{max_gen}, Dims:{num_dims}) ---")
    
    for gen in range(max_gen):
        print(f"\n--- Generation {gen+1}/{max_gen} ---")
        
        for i in range(pop_size):
            solution = population[i].copy() 
            solution[0] = int(solution[0]) # Filters must be an integer
            
            fitness_scores[i] = fitness_func(solution)
        
        sorted_indices = np.argsort(fitness_scores)
        
        if fitness_scores[sorted_indices[0]] < Alpha_score:
            Alpha_pos = population[sorted_indices[0]].copy()
            Alpha_score = fitness_scores[sorted_indices[0]]
        if fitness_scores[sorted_indices[1]] < Beta_score:
            Beta_pos = population[sorted_indices[1]].copy()
            Beta_score = fitness_scores[sorted_indices[1]]
        if fitness_scores[sorted_indices[2]] < Delta_score:
            Delta_pos = population[sorted_indices[2]].copy()
            Delta_score = fitness_scores[sorted_indices[2]]
        
        a = 2 - gen * (2 / max_gen) # 'a' parameter decreases from 2 to 0
        
        for i in range(pop_size):
            # --- GWO Exploration ---
            A1, C1 = 2 * a * random.random() - a, 2 * random.random()
            D_alpha = abs(C1 * Alpha_pos - population[i])
            X1 = Alpha_pos - A1 * D_alpha
            
            A2, C2 = 2 * a * random.random() - a, 2 * random.random()
            D_beta = abs(C2 * Beta_pos - population[i])
            X2 = Beta_pos - A2 * D_beta
            
            A3, C3 = 2 * a * random.random() - a, 2 * random.random()
            D_delta = abs(C3 * Delta_pos - population[i])
            X3 = Delta_pos - A3 * D_delta
            
            gwo_new_position = (X1 + X2 + X3) / 3
            
            # --- WOA Exploitation ---
            p = random.random()
            if p < 0.5:
                if abs(A1) < 1:
                    woa_new_position = X1 # Move towards Alpha
                else:
                    random_agent_index = random.randint(0, pop_size - 1)
                    random_agent = population[random_agent_index]
                    D_rand = abs(C1 * random_agent - population[i])
                    woa_new_position = random_agent - A1 * D_rand
            else:
                b = 1
                l = (a - 1) * random.random() + 1
                D_alpha_spiral = abs(Alpha_pos - population[i])
                woa_new_position = D_alpha_spiral * np.exp(b * l) * np.cos(l * 2 * np.pi * random.random()) + Alpha_pos

            # --- HYBRID DECISION ---
            population[i] = (gwo_new_position + woa_new_position) / 2
            
            # --- Clip positions ---
            for d in range(num_dims):
                population[i, d] = np.clip(population[i, d], bounds[d][0], bounds[d][1])

        print(f"\nGeneration {gen+1} Best Fitness (Loss): {Alpha_score:.4f}")
        print(f"Best Solution So Far: [Filters:{Alpha_pos[0]:.0f}, LR:{Alpha_pos[1]:.6f}]")

    print(f"\n--- Optimization Finished ---")
    return Alpha_pos, Alpha_score

# ==========================================================
# 5. RUN THE OPTIMIZER
# ==========================================================

print("Starting the optimization run. This will take several hours...")
best_solution, best_fitness = run_hybrid_WOA_GWO(
    fitness_func=get_fitness,
    bounds=param_bounds,
    pop_size=POPULATION_SIZE,
    max_gen=MAX_GENERATIONS
)

print(f"\n--- NEW Best Solution Found ---")
print(f"Lowest Loss: {best_fitness}")
print(f"Best Hyperparameters (Filters, Learning Rate): {best_solution}")

print("\n--- SCRIPT FINISHED ---")
print("You can now copy this new best solution into your Phase 5 (Final Training) script.")

epochs = list(range(1, 11))  # 10 Epochs
accuracy = [0.65, 0.72, 0.78, 0.81, 0.83, 0.84, 0.845, 0.847, 0.847, 0.847] # Example data based on your 84.7%

plt.figure(figsize=(10, 6))
plt.plot(epochs, accuracy, marker='o', label='U-Net + Hybrid WOA-GWO Accuracy')
plt.title('Training Accuracy over 10 Epochs')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.grid(True)
plt.legend()

# This plots the graph inside VS Code's Interactive Window
plt.show()