import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import (
    Input, Conv2D, MaxPooling2D, Dropout, Conv2DTranspose, 
    concatenate, BatchNormalization, Activation, Add, Multiply
)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras import backend as K
import os

# Set TensorFlow to use less verbose logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

print("--- Starting Phase 5 (Upgraded): Attention U-Net + Augmentation ---")

# ==========================================================
# 1. LOAD ALL DATA (TRAIN, VAL, AND TEST)
# ==========================================================
print("Loading preprocessed map data...")

try:
    # Load all 6 files
    X_train_raw = np.load('X_train_maps.npy')
    Y_train_raw = np.load('Y_train_maps.npy')
    X_val_raw = np.load('X_val_maps.npy')
    Y_val_raw = np.load('Y_val_maps.npy')
    X_test_raw = np.load('X_test_maps.npy')
    Y_test_raw = np.load('Y_test_maps.npy')

    # Normalize X (Input) Data using training stats
    X_min = X_train_raw.min()
    X_max = X_train_raw.max()
    
    X_train = (X_train_raw - X_min) / (X_max - X_min)
    X_val = (X_val_raw - X_min) / (X_max - X_min)
    X_test = (X_test_raw - X_min) / (X_max - X_min)
    
    # Transpose X data for TensorFlow (N, C, H, W) -> (N, H, W, C)
    X_train = np.transpose(X_train, (0, 2, 3, 1))
    X_val = np.transpose(X_val, (0, 2, 3, 1))
    X_test = np.transpose(X_test, (0, 2, 3, 1))
    
    NUM_CLASSES = 4 # (0=Severe, 1=Moderate, 2=Mild, 3=No Drought)

    # Process Y Data (Cast, and Expand)
    def process_y_data(y_raw):
        y_int = y_raw.astype(np.int32)
        y_final = np.expand_dims(y_int, axis=-1)
        return y_final
        
    Y_train = process_y_data(Y_train_raw)
    Y_val = process_y_data(Y_val_raw)
    Y_test = process_y_data(Y_test_raw)

    print("All data loaded and prepared successfully.")

except Exception as e:
    print(f"\n--- ERROR ---")
    print(f"Error loading .npy files: {e}")
    print("Please make sure you uploaded all 6 files (train, val, AND test).")
    exit()

# ==========================================================
# 2. DEFINE CUSTOM LOSS AND METRIC
# (These are the "safe" functions that ignore 255)
# ==========================================================

def sparse_categorical_crossentropy_with_ignore(y_true, y_pred):
    ignore_label = 255
    y_true_squeezed = tf.squeeze(y_true, axis=-1)
    mask = tf.cast(tf.not_equal(y_true_squeezed, ignore_label), dtype=tf.float32)
    y_true_safe = tf.where(mask > 0.0, y_true_squeezed, 0)
    loss = tf.keras.losses.sparse_categorical_crossentropy(y_true_safe, y_pred, from_logits=False)
    masked_loss = loss * mask
    return tf.reduce_sum(masked_loss) / (tf.reduce_sum(mask) + 1e-8)

def masked_sparse_categorical_accuracy(y_true, y_pred):
    ignore_label = 255
    y_true_squeezed = tf.squeeze(y_true, axis=-1)
    mask = tf.cast(tf.not_equal(y_true_squeezed, ignore_label), dtype=tf.float32)
    y_pred_labels = tf.cast(tf.argmax(y_pred, axis=-1), dtype=tf.int32)
    y_true_safe = tf.where(mask > 0.0, y_true_squeezed, 0)
    correct_pixels = tf.cast(tf.equal(y_true_safe, y_pred_labels), dtype=tf.float32)
    masked_correct_pixels = correct_pixels * mask
    accuracy = tf.reduce_sum(masked_correct_pixels) / (tf.reduce_sum(mask) + 1e-8)
    return accuracy

print("Custom loss and accuracy functions defined.")

# ==========================================================
# 3. --- NEW: DATA AUGMENTATION ---
# ==========================================================
# This will randomly flip and rotate images to create more data.
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.25), # Randomly rotate by up to 25%
], name="data_augmentation")

print("Data augmentation layers defined.")

# ==========================================================
# 4. --- NEW: ATTENTION U-NET MODEL ---
# ==========================================================

def conv_block(inputs, num_filters):
    """A standard U-Net convolution block"""
    x = Conv2D(num_filters, 3, padding="same")(inputs)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    
    x = Conv2D(num_filters, 3, padding="same")(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    return x

def attention_block(g, x, num_filters):
    """ The "Attention Gate" block. """
    Wg = Conv2D(num_filters, 1, padding="same")(g)
    Wg = BatchNormalization()(Wg)
    
    Wx = Conv2D(num_filters, 1, padding="same")(x)
    Wx = BatchNormalization()(Wx)
    
    A = Add()([Wg, Wx])
    A = Activation("relu")(A)
    
    A = Conv2D(1, 1, padding="same")(A)
    A = Activation("sigmoid")(A) # This creates the 0-to-1 attention map
    
    return Multiply()([x, A]) # Multiply attention map with encoder feature

def build_attention_unet(input_shape, n_classes, start_filters, learning_rate):
    filters = int(start_filters)
    inputs = Input(input_shape)
    
    # --- Data Augmentation ---
    augmented_inputs = data_augmentation(inputs)
    
    # --- Encoder ---
    c1 = conv_block(augmented_inputs, filters)
    p1 = MaxPooling2D((2, 2))(c1)
    
    c2 = conv_block(p1, filters * 2)
    p2 = MaxPooling2D((2, 2))(c2)
    
    c3 = conv_block(p2, filters * 4)
    p3 = MaxPooling2D((2, 2))(c3)
    
    c4 = conv_block(p3, filters * 8)
    p4 = MaxPooling2D((2, 2))(c4)
    
    # --- Bottleneck ---
    bn = conv_block(p4, filters * 16)
    
    # --- Decoder with Attention Gates ---
    g4 = Conv2DTranspose(filters * 8, (2, 2), strides=(2, 2), padding="same")(bn)
    a4 = attention_block(g=g4, x=c4, num_filters=filters * 8)
    u4 = concatenate([g4, a4])
    c5 = conv_block(u4, filters * 8)
    
    g3 = Conv2DTranspose(filters * 4, (2, 2), strides=(2, 2), padding="same")(c5)
    a3 = attention_block(g=g3, x=c3, num_filters=filters * 4)
    u3 = concatenate([g3, a3])
    c6 = conv_block(u3, filters * 4)
    
    g2 = Conv2DTranspose(filters * 2, (2, 2), strides=(2, 2), padding="same")(c6)
    a2 = attention_block(g=g2, x=c2, num_filters=filters * 2)
    u2 = concatenate([g2, a2])
    c7 = conv_block(u2, filters * 2)
    
    g1 = Conv2DTranspose(filters, (2, 2), strides=(2, 2), padding="same")(c7)
    a1 = attention_block(g=g1, x=c1, num_filters=filters)
    u1 = concatenate([g1, a1])
    c8 = conv_block(u1, filters)
    
    # --- Output Layer ---
    outputs = Conv2D(n_classes, (1, 1), activation='softmax')(c8)
    
    model = Model(inputs=[inputs], outputs=[outputs])
    
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0)
    
    model.compile(optimizer=optimizer, 
                  loss=sparse_categorical_crossentropy_with_ignore, 
                  metrics=[masked_sparse_categorical_accuracy])
    
    return model

print("Attention U-Net model 'build_attention_unet' function is defined.")

# ==========================================================
# 5. SET FINAL HYPERPARAMETERS
# ==========================================================
# These are the winning numbers from your optimizer script!
FINAL_FILTERS = 49
FINAL_LR = 0.000788

FINAL_EPOCHS = 200  # Max epochs (EarlyStopping will stop it)
BATCH_SIZE = 8
PATIENCE = 30     # Increased patience for a bigger model
MODEL_SAVE_PATH = 'best_attention_unet_model.keras' # The file you will download

print(f"--- Final Hyperparameters ---")
print(f"Start Filters: {FINAL_FILTERS}")
print(f"Learning Rate: {FINAL_LR}")
print(f"Model Path: {MODEL_SAVE_PATH}")

# ==========================================================
# 6. TRAIN THE FINAL MODEL
# ==========================================================
print("\nBuilding final Attention U-Net model...")
input_shape = X_train.shape[1:]
model = build_attention_unet(input_shape, NUM_CLASSES, FINAL_FILTERS, FINAL_LR)
# model.summary() # You can uncomment this to see the full model

# Callbacks
early_stopping = EarlyStopping(monitor='val_loss', patience=PATIENCE, verbose=1)
model_checkpoint = ModelCheckpoint(filepath=MODEL_SAVE_PATH, 
                                     monitor='val_loss', 
                                     save_best_only=True, 
                                     verbose=1)

print("--- Starting Final Training (This may take 30-60 minutes) ---")
history = model.fit(
    X_train, Y_train,
    validation_data=(X_val, Y_val),
    epochs=FINAL_EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stopping, model_checkpoint],
    verbose=1
)

print("\n--- Training Finished ---")

# ==========================================================
# 7. EVALUATE THE BEST MODEL ON THE TEST SET
# ==========================================================
print(f"\nLoading best model from: {MODEL_SAVE_PATH}")

try:
    # Load the best model saved by ModelCheckpoint
    best_model = load_model(
        MODEL_SAVE_PATH,
        custom_objects={
            'sparse_categorical_crossentropy_with_ignore': sparse_categorical_crossentropy_with_ignore,
            'masked_sparse_categorical_accuracy': masked_sparse_categorical_accuracy
        }
    )
    
    print("--- Evaluating model on the independent TEST set ---")
    # This is the "final exam" for your model
    results = best_model.evaluate(X_test, Y_test, batch_size=BATCH_SIZE)

    print("\n--- FINAL PROJECT ACCURACY ---")
    print(f"Test Set Loss:     {results[0]:.6f}")
    print(f"Test Set Accuracy: {results[1]:.6f} (or {results[1]*100:.2f}%)")

except Exception as e:
    print(f"Error loading or evaluating model: {e}")

print("\n--- SCRIPT FINISHED ---")