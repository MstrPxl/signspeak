import os
import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# === Paths ===
BASE_DIR = "arsl_model/data"
DATA_PATH = os.path.join(BASE_DIR, "arsl_landmarks_all_letters.npz")
MODELS_DIR = "arsl_model/models"
os.makedirs(MODELS_DIR, exist_ok=True)

# === Load dataset ===
data = np.load(DATA_PATH, allow_pickle=True)
X = data["X"]   # (N, 63)
y = data["y"]   # (N,)
label_names_ar = data["label_names_ar"]
label_names_ascii = data["label_names_ascii"]

num_classes = len(label_names_ar)
print("Dataset loaded.")
print("X shape:", X.shape)
print("y shape:", y.shape)
print("Classes (Arabic):", label_names_ar)

# === Train/Validation split ===
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# === Define lightweight MLP ===
model = keras.Sequential([
    layers.Input(shape=(63,)),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# === Train ===
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=20,
    batch_size=32,
    verbose=1
)

# === Evaluation ===
val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
print(f"Validation accuracy: {val_acc:.3f}")

# === Save Keras model ===
model_path = os.path.join(MODELS_DIR, "arsl_all_letters.h5")
model.save(model_path)
print("Saved Keras model to:", model_path)

# === Save label map (Arabic) ===
label_map_path = os.path.join(MODELS_DIR, "label_map_all_letters.txt")
with open(label_map_path, "w", encoding="utf-8") as f:
    for lbl in label_names_ar:
        f.write(lbl + "\n")
print("Saved label map to:", label_map_path)
