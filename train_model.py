import os
import csv
import pandas as pd
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

# -------------------------------
# 1️⃣ Age group mapping
# -------------------------------
age_mapping = {
    "15-17":  16,
    "18-20": 19,
    "21-30": 25,
    "31-40": 35,
    "41-50": 45,
    "51-60": 55
}

# -------------------------------
# 2️⃣ Create CSV (image path + label)
# -------------------------------
def create_csv(folder_path, csv_name):
    with open(csv_name, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "age"])
        for folder in os.listdir(folder_path):
            subfolder = os.path.join(folder_path, folder)
            if os.path.isdir(subfolder):
                for img_name in os.listdir(subfolder):
                    img_path = os.path.join(subfolder, img_name)
                    writer.writerow([img_path, age_mapping[folder]])

# ✅ Update your dataset paths here
train_dir = r"C:\Users\USER\OneDrive\Documents\Age Detaction\data\train"
val_dir = r"C:\Users\USER\OneDrive\Documents\Age Detaction\data\val"

create_csv(train_dir, "train_labels.csv")
create_csv(val_dir, "val_labels.csv")

# -------------------------------
# 3️⃣ Load & preprocess images
# -------------------------------
def load_image(path, label):
    path = path.numpy().decode("utf-8")
    img = cv2.imread(path)
    img = cv2.resize(img, (128,128))
    img = img.astype("float32") / 255.0
    label = np.float32(label)
    return img, label

def tf_load_image(path, label):
    img, label = tf.py_function(load_image, [path, label], [tf.float32, tf.float32])
    img.set_shape((128,128,3))
    label.set_shape(())
    return img, label

# -------------------------------
# 4️⃣ Create datasets
# -------------------------------
df_train = pd.read_csv("train_labels.csv")
df_val = pd.read_csv("val_labels.csv")

train_paths = df_train["image_path"].values
train_labels = df_train["age"].values.astype(np.float32)
val_paths = df_val["image_path"].values
val_labels = df_val["age"].values.astype(np.float32)

train_ds = tf.data.Dataset.from_tensor_slices((train_paths, train_labels))
train_ds = train_ds.map(tf_load_image).shuffle(500).batch(32).prefetch(tf.data.AUTOTUNE)

val_ds = tf.data.Dataset.from_tensor_slices((val_paths, val_labels))
val_ds = val_ds.map(tf_load_image).batch(32).prefetch(tf.data.AUTOTUNE)

# -------------------------------
# 5️⃣ Define CNN model
# -------------------------------
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(128,128,3)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(1)  # regression output (age)
])

model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mae'])

# -------------------------------
# 6️⃣ Train model
# -------------------------------
history = model.fit(train_ds, validation_data=val_ds, epochs=25)

# -------------------------------
# 7️⃣ Save model
# -------------------------------
model.save("age_group_model.h5")
print("✅ Model training complete and saved as age_group_model.h5")
