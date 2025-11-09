import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from sklearn.utils.class_weight import compute_class_weight

# ✅ Define Dataset Path
dataset_path = r"C:/Users/BHOOMIKA SB/Desktop/finalised_major_project/ai_disease_detection/dataset"

if not os.path.exists(dataset_path):
    raise FileNotFoundError(f" Dataset path not found: {dataset_path}")

# ✅ Check Dataset Balance
healthy_dir = os.path.join(dataset_path, "Strawberry___healthy")
diseased_dir = os.path.join(dataset_path, "Strawberry___Leaf_scorch")

healthy_count = len(os.listdir(healthy_dir))
diseased_count = len(os.listdir(diseased_dir))

print(f"🟢 Healthy Images: {healthy_count}")
print(f"🔴 Diseased Images: {diseased_count}")

# ✅ Compute Class Weights (to fix imbalance)
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.array([0, 1]),
    y=[0] * diseased_count + [1] * healthy_count
)
class_weight_dict = {0: class_weights[0], 1: class_weights[1]}
print(f"⚖️ Class Weights: {class_weight_dict}")

# ✅ Image Data Generator (with Augmentation)
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=40,
    width_shift_range=0.3,
    height_shift_range=0.3,
    shear_range=0.3,
    zoom_range=0.3,
    horizontal_flip=True,
    fill_mode="nearest"
)

# ✅ Load Training & Validation Data
train_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(224, 224),
    batch_size=32,
    class_mode="binary",
    subset="training"
)

val_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(224, 224),
    batch_size=32,
    class_mode="binary",
    subset="validation"
)

# ✅ Print Class Indices
print("Class Indices: ", train_data.class_indices)

# ✅ Improved CNN Model
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(224, 224, 3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Conv2D(256, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(512, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')  
])

# ✅ Compile Model
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# ✅ Train Model with Class Weights
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=15,
    class_weight=class_weight_dict
)

# ✅ Evaluate Model
loss, accuracy = model.evaluate(val_data)
print(f"✅ Model Accuracy: {accuracy*100:.2f}%")
print(f"❌ Model Loss: {loss:.4f}")

# ✅ Save Model
model.save("strawberry_disease_model.h5")
print("✅ Model trained and saved as 'strawberry_disease_model.h5'")

# ✅ Test Prediction
def predict_image(image_path, model, threshold=0.8):
    from tensorflow.keras.preprocessing import image

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Test image not found: {image_path}")

    img = image.load_img(image_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    prediction = model.predict(img_array)[0][0]

    print(f"🔍 Prediction Confidence: {prediction:.4f}")

    if prediction > threshold:
        print("✅ The plant is Healthy! 🟢")
    else:
        print("❌ The plant is Diseased! 🔴")

# ✅ Example Usage
test_image_path = r"C:/Users/BHOOMIKA SB/Desktop/finalised_major_project/ai_disease_detection/hl.jpg"
predict_image(test_image_path, model)
