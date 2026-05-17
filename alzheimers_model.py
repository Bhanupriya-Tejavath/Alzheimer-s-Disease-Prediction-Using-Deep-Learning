import os
import numpy as np
import pydicom
import cv2
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping

# ===============================
# 1️⃣ LOAD DATASET
# ===============================
def load_mixed_images(dataset_path, categories):
    images = []
    labels = []

    print("🧠 Loading medical images (.dcm, .jpg, .jpeg, .png)...")

    for category in categories:
        category_path = os.path.join(dataset_path, category)

        if not os.path.exists(category_path):
            print(f"❌ Folder not found: {category_path}")
            continue

        count = 0

        # 🔥 Use os.walk to handle subfolders automatically
        for root, dirs, files in os.walk(category_path):
            for file in files:
                file_path = os.path.join(root, file)
                ext = os.path.splitext(file)[1].lower()

                try:
                    if ext == ".dcm":
                        ds = pydicom.dcmread(file_path)
                        img = ds.pixel_array
                    elif ext in [".jpg", ".jpeg", ".png"]:
                        img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
                    else:
                        continue

                    img = cv2.resize(img, (128, 128))
                    img = img.astype(np.float32) / 255.0

                    images.append(img)
                    labels.append(category)
                    count += 1

                except Exception as e:
                    print(f"⚠️ Skipping {file_path} | Error: {e}")

        print(f"✅ Loaded {count} images from '{category}'")

    print(f"\n🔍 Total samples loaded: {len(images)}")
    print(f"Unique labels found: {set(labels)}")

    return np.array(images), np.array(labels)


# ===============================
# 2️⃣ DATASET PATH
# ===============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.abspath(
    os.path.join(BASE_DIR, "..", "Alzheimers disease MRI images")
)

print("Dataset path:", DATASET_PATH)
print("Exists:", os.path.exists(DATASET_PATH))

categories = ["AD", "MCI", "NC"]

# ===============================
# 3️⃣ LOAD IMAGES
# ===============================
images, labels = load_mixed_images(DATASET_PATH, categories)

# 🔴 Stop if no images found
if len(images) == 0:
    print("❌ No images loaded. Please check dataset path.")
    exit()

# ===============================
# 4️⃣ ENCODE LABELS
# ===============================
label_encoder = LabelEncoder()
labels_encoded = label_encoder.fit_transform(labels)

images = images.reshape(-1, 128, 128, 1)

# ===============================
# 5️⃣ TRAIN TEST SPLIT
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    images,
    labels_encoded,
    test_size=0.2,
    random_state=42,
    stratify=labels_encoded
)

y_train = to_categorical(y_train, num_classes=3)
y_test = to_categorical(y_test, num_classes=3)

# ===============================
# 6️⃣ CNN MODEL
# ===============================
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 1)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(3, activation='softmax')
])

# ===============================
# 7️⃣ COMPILE & TRAIN
# ===============================
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

early_stop = EarlyStopping(patience=5, restore_best_weights=True)

model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=16,
    validation_split=0.2,
    callbacks=[early_stop]
)

# ===============================
# 8️⃣ EVALUATE
# ===============================
loss, accuracy = model.evaluate(X_test, y_test)
print(f"\n📊 Test Accuracy: {accuracy * 100:.2f}%")

# ===============================
# 9️⃣ SAVE MODEL
# ===============================
model.save("alzheimers_cnn_model.h5")
print("✅ Model saved successfully!")