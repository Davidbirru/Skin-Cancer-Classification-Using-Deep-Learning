import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input as mobilenet_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess
import matplotlib.pyplot as plt
import os
import matplotlib
matplotlib.use('Agg')

# SETTINGS
IMG_SIZE = 224
BATCH_SIZE = 32
DATA_DIR = "processed_dataset_color/train"

# NEW FOLDER
os.makedirs("model_comparison", exist_ok=True)

# LOAD MODELS
def load_model(name, path):
    if not os.path.exists(path):
        print(f"{name} model not found: {path}")
        return None
    model = tf.keras.models.load_model(path, compile=False)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    print(f"Loaded {name}")
    return model

models = {
    "CNN": load_model("CNN", "cnn_model.keras"),
    "ResNet": load_model("ResNet", "resnet_model.keras"),
    "MobileNet": load_model("MobileNet", "mobilenet_model.keras"),
    "EfficientNet": load_model("EfficientNet", "efficientnet_model.keras")
}

models = {k: v for k, v in models.items() if v is not None}

# DATA GENERATORS

# CNN
cnn_gen = ImageDataGenerator(rescale=1./255, validation_split=0.2)
cnn_val = cnn_gen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    subset='validation',
    class_mode='binary',
    shuffle=False
)

# ResNet (FIXED)
resnet_gen = ImageDataGenerator(rescale=1./255, validation_split=0.2)
resnet_val = resnet_gen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    subset='validation',
    class_mode='binary',
    shuffle=False
)

# MobileNet
mobilenet_gen = ImageDataGenerator(preprocessing_function=mobilenet_preprocess, validation_split=0.2)
mobilenet_val = mobilenet_gen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    subset='validation',
    class_mode='binary',
    shuffle=False
)

# EfficientNet
efficientnet_gen = ImageDataGenerator(preprocessing_function=efficientnet_preprocess, validation_split=0.2)
efficientnet_val = efficientnet_gen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    subset='validation',
    class_mode='binary',
    shuffle=False
)

# EVALUATION
results = {}

for name, model in models.items():
    print(f"\n Evaluating {name}...")

    if name == "CNN":
        data = cnn_val
    elif name == "ResNet":
        data = resnet_val
    elif name == "MobileNet":
        data = mobilenet_val
    else:
        data = efficientnet_val

    data.reset()
    loss, acc = model.evaluate(data, verbose=1)

    print(f" {name} Accuracy: {acc:.4f}")
    results[name] = acc

# BEST MODEL
if results:
    best = max(results, key=results.get)
    print(f"\n BEST MODEL: {best} ({results[best]:.4f})")

# PLOT
if results:
    names = list(results.keys())
    accs = list(results.values())

    plt.figure(figsize=(8,5))
    plt.bar(names, accs)

    for i, v in enumerate(accs):
        plt.text(i, v + 0.01, f"{v:.2f}", ha='center')

    plt.title("Model Comparison")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)

    #  SAVE IN NEW FOLDER
    plt.savefig("model_comparison/model_comparison.png")
    plt.close()

print("\n FINAL COMPARISON COMPLETED!")