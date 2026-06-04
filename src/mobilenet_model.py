import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV3Small
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import os

from sklearn.metrics import classification_report, precision_score, recall_score, f1_score
import numpy as np
from sklearn.utils.class_weight import compute_class_weight

# CREATE RESULTS FOLDER
os.makedirs("results_mobilenet", exist_ok=True)

# PARAMETERS
IMG_SIZE = 224
BATCH_SIZE = 32   # keep consistent with CNN & ResNet
EPOCHS = 10

DATA_DIR = "processed_dataset_color/train"

# DATA GENERATOR
datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2
)

train_data = datagen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='training'
)

val_data = datagen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation',
    shuffle=False
)

# CLASS WEIGHTS
labels = train_data.classes
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(labels),
    y=labels
)
class_weights = dict(enumerate(class_weights))
print("Class Weights:", class_weights)

# MODEL
base_model = MobileNetV3Small(
    weights='imagenet',
    include_top=False,
    input_shape=(224,224,3)
)

# Fine-tuning (last layers trainable)
for layer in base_model.layers[:-20]:
    layer.trainable = False

for layer in base_model.layers[-20:]:
    layer.trainable = True

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.BatchNormalization(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0003),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# CALLBACKS
callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)
]

# TRAIN (NO steps_per_epoch ❌)
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

# SAVE MODEL
model.save("mobilenet_model.keras")

# FINAL TRAINING RESULTS
print("\n FINAL MOBILENET RESULTS ")
print(f"Train Accuracy: {history.history['accuracy'][-1]:.4f}")
print(f"Validation Accuracy: {history.history['val_accuracy'][-1]:.4f}")

# PERFORMANCE METRICS
val_data.reset()

y_true = val_data.classes
y_pred_prob = model.predict(val_data)
y_pred = (y_pred_prob > 0.5).astype(int).ravel()

precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)

print("\n MOBILENET PERFORMANCE ")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score:  {f1:.4f}")

print("\nFull Classification Report:\n")
print(classification_report(y_true, y_pred))

# ACCURACY PLOT
plt.figure()
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title('MobileNet Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend(['Train', 'Validation'])
plt.savefig("results_mobilenet/accuracy.png")
plt.close()

# LOSS PLOT
plt.figure()
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('MobileNet Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend(['Train', 'Validation'])
plt.savefig("results_mobilenet/loss.png")
plt.close()
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve
import seaborn as sns

# CONFUSION MATRIX
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['Benign (0)', 'Malignant (1)'],
    yticklabels=['Benign (0)', 'Malignant (1)']
)

plt.title("MobileNet Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.tight_layout()
plt.savefig("results_mobilenet/confusion_matrix.png")
plt.close()

# ROC CURVE
fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0,1], [0,1], '--')
plt.legend()
plt.title("MobileNet ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.savefig("results_mobilenet/roc_curve.png")
plt.close()

print(f"ROC AUC: {roc_auc:.4f}")

# PRECISION-RECALL CURVE
precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_pred_prob)

plt.figure()
plt.plot(recall_curve, precision_curve)
plt.title("MobileNet Precision-Recall Curve")
plt.xlabel("Recall")
plt.ylabel("Precision")

plt.savefig("results_mobilenet/pr_curve.png")
plt.close()

print("\n MobileNet training + evaluation completed successfully!")