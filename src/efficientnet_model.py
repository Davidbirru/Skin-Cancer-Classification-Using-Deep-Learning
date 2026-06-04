import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import os

from sklearn.metrics import classification_report, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc, precision_recall_curve
import seaborn as sns
import numpy as np
from sklearn.utils.class_weight import compute_class_weight

# CREATE RESULTS FOLDER
os.makedirs("results_efficientnet", exist_ok=True)

# PARAMETERS
IMG_SIZE = 224
BATCH_SIZE = 32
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

# MODEL (PRETRAINED)
base_model = EfficientNetB0(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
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

# COMPILE
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0003),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# CALLBACKS
callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)
]

# TRAIN (FULL DATASET)
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

# SAVE MODEL
model.save("efficientnet_model.keras")

# FINAL TRAINING RESULTS
print("\nFINAL EFFICIENTNET RESULTS ")
print(f"Train Accuracy: {history.history['accuracy'][-1]:.4f}")
print(f"Validation Accuracy: {history.history['val_accuracy'][-1]:.4f}")
print(f"Train Loss: {history.history['loss'][-1]:.4f}")
print(f"Validation Loss: {history.history['val_loss'][-1]:.4f}")

# EVALUATION
val_data.reset()

y_true = val_data.classes
y_pred_prob = model.predict(val_data)
y_pred = (y_pred_prob > 0.5).astype(int).ravel()

# METRICS
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)
accuracy = np.mean(y_true == y_pred)

print("\n EFFICIENTNET PERFORMANCE ")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score:  {f1:.4f}")

print("\nFull Classification Report:\n")
print(classification_report(y_true, y_pred))

# CONFUSION MATRIX
cm = confusion_matrix(y_true, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("EfficientNet Confusion Matrix")
plt.savefig("results_efficientnet/confusion_matrix.png")
plt.close()

# ROC CURVE
fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0,1],[0,1],'--')
plt.legend()
plt.title("EfficientNet ROC Curve")
plt.savefig("results_efficientnet/roc_curve.png")
plt.close()

print(f"\nROC AUC Score: {roc_auc:.4f}")

# PRECISION-RECALL CURVE
precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_pred_prob)

plt.figure()
plt.plot(recall_curve, precision_curve)
plt.title("EfficientNet Precision-Recall Curve")
plt.savefig("results_efficientnet/pr_curve.png")
plt.close()

# ACCURACY PLOT
plt.figure()
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title('EfficientNet Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend(['Train', 'Validation'])
plt.savefig("results_efficientnet/accuracy.png")
plt.close()

# LOSS PLOT
plt.figure()
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('EfficientNet Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend(['Train', 'Validation'])
plt.savefig("results_efficientnet/loss.png")
plt.close()

print("\n EfficientNet training + evaluation completed successfully!")