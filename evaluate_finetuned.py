
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

from data_loader import val_ds

# Load best fine-tuned model
model = tf.keras.models.load_model(
    "dr_finetuned_best.keras"
)

# Actual labels
y_true = np.concatenate([
    labels.numpy() for images, labels in val_ds
])

# Predictions
predictions = model.predict(val_ds)
y_pred = np.argmax(predictions, axis=1)

# Accuracy
print(
    "\nVALIDATION ACCURACY:",
    round(accuracy_score(y_true, y_pred) * 100, 2),
    "%"
)

# Classification report
print("\nCLASSIFICATION REPORT")

print(classification_report(
    y_true,
    y_pred,
    labels=[0, 1, 2, 3, 4],
    target_names=[
        "No DR",
        "Mild",
        "Moderate",
        "Severe",
        "Proliferative DR"
    ],
    zero_division=0
))

# Confusion matrix
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1, 2, 3, 4]
)

plt.figure(figsize=(8, 6))
plt.imshow(cm, cmap="Blues")
plt.colorbar()

plt.xticks(range(5), range(5))
plt.yticks(range(5), range(5))

plt.xlabel("Predicted Grade")
plt.ylabel("Actual Grade")
plt.title("Fine-tuned Model - Validation Confusion Matrix")

for i in range(5):
    for j in range(5):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.tight_layout()
plt.savefig("finetuned_validation_confusion_matrix.png")
plt.show()

# Referable DR: grades 2, 3 and 4
actual = (y_true >= 2).astype(int)
predicted = (y_pred >= 2).astype(int)

tn, fp, fn, tp = confusion_matrix(
    actual,
    predicted,
    labels=[0, 1]
).ravel()

sensitivity = tp / (tp + fn) if tp + fn else 0
specificity = tn / (tn + fp) if tn + fp else 0

print("\nREFERABLE DR VALIDATION PERFORMANCE")
print("Sensitivity:", round(sensitivity * 100, 2), "%")
print("Specificity:", round(specificity * 100, 2), "%")

print("\nVALIDATION EVALUATION COMPLETED!")
