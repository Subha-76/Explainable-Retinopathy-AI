
import tensorflow as tf
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
from data_loader import test_ds

models = [
    "dr_best_model.keras",
    "dr_classification_model.keras",
    "dr_final_model.keras",
    "dr_finetuned_best.keras",
    "dr_finetuned_final.keras"
]

y_true = np.concatenate([
    labels.numpy() for images, labels in test_ds
])

for model_name in models:
    print("\nEvaluating:", model_name)

    model = tf.keras.models.load_model(
        "model_backup/" + model_name
    )

    probabilities = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(probabilities, axis=1)

    accuracy = accuracy_score(y_true, y_pred) * 100

    actual = (y_true >= 2).astype(int)
    predicted = (y_pred >= 2).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        actual, predicted, labels=[0, 1]
    ).ravel()

    sensitivity = tp / (tp + fn) * 100
    specificity = tn / (tn + fp) * 100

    print("Accuracy:", round(accuracy, 2), "%")
    print("Sensitivity:", round(sensitivity, 2), "%")
    print("Specificity:", round(specificity, 2), "%")
