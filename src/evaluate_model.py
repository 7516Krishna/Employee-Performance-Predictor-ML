import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from src.config import METRICS_PATH, IMAGE_PATH

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    # Save metrics
    with open(METRICS_PATH, "w") as f:
        f.write(f"Accuracy: {acc}\n\n")
        f.write(report)

    # Confusion matrix plot
    plt.figure()
    sns.heatmap(cm, annot=True, fmt="d")
    plt.title("Confusion Matrix")
    plt.savefig(f"{IMAGE_PATH}/confusion_matrix.png")
    plt.close()

    # ✅ FEATURE IMPORTANCE (FIXED PROPERLY)
    feature_importance = pd.DataFrame({
        "Feature": X_test.columns,
        "Importance": model.feature_importances_
    }).sort_values(by="Importance", ascending=False)

    feature_importance.to_csv("outputs/feature_importance.csv", index=False)

    # Plot feature importance
    plt.figure()
    plt.barh(feature_importance["Feature"], feature_importance["Importance"])
    plt.gca().invert_yaxis()
    plt.title("Feature Importance")
    plt.savefig(f"{IMAGE_PATH}/feature_importance.png")
    plt.close()

    return acc