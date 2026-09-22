import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

from config import FEATURES, OUTPUT_DIR
from data import clean_data


def run_eda(training_data):
    OUTPUT_DIR.mkdir(exist_ok=True)
    corr = clean_data(training_data).corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=75, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    ax.set_title("Training-set correlation heatmap")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=150)
    plt.close(fig)
    training_data.Outcome.value_counts().sort_index().plot.bar(title="Training class distribution")
    plt.xlabel("Outcome")
    plt.ylabel("Number of rows")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "outcome_distribution.png", dpi=150)
    plt.close()


def save_evaluation_plots(name, model, X_test, y_test):
    ConfusionMatrixDisplay.from_predictions(y_test, model.predict(X_test), labels=[0, 1], colorbar=False)
    plt.title(f"{name}: test confusion matrix")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close()
    RocCurveDisplay.from_predictions(y_test, model.predict_proba(X_test)[:, 1], name=name)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "roc_curve.png", dpi=150)
    plt.close()
    estimator = model.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
        title = f"{name}: feature importance"
    elif hasattr(estimator, "coef_"):
        values = abs(estimator.coef_[0])
        title = f"{name}: absolute standardized coefficients"
    else:
        return
    plt.figure(figsize=(9, 5))
    plt.barh(FEATURES, values)
    plt.title(title + " (not causation)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_importance.png", dpi=150)
    plt.close()
