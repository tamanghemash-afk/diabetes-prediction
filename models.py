from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from config import random_state as SEED
from data import CleanFeatures


def pipeline(model, scale=False):
    # Learned preprocessing stays inside CV so validation folds cannot influence it.
    return Pipeline([
        ("clean", CleanFeatures()),
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler() if scale else "passthrough"),
        ("model", model),
    ])


def candidates():
    return {
        "Logistic Regression": (
            pipeline(LogisticRegression(max_iter=2000, random_state=SEED), True),
            {"model__C": [0.1, 1.0, 10.0], "model__class_weight": [None, "balanced"]},
        ),
        "Random Forest": (
            pipeline(RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1)),
            {"model__max_depth": [4, 8], "model__min_samples_leaf": [2, 5],
             "model__class_weight": [None, "balanced"]},
        ),
        "SVM": (
            pipeline(SVC(probability=True, random_state=SEED), True),
            {"model__C": [0.1, 1.0, 10.0], "model__class_weight": [None, "balanced"]},
        ),
        "KNN": (
            pipeline(KNeighborsClassifier(), True),
            {"model__n_neighbors": [11, 21], "model__weights": ["uniform", "distance"]},
        ),
        "XGBoost": (
            pipeline(XGBClassifier(n_estimators=200, eval_metric="logloss",
                                   random_state=SEED, n_jobs=1, tree_method="hist")),
            {"model__max_depth": [2, 4], "model__learning_rate": [0.03, 0.1],
             "model__scale_pos_weight": [1, 2]},
        ),
    }
