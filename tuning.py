from sklearn.model_selection import GridSearchCV, StratifiedKFold

from config import random_state


def tune_model(model, parameters, X_train, y_train):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    search = GridSearchCV(
        model, parameters, cv=cv, n_jobs=2, error_score="raise",
        scoring={"roc_auc": "roc_auc", "recall": "recall", "precision": "precision", "f1": "f1"},
        refit="roc_auc",
    )
    search.fit(X_train, y_train)
    return search
