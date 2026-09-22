import pandas as pd

from models import candidates
from tuning import tune_model


def train_and_compare(X_train, y_train):
    results, fitted = [], {}
    for name, (model, parameters) in candidates().items():
        print(f"Training {name} ...", flush=True)
        search = tune_model(model, parameters, X_train, y_train)
        index = search.best_index_
        results.append({
            "Model": name,
            **{f"CV {metric}": float(search.cv_results_[f"mean_test_{metric}"][index])
               for metric in ["roc_auc", "recall", "precision", "f1"]},
            "Parameters": search.best_params_,
        })
        fitted[name] = search.best_estimator_
    results = pd.DataFrame(results).sort_values("CV roc_auc", ascending=False).reset_index(drop=True)
    print(results.to_string(index=False))
    # Choose using training CV, never the final test scores.
    name = results.iloc[0]["Model"]
    return name, fitted[name], results
