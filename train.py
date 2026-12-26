"""Train on KDDTrain+, evaluate on KDDTest+. Run: python train.py"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from ids import SEED, AnomalyDetectors, hybrid_predict, load, make_preprocessor

ROOT = Path(__file__).parent
OUT = ROOT / "results"


def main():
    OUT.mkdir(exist_ok=True)
    X_train_raw, train_label = load(ROOT / "data/KDDTrain+.txt")
    X_test_raw, test_label = load(ROOT / "data/KDDTest+.txt")
    y_train = (train_label != "normal").astype(int).to_numpy()
    y_test = (test_label != "normal").astype(int).to_numpy()
    unseen = (~test_label.isin(set(train_label))).to_numpy()

    # validation split is used only to set the anomaly thresholds
    X_fit_raw, X_val_raw, y_fit, y_val = train_test_split(
        X_train_raw, y_train, test_size=0.2, stratify=y_train, random_state=SEED)
    pre = make_preprocessor().fit(X_fit_raw)
    X_fit, X_val, X_test = (pre.transform(d) for d in (X_fit_raw, X_val_raw, X_test_raw))
    X_bal, y_bal = SMOTE(random_state=SEED).fit_resample(X_fit, y_fit)

    # SVM training cost grows steeply with rows, so it uses a 20,000-row sample
    idx = np.random.default_rng(SEED).choice(len(X_bal), 20000, replace=False)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
        "SVM": SVC(),
        "Gradient Boosting": HistGradientBoostingClassifier(random_state=SEED),
    }
    preds, scores, seconds = {}, {}, {}
    for name, model in models.items():
        print("Training", name, flush=True)
        start = time.time()
        if name == "SVM":
            model.fit(X_bal[idx], y_bal[idx])
            scores[name] = model.decision_function(X_test)
            preds[name] = (scores[name] > 0).astype(int)
        else:
            model.fit(X_bal, y_bal)
            scores[name] = model.predict_proba(X_test)[:, 1]
            preds[name] = (scores[name] >= 0.5).astype(int)
        seconds[name] = time.time() - start

    print("Training anomaly detectors", flush=True)
    anomaly = AnomalyDetectors().fit(X_fit[y_fit == 0], X_val[y_val == 0])
    preds.update(anomaly.predict(X_test))
    scores.update(anomaly.scores(X_test))
    preds["Hybrid (RF + Autoencoder)"] = hybrid_predict(models["Random Forest"], anomaly, X_test)

    rows = []
    for name, p in preds.items():
        tn, fp, fn, tp = confusion_matrix(y_test, p).ravel()
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, p),
            "Precision": precision_score(y_test, p),
            "Recall": recall_score(y_test, p),
            "F1": f1_score(y_test, p),
            "ROC AUC": roc_auc_score(y_test, scores[name]) if name in scores else None,
            "False positive rate": fp / (fp + tn),
            "Unseen attack recall": p[unseen].mean(),
            "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        })
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "metrics.csv", index=False)

    # same models on a random split of the training file, to show how optimistic that is
    split = {n: accuracy_score(y_val, m.predict(X_val)) for n, m in models.items()}
    info = {"train_rows": len(X_train_raw), "test_rows": len(X_test_raw),
            "unseen_attack_rows": int(unseen.sum()), "random_split_accuracy": split,
            "train_seconds": seconds}
    (OUT / "info.json").write_text(json.dumps(info, indent=2))
    joblib.dump({"pre": pre, "rf": models["Random Forest"], "anomaly": anomaly},
                OUT / "hybrid.joblib", compress=3)
    print(table.iloc[:, :8].round(3).to_string(index=False))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
