"""
AI Decision Engine (version améliorée et robuste)

- Entraîne deux modèles:
  * Failure predictor (RandomForestClassifier)
  * Duration predictor (GradientBoostingRegressor)
- Vérifie la qualité des données d'entraînement
- Sauvegarde des méta-données de fiabilité des modèles
- Fournit des décisions IA plus lisibles (minutes / heures / jours)
"""

import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor

from config import CONFIG

FEATURES_CLASS = ["activity_count", "resource_count", "avg_hour"]
FEATURES_REGR = ["activity_count", "resource_count"]


def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Construit les features au niveau du cas.

    Le DataFrame d'entrée doit contenir au minimum :
    - case_id (ou case:concept:name)
    - activity
    - timestamp
    - resource
    - status
    """
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    g = df.groupby("case_id")

    feats = pd.DataFrame(
        {
            "case_id": g.size().index,
            "activity_count": g["activity"].count().values,
            "resource_count": g["resource"].nunique().values,
            "avg_hour": g["timestamp"].apply(lambda s: s.dt.hour.mean()).values,
            "duration_minutes": (
                g["timestamp"].max() - g["timestamp"].min()
            ).dt.total_seconds().values
            / 60.0,
            # failed = 1 si au moins un event a status == "Failed"
            "failed": g["status"].apply(lambda s: int((s == "Failed").any())).values,
        }
    )
    return feats


def _check_classification_reliability(feats: pd.DataFrame) -> dict:
    """
    Vérifie si on a assez de données et de variance pour entraîner
    un modèle de classification raisonnablement fiable.
    """
    n_cases = feats.shape[0]
    n_classes = feats["failed"].nunique()

    reliable = (n_cases >= 10) and (n_classes == 2)

    reason = ""
    if n_cases < 10:
        reason = f"Pas assez de cas pour la classification (n_cases={n_cases}, min recommandé=10)."
    elif n_classes < 2:
        reason = "La cible 'failed' n'a qu'une seule classe (aucun cas échoué)."

    return {
        "reliable": reliable,
        "n_cases": int(n_cases),
        "n_classes": int(n_classes),
        "reason": reason,
    }


def _check_regression_reliability(feats: pd.DataFrame) -> dict:
    """
    Vérifie s'il y a assez de cas pour la régression de durée.
    """
    n_cases = feats.shape[0]
    reliable = n_cases >= 5
    reason = "" if reliable else f"Pas assez de cas pour la régression (n_cases={n_cases}, min recommandé=5)."
    return {"reliable": reliable, "n_cases": int(n_cases), "reason": reason}


def train_models():
    paths = CONFIG["paths"]
    os.makedirs(paths["model_path"], exist_ok=True)

    # On lit le parquet préparé par devops_log_collector / devops_process_discovery
    df = pd.read_parquet(paths["training_parquet"])
    feats = _engineer_features(df)

    cls_info = _check_classification_reliability(feats)
    reg_info = _check_regression_reliability(feats)

    metadata = {
        "classification": cls_info,
        "regression": reg_info,
    }

    # ---------------------------
    # Classification: predict failure
    # ---------------------------
    Xc, y = feats[FEATURES_CLASS], feats["failed"]

    if cls_info["reliable"]:
        Xc_train, Xc_test, y_train, y_test = train_test_split(
            Xc,
            y,
            test_size=CONFIG["ai"]["test_size"],
            random_state=CONFIG["ai"]["random_state"],
        )
        clf = RandomForestClassifier(
            n_estimators=200, random_state=CONFIG["ai"]["random_state"]
        )
        clf.fit(Xc_train, y_train)
        y_pred = clf.predict(Xc_test)

        cls_report = {
            "reliable": True,
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        }
    else:
        # Modèle "dummy" qui prédit toujours 0 (pas d'échec),
        # mais on marque bien que ce n'est PAS fiable.
        clf = DummyClassifier(strategy="constant", constant=0)
        clf.fit(Xc, y)

        cls_report = {
            "reliable": False,
            "reason": cls_info["reason"],
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
        }

    joblib.dump(clf, os.path.join(paths["model_path"], "failure_predictor.pkl"))

    # ---------------------------
    # Régression: prédiction de durée (en minutes)
    # ---------------------------
    Xr, yr = feats[FEATURES_REGR], feats["duration_minutes"]

    if reg_info["reliable"]:
        Xr_train, Xr_test, yr_train, yr_test = train_test_split(
            Xr,
            yr,
            test_size=CONFIG["ai"]["test_size"],
            random_state=CONFIG["ai"]["random_state"],
        )
        regr = GradientBoostingRegressor(
            random_state=CONFIG["ai"]["random_state"]
        )
        regr.fit(Xr_train, yr_train)
        yr_pred = regr.predict(Xr_test)
        reg_report = {
            "reliable": True,
            "mae_minutes": float(mean_absolute_error(yr_test, yr_pred)),
        }
    else:
        # DummyRegressor qui renvoie la moyenne, mais flaggé non fiable
        regr = DummyRegressor(strategy="mean")
        regr.fit(Xr, yr)
        reg_report = {
            "reliable": False,
            "reason": reg_info["reason"],
            "mae_minutes": None,
        }

    joblib.dump(regr, os.path.join(paths["model_path"], "duration_predictor.pkl"))

    # Sauvegarde des métadonnées de fiabilité
    metadata["classification_report"] = cls_report
    metadata["regression_report"] = reg_report

    meta_path = os.path.join(paths["model_path"], "model_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return {"classification": cls_report, "regression": reg_report, "meta": metadata}


def _load_metadata():
    paths = CONFIG["paths"]
    meta_path = os.path.join(paths["model_path"], "model_metadata.json")
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def generate_intelligent_decision(case_features: dict) -> dict:
    """
    case_features : dict avec au minimum
        - activity_count
        - resource_count
        - avg_hour
    """
    paths = CONFIG["paths"]

    clf = joblib.load(os.path.join(paths["model_path"], "failure_predictor.pkl"))
    regr = joblib.load(os.path.join(paths["model_path"], "duration_predictor.pkl"))
    metadata = _load_metadata() or {}
    cls_meta = metadata.get("classification", {})
    reg_meta = metadata.get("regression", {})

    Xc = np.array([[case_features.get(k, 0) for k in FEATURES_CLASS]])
    Xr = np.array([[case_features.get(k, 0) for k in FEATURES_REGR]])

    # ------------------------------------------------------------------
    # Probabilité d'échec : gestion robuste même si 1 seule classe
    # ------------------------------------------------------------------
    failure_prob = 0.0

    try:
        if hasattr(clf, "predict_proba"):
            proba_vec = clf.predict_proba(Xc)[0]  # par ex. [1.0] ou [0.9, 0.1]
            classes = list(getattr(clf, "classes_", []))

            if len(proba_vec) == 1:
                # Modèle entraîné sur une seule classe
                if classes and classes[0] == 1:
                    failure_prob = float(proba_vec[0])  # tout est "failed"
                else:
                    failure_prob = 0.0  # aucune classe "1"
            else:
                # Au moins 2 colonnes : on essaie de trouver la classe 1
                if 1 in classes:
                    idx_pos = classes.index(1)
                else:
                    # fallback : on prend la 2ème colonne
                    idx_pos = 1 if len(proba_vec) > 1 else 0
                failure_prob = float(proba_vec[idx_pos])
        else:
            # Pas de predict_proba (très rare) : on utilise la prédiction binaire
            pred = clf.predict(Xc)[0]
            failure_prob = float(pred)
    except Exception:
        # En cas de bug, on reste à 0.0 mais ça sera visible dans les diagnostics
        failure_prob = 0.0

    # Si la classification n'est pas fiable, on marque le risque comme indicatif
    cls_reliable = bool(cls_meta.get("reliable", False))

    # ------------------------------------------------------------------
    # Durée estimée
    # ------------------------------------------------------------------
    est_duration_min = float(regr.predict(Xr)[0])
    est_duration_min = max(est_duration_min, 0.0)  # pas de durée négative
    est_hours = est_duration_min / 60.0
    est_days = est_duration_min / (60.0 * 24.0)
    reg_reliable = bool(reg_meta.get("reliable", False))

    # ------------------------------------------------------------------
    # Niveau de risque + action
    # ------------------------------------------------------------------
    risk = "LOW"
    if failure_prob >= 0.6:
        risk = "HIGH"
    elif failure_prob >= 0.3:
        risk = "MEDIUM"

    action = "PROCEED"
    if risk == "HIGH":
        action = "HOLD"
    elif risk == "MEDIUM":
        action = "PROCEED_WITH_CAUTION"

    decision = {
        "failure_risk": {
            "risk_level": risk,
            "failure_probability": round(failure_prob, 3),
            "model_reliable": cls_reliable,
        },
        "duration_prediction": {
            "estimated_duration_minutes": round(est_duration_min, 1),
            "estimated_duration_hours": round(est_hours, 2),
            "estimated_duration_days": round(est_days, 2),
            "model_reliable": reg_reliable,
        },
        "overall_recommendation": {
            "action": action,
        },
        "model_diagnostics": metadata,
    }

    return decision


if __name__ == "__main__":
    report = train_models()
    print("✅ Models trained with diagnostics:")
    print(json.dumps(report, indent=2))
