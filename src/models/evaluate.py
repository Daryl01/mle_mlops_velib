"""Métriques d'évaluation des prévisions à t + 20 min.

Deux questions métier, évaluées séparément :
- "y aura-t-il au moins un vélo ?" (cible bike = target_bikes >= 1) ;
- "y aura-t-il au moins une bornette libre ?" (cible dock = target_docks >= 1).
La classe rare est l'indisponibilité (station vide ou pleine) : on mesure donc aussi le rappel et la précision
sur cette classe, et l'exactitude équilibrée, pas seulement l'exactitude.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def binary_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Scores pour une cible binaire où True = disponible et False = indisponible (classe rare)."""
    y_true = np.asarray(y_true, dtype=bool)
    y_pred = np.asarray(y_pred, dtype=bool)
    n = len(y_true)
    tp_un = int(np.sum(~y_true & ~y_pred))          # indisponible prévu et constaté
    fn_un = int(np.sum(~y_true & y_pred))           # indisponibilité manquée
    fp_un = int(np.sum(y_true & ~y_pred))           # fausse alerte
    tp_av = int(np.sum(y_true & y_pred))
    recall_un = tp_un / (tp_un + fn_un) if tp_un + fn_un else float("nan")
    recall_av = tp_av / (tp_av + fp_un) if tp_av + fp_un else float("nan")
    return {
        "n": n,
        "part_indispo": float(np.mean(~y_true)) if n else float("nan"),
        "exactitude": float(np.mean(y_true == y_pred)) if n else float("nan"),
        # moyenne des rappels des deux classes ; non définie si l'une des classes est absente
        "exactitude_equilibree": (recall_un + recall_av) / 2,
        "rappel_indispo": recall_un,
        "precision_indispo": tp_un / (tp_un + fp_un) if tp_un + fp_un else float("nan"),
    }


def evaluate(df: pd.DataFrame, pred: pd.DataFrame, threshold: float = 0.5) -> dict[str, float]:
    """Évalue une prévision sur un tableau avec target_bikes et target_docks.

    Une station est prévue disponible si la probabilité prévue est >= `threshold`.
    """
    out: dict[str, float] = {
        "n": len(df),
        "mae_velos": float(np.mean(np.abs(pred["pred_bikes"] - df["target_bikes"]))),
        "mae_bornettes": float(np.mean(np.abs(pred["pred_docks"] - df["target_docks"]))),
    }
    for name, target, proba in [("velo", "target_bikes", "p_bike"), ("bornette", "target_docks", "p_dock")]:
        scores = binary_scores(df[target] >= 1, pred[proba] >= threshold)
        for k, v in scores.items():
            if k != "n":
                out[f"{name}_{k}"] = v
    return out


def changed_mask(df: pd.DataFrame) -> pd.Series:
    """Instants où la disponibilité (vélo ou bornette) change entre t et t + 20 min : les cas utiles à prévoir."""
    return ((df["bikes"] >= 1) != (df["target_bikes"] >= 1)) | ((df["docks"] >= 1) != (df["target_docks"] >= 1))
