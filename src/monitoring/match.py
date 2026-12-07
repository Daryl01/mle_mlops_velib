"""Appariement des prévisions enregistrées avec la réalité observée 20 min plus tard, et scores de surveillance.

Pour chaque prévision (station, t, T = t + 20 min), l'état réel à T est lu dans la collecte : dernier relevé publié à
T ou avant, accepté seulement s'il date de `max_gap_min` minutes au plus (sinon la réalité est inconnue et la ligne
n'est pas notée). La persistance (l'état à t) est notée sur les mêmes lignes : c'est la référence à battre, comme
pendant l'évaluation (notebooks 2.2 à 3.0).

Lancement : python -m src.monitoring.match              (toutes les prévisions déjà vérifiables)
            python -m src.monitoring.match --by hour    (scores par heure de T, heure de Paris)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

from src.data.recent import RecentStates
from src.features.build_features import TZ
from src.models.evaluate import changed_mask, evaluate
from src.monitoring.forecast_log import PREDICTIONS
from src.models.predict_model import ROOT

MAX_GAP_MIN = 5     # la collecte relève toutes les 30 s : un état réel de plus de 5 min est jugé inconnu


def load_predictions(data_dir: Path, since: pd.Timestamp | None = None) -> pd.DataFrame:
    """Prévisions enregistrées (une ligne par station et par instant t), toutes ou depuis le jour de `since`."""
    files = sorted((Path(data_dir) / PREDICTIONS).glob("date=*/*.parquet"))
    if since is not None:
        day = f"date={since.tz_convert('UTC'):%Y-%m-%d}"
        files = [f for f in files if f.parent.name >= day]
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    for col in ["at", "target_time"]:
        df[col] = pd.to_datetime(df[col], utc=True)
    return df


def match_actuals(preds: pd.DataFrame, changes: pd.DataFrame, max_gap_min: float = MAX_GAP_MIN) -> pd.DataFrame:
    """Ajoute l'état réel à T (actual_bikes, actual_docks, actual_age_min) ; garde les lignes dont la réalité est connue."""
    if preds.empty or changes.empty:
        return preds.iloc[0:0].assign(actual_bikes=pd.Series(dtype=float), actual_docks=pd.Series(dtype=float),
                                      actual_age_min=pd.Series(dtype=float))
    left = preds.sort_values("target_time").reset_index(drop=True)
    right = changes.rename(columns={"ts": "actual_ts", "bikes": "actual_bikes", "docks": "actual_docks"})
    right = right.sort_values("actual_ts")
    m = pd.merge_asof(left, right, left_on="target_time", right_on="actual_ts", by="station_id",
                      direction="backward")
    m["actual_age_min"] = (m["target_time"] - m["actual_ts"]).dt.total_seconds() / 60
    latest = changes["ts"].max()
    ok = m["actual_ts"].notna() & (m["actual_age_min"] <= max_gap_min) & (m["target_time"] <= latest)
    return m[ok].drop(columns="actual_ts").reset_index(drop=True)


def _frame(matched: pd.DataFrame) -> pd.DataFrame:
    """Format attendu par evaluate() : état à t (bikes, docks) et état réel à T (target_bikes, target_docks)."""
    return pd.DataFrame({"bikes": matched["current_bikes"], "docks": matched["current_docks"],
                         "target_bikes": matched["actual_bikes"], "target_docks": matched["actual_docks"]})


def scores(matched: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    """Scores du modèle servi et de la persistance, sur toutes les lignes et sur les seuls changements."""
    df = _frame(matched)
    model = pd.DataFrame({"pred_bikes": matched["predicted_bikes"], "pred_docks": matched["predicted_docks"],
                          "p_bike": matched["bike_available"].astype(float),
                          "p_dock": matched["dock_available"].astype(float)})
    persistence = pd.DataFrame({"pred_bikes": df["bikes"], "pred_docks": df["docks"],
                                "p_bike": (df["bikes"] >= 1).astype(float), "p_dock": (df["docks"] >= 1).astype(float)})
    chg = changed_mask(df)
    rows = {}
    for name, pred in [("modele", model), ("persistance", persistence)]:
        rows[(name, "tout")] = evaluate(df, pred, threshold)
        rows[(name, "changements")] = evaluate(df[chg], pred[chg], threshold) if chg.any() else {"n": 0}
    out = pd.DataFrame(rows).T
    out.index.names = ["prevision", "lignes"]
    return out


def scores_by(matched: pd.DataFrame, by: str, threshold: float = 0.5) -> pd.DataFrame:
    """Erreur moyenne du modèle et de la persistance par station ou par heure de T (heure de Paris)."""
    key = matched["station_id"] if by == "station" else matched["target_time"].dt.tz_convert(TZ).dt.hour.rename("hour")
    parts = {}
    for k, g in matched.groupby(key):
        s = scores(g, threshold)
        parts[k] = {"n": int(s.loc[("modele", "tout"), "n"]),
                    "mae_velos_modele": s.loc[("modele", "tout"), "mae_velos"],
                    "mae_velos_persistance": s.loc[("persistance", "tout"), "mae_velos"],
                    "mae_bornettes_modele": s.loc[("modele", "tout"), "mae_bornettes"],
                    "mae_bornettes_persistance": s.loc[("persistance", "tout"), "mae_bornettes"]}
    out = pd.DataFrame(parts).T
    out.index.name = by
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--by", choices=["station", "hour"], help="scores par station ou par heure")
    args = parser.parse_args()
    data_dir = Path(os.environ.get("VELIB_DATA_DIR") or ROOT / "data")
    preds = load_predictions(data_dir)
    if preds.empty:
        print("aucune prévision enregistrée : lancer python -m src.monitoring.forecast_log")
        return
    recent = RecentStates(data_dir, preds["station_id"].unique())
    changes = recent.states(preds["at"].min(), preds["target_time"].max() + pd.Timedelta(minutes=1))
    matched = match_actuals(preds, changes)
    print(f"prévisions enregistrées : {len(preds)} ; vérifiables (réalité connue) : {len(matched)}")
    if matched.empty:
        print("aucune prévision vérifiable pour l'instant (il faut attendre 20 min après la première)")
        return
    pd.set_option("display.width", 160)
    print(scores(matched).round(3).to_string() if not args.by else scores_by(matched, args.by).round(3).to_string())


if __name__ == "__main__":
    main()
