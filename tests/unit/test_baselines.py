"""Tests des baselines et de la construction de la cible, sur de petites données SYNTHÉTIQUES."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.build_features import add_calendar, add_target, archive_to_changes, collection_to_states, states_at
from src.models.baselines import HistoricalMeanBaseline, PersistenceBaseline
from src.models.evaluate import binary_scores, changed_mask, evaluate

T0 = pd.Timestamp("2025-09-01 06:00", tz="UTC")


def ts(minutes: float) -> pd.Timestamp:
    return T0 + pd.Timedelta(minutes=minutes)


def make_archive() -> pd.DataFrame:
    # journal de changements SYNTHÉTIQUE : la station A change à 0, 10 et 30 min, B seulement à 0 min
    return pd.DataFrame({
        "station_id": pd.array(["A", "A", "A", "B", None, "DUP"], dtype="string"),
        "commit_at": [ts(0), ts(10), ts(30), ts(0), ts(0), ts(0)],
        "bikes": [5, 0, 3, 2, 1, 9],
        "stands": [5, 10, 7, 8, 1, 9],
    })


def test_archive_to_changes_drops_missing_and_excluded_ids():
    ch = archive_to_changes(make_archive(), exclude_ids=["DUP"])
    assert set(ch.station_id) == {"A", "B"}
    assert list(ch.columns) == ["station_id", "ts", "bikes", "docks"]
    assert str(ch.ts.dt.tz) == "UTC"


def test_states_at_forward_fills_and_skips_before_first_row():
    ch = archive_to_changes(make_archive(), exclude_ids=["DUP"])
    st = states_at(ch, pd.DatetimeIndex([ts(-5), ts(0), ts(20), ts(40)]), ["A", "B"])
    a = st[st.station_id == "A"].set_index("ts")
    assert ts(-5) not in a.index                      # avant la première ligne : inconnu
    assert a.loc[ts(20), "bikes"] == 0                # dernière ligne connue (10 min)
    assert a.loc[ts(40), "bikes"] == 3
    assert (st[st.station_id == "B"].bikes == 2).all()


def test_add_target_uses_nearest_instant_within_tolerance():
    ch = archive_to_changes(make_archive(), exclude_ids=["DUP"])
    st = states_at(ch, pd.DatetimeIndex([ts(0), ts(18), ts(60)]), ["A"])
    out = add_target(st, horizon_min=20, tolerance_min=5)
    # depuis 0 min, l'instant le plus proche de 20 min est 18 min ; depuis 18 et 60 min, rien à moins de 5 min
    assert len(out) == 1
    row = out.iloc[0]
    assert row.ts == ts(0) and row.obs_ts == ts(18) and row.target_ts == ts(20)
    assert row.bikes == 5 and row.target_bikes == 0


def test_collection_to_states_deduplicates():
    status = pd.DataFrame({
        "station_id": ["1", "1", "2"],
        "source_last_updated_utc": [ts(0), ts(0), ts(0)],
        "num_bikes_available": [1, 1, 4],
        "num_docks_available": [9, 9, 6],
    })
    assert len(collection_to_states(status)) == 2


def make_panel() -> pd.DataFrame:
    # deux lundis à 7 h (heure de Paris) puis un lundi à évaluer, données SYNTHÉTIQUES
    rows = []
    for week, target_bikes in [(0, 0), (1, 2), (2, 9)]:
        t = pd.Timestamp("2025-09-01 05:00", tz="UTC") + pd.Timedelta(weeks=week)
        rows.append({"station_id": "A", "ts": t, "bikes": 4, "docks": 6, "target_ts": t + pd.Timedelta(minutes=20),
                     "target_bikes": target_bikes, "target_docks": 10 - target_bikes})
    return add_calendar(pd.DataFrame(rows))


def test_calendar_is_paris_time():
    p = make_panel()
    assert (p.hour == 7).all() and (p.weekday == 0).all() and (p.day_type == "weekday").all()


def test_persistence_repeats_current_state():
    p = make_panel()
    pred = PersistenceBaseline().fit(p).predict(p)
    assert (pred.pred_bikes == 4).all() and (pred.p_bike == 1).all()


def test_historical_mean_and_fallbacks():
    p = make_panel()
    model = HistoricalMeanBaseline(("weekday", "hour")).fit(p.iloc[:2])
    pred = model.predict(p.iloc[[2]])
    assert pred.pred_bikes.iloc[0] == pytest.approx(1.0)       # moyenne de 0 et 2
    assert pred.p_bike.iloc[0] == pytest.approx(0.5)           # 1 fois sur 2 au moins un vélo
    other = p.iloc[[2]].assign(hour=3)                        # case jamais vue : moyenne de la station
    assert model.predict(other).pred_bikes.iloc[0] == pytest.approx(1.0)
    unknown = p.iloc[[2]].assign(station_id="Z")              # station inconnue : moyenne du réseau
    assert model.predict(unknown).pred_bikes.iloc[0] == pytest.approx(1.0)


def test_historical_mean_requires_fit():
    with pytest.raises(RuntimeError):
        HistoricalMeanBaseline().predict(make_panel())


def test_binary_scores_on_rare_class():
    y_true = np.array([True, True, True, False])
    y_pred = np.array([True, True, False, False])
    s = binary_scores(y_true, y_pred)
    assert s["exactitude"] == pytest.approx(0.75)
    assert s["rappel_indispo"] == pytest.approx(1.0)
    assert s["precision_indispo"] == pytest.approx(0.5)
    assert s["exactitude_equilibree"] == pytest.approx((1.0 + 2 / 3) / 2)


def test_evaluate_and_changed_mask():
    p = make_panel()
    pred = PersistenceBaseline().predict(p)
    res = evaluate(p, pred)
    assert res["n"] == 3
    assert res["mae_velos"] == pytest.approx((4 + 2 + 5) / 3)
    assert changed_mask(p).tolist() == [True, False, False]
