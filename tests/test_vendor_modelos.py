"""Humo con el código REAL de los repos de pronóstico (rama pipeline-api), con épocas mínimas.

Verifica que las funciones expuestas entrenan, guardan y reusan sin red. No mide calidad.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from adapters import forecast_daily, importar_vendor
from tests.conftest import ohlcv_sintetico


def test_forecast_daily_entrena_guarda_y_reusa(tmp_path, monkeypatch):
    fd = importar_vendor("forecast_daily", "main")
    for k, v in {"EPOCHS": 2, "N_ENSEMBLE": 2, "WF_SPLITS": 2, "VAL_DAYS": 60, "ES_PATIENCE": 1}.items():
        monkeypatch.setattr(fd, k, v)
    monkeypatch.setattr(fd, "_maybe_compile", lambda m, n: m)       # sin torch.compile en el test
    o = ohlcv_sintetico(n=900, seed=1)
    cierre = lambda s: ohlcv_sintetico(n=900, seed=s)["Close"]
    df = fd.build_features(o, cierre(2), cierre(3), cierre(4), pd.DatetimeIndex(["2025-06-02", "2026-03-02"]))
    assert list(df.columns[:4]) == ["High", "Low", "Close", "Volume"] and df["EARN_flag"].sum() > 0

    meta = fd.train_and_forecast(df, "TEST", "Technology", "XLK", tmp_path)
    wf = meta["wf_metrics"]
    assert wf["wf_folds"] == 2 and wf["wf_ic_mean"] is not None
    assert len(wf["wf_ic_folds"]) == 2 and np.mean(wf["wf_ic_folds"]) == pytest.approx(wf["wf_ic_mean"])
    assert sum(wf["wf_n_test_folds"]) == forecast_daily.secuencias_test_wf(meta["n_rows"])   # la réplica coincide
    assert len(meta["scaler"]["data_min"]) == meta["n_features"]
    assert (tmp_path / "TEST_lstm_e1.pt").exists() and (tmp_path / "TEST_model_metadata.json").exists()

    reusado = fd.forecast_from_saved(df, "TEST", tmp_path, max_age_days=28)
    assert reusado["forecast"]["p50_pct"] == pytest.approx(meta["forecast"]["p50_pct"], abs=1e-3)
    assert fd.forecast_from_saved(df, "TEST", tmp_path, max_age_days=0) is None    # viejo → reentrenar
    assert fd.forecast_from_saved(df, "OTRO", tmp_path) is None                     # sin modelo


def test_timing_hourly_autotune_y_predict(tmp_path, monkeypatch):
    compare = importar_vendor("timing_hourly/src", "compare")
    predict = importar_vendor("timing_hourly/src", "predict")
    monkeypatch.setattr(compare, "WINDOWS", [{"label": "A", "use_bars": 300}, {"label": "B", "use_bars": 450}])
    monkeypatch.setattr(compare, "EPOCHS", 2)
    monkeypatch.setattr(compare, "N_ENSEMBLE", 1)
    idx = pd.date_range("2025-01-02 14:30", periods=500, freq="h", tz="UTC")
    h = lambda s: ohlcv_sintetico(n=500, seed=s).set_axis(idx)
    df = compare.build_hourly_features(h(1), h(2)["Close"], h(3)["Close"])

    out = compare.autotune(df, "TEST", "Technology", "XLK", out_path=tmp_path / "TEST_best_config.json")
    p = out["payload"]
    assert p["best_window"] in {"A", "B"} and 0 <= p["best_score"] <= 1
    assert (tmp_path / "TEST_best_config.json").exists()

    p["model_config"]["epochs"], p["model_config"]["n_ensemble"] = 2, 1
    r = predict.predict_from_config(df, p)
    assert {"fc_p10", "fc_p50", "fc_p90"} <= set(r) and np.isfinite(r["fc_p50"])
