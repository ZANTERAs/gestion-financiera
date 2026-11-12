"""Etapas 4a/4b con modelos simulados (sin red, sin torch) y su efecto en el score y la cartera."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

import pipeline
from adapters import forecast_daily, timing_hourly
from core import data
from core import pruebas_multiples as pm
from portfolio import build
from tests.conftest import ohlcv_sintetico
from tests.test_adapters import cache_sintetico  # noqa: F401  (fixture)


# ── 4a ────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("ic,n_eff,conf", [
    (None, 70.65, 0.0), (0.25, float("nan"), 0.0), (0.25, 2, 0.0),   # sin IC o sin observaciones
    (0.23, 70.65, 0.0), (0.24, 70.65, 0.8),                           # IC crítico al 5% con 70,65: 0,234
    (0.31, 38.8, 0.0), (0.32, 38.8, 1.0),                             # con 38,8 (CAAP): 0,317
    (0.45, 70.65, 1.0)])
def test_confianza(ic, n_eff, conf):
    assert forecast_daily.confianza(ic, n_eff, 0.05, 0.30) == pytest.approx(conf)


class FakeFD:
    """Imita vendor/forecast_daily: guarda llamadas y devuelve metadatos con la forma real."""
    SECTOR_TO_ETF = {"Technology": "XLK"}
    WINDOW, HORIZON, WF_SPLITS, WF_BURN_IN = 60, 20, 5, 0.60

    def __init__(self, guardado: dict | None = None, falla: bool = False):
        self.guardado, self.falla, self.llamadas, self.cierres = guardado, falla, [], {}

    def build_features(self, ohlcv, spy, sect, tnx, earn):
        return ohlcv

    @staticmethod
    def meta(ic=0.27, p50=4.0):
        return {"trained_at": datetime.now().isoformat(timespec="seconds"), "quantiles": [0.1, 0.5, 0.9],
                "n_rows": 3700, "wf_metrics": {"wf_ic_mean": ic, "wf_coverage_mean": 0.78},
                "forecast": {"from_date": "2025-02-24", "p10_pct": -6.0, "p50_pct": p50, "p90_pct": 12.0}}

    def forecast_from_saved(self, df, und, d, max_age_days):
        self.llamadas.append(("reusar", und, max_age_days))
        self.cierres[und] = float(df["Close"].iloc[-1])
        return self.guardado

    def train_and_forecast(self, df, und, sector, etf, d):
        self.llamadas.append(("entrenar", und, etf))
        self.cierres[und] = float(df["Close"].iloc[-1])
        if self.falla:
            raise RuntimeError("sin convergencia")
        return {**self.meta(), "_plot": ()}


@pytest.fixture
def cache_4a(cfg, cache_sintetico):  # noqa: F811
    c = cfg.ruta("cache")
    for t in ["SPY", "XLK", "^TNX"]:
        data._guardar(ohlcv_sintetico(seed=7), c / "diario" / f"{t}.parquet")
    cfg["pronostico"]["procesos"] = 1
    return c


def _metadata(cfg, und: str, dias: int, scaler: bool = True) -> None:
    d = cfg.ruta("cache") / "modelos" / "forecast_daily" / und
    d.mkdir(parents=True, exist_ok=True)
    m = {"trained_at": (datetime.now() - timedelta(days=dias)).isoformat(timespec="seconds")}
    if scaler:
        m["scaler"] = {"data_min": [0], "data_max": [1]}
    (d / f"{und}_model_metadata.json").write_text(json.dumps(m), encoding="utf-8")


def test_planificar_escalona_reentrenos():
    edades = {"NUEVO1": None, "NUEVO2": None, "V40": 40, "V35": 35, "V50": 50, "OK": 10}
    plan = forecast_daily.planificar(edades, max_edad=28, max_reentrenos=3)
    # primero los que no tienen modelo, después el vencido más viejo; el resto usa el anterior
    assert plan == {"NUEVO1": "entrenar", "NUEVO2": "entrenar", "V50": "entrenar",
                    "V40": "vencido", "V35": "vencido", "OK": "reusar"}
    plan = forecast_daily.planificar({"A": None, "B": None, "C": 28}, max_edad=28, max_reentrenos=1)
    assert plan == {"A": "entrenar", "B": "sin_modelo", "C": "vencido"}       # 28 días ya venció


def test_4a_entrena_si_no_hay_modelo_y_reusa_si_hay(cfg, cache_4a, monkeypatch):
    fake = FakeFD()
    monkeypatch.setattr(forecast_daily, "importar_vendor", lambda *a: fake)
    df = forecast_daily.run(["AAPL"], cfg, pd.Series({"AAPL": "Technology"})).set_index("ticker")
    assert [l[0] for l in fake.llamadas] == ["entrenar"] and fake.llamadas[0][2] == "XLK"
    assert df.at["AAPL", "fuente"] == "entrenado" and not df.at["AAPL", "vencido"]
    assert df.at["AAPL", "p50"] == pytest.approx(0.04) and df.at["AAPL", "conf"] == pytest.approx(0.27 / 0.3)
    assert df.at["AAPL", "q_lo"] == 0.1 and df.at["AAPL", "coverage"] == 0.78

    _metadata(cfg, "AAPL", dias=3)                                         # modelo de hace 3 días
    fake = FakeFD(guardado=FakeFD.meta(ic=0.05))
    monkeypatch.setattr(forecast_daily, "importar_vendor", lambda *a: fake)
    df = forecast_daily.run(["AAPL"], cfg, pd.Series({"AAPL": "Technology"})).set_index("ticker")
    assert [l[0] for l in fake.llamadas] == ["reusar"]
    assert df.at["AAPL", "fuente"] == "reusado" and df.at["AAPL", "conf"] == 0.0     # IC no significativo


def test_4a_vencido_sin_cupo_usa_el_anterior_y_queda_marcado(cfg, cache_4a, monkeypatch):
    _metadata(cfg, "AAPL", dias=40)
    _metadata(cfg, "ROTO", dias=30)
    cfg["pronostico"]["max_reentrenos_por_corrida"] = 1
    fake = FakeFD(guardado=FakeFD.meta())
    monkeypatch.setattr(forecast_daily, "importar_vendor", lambda *a: fake)
    df = forecast_daily.run(["AAPL", "ROTO"], cfg, pd.Series({"AAPL": "Technology", "ROTO": "Technology"})).set_index("ticker")
    assert df.at["AAPL", "fuente"] == "entrenado"                                    # el más viejo usa el cupo
    assert df.at["ROTO", "fuente"] == "vencido (modelo anterior)" and df.at["ROTO", "vencido"]
    assert ("reusar", "ROTO", forecast_daily.SIN_VENCIMIENTO) in fake.llamadas


def test_4a_sin_modelo_y_sin_cupo_queda_sin_pronostico(cfg, cache_4a, monkeypatch):
    cfg["pronostico"]["max_reentrenos_por_corrida"] = 0
    monkeypatch.setattr(forecast_daily, "importar_vendor", lambda *a: FakeFD())
    df = forecast_daily.run(["AAPL"], cfg, pd.Series({"AAPL": "Technology"})).set_index("ticker")
    assert df.at["AAPL", "conf"] == 0 and "sin cupo" in df.at["AAPL", "motivo"] and pd.isna(df.at["AAPL", "p50"])


def test_4a_pronostica_en_usd(cfg, cache_4a, monkeypatch):
    fake = FakeFD(guardado=FakeFD.meta())
    monkeypatch.setattr(forecast_daily, "importar_vendor", lambda *a: fake)
    forecast_daily.run(["BAS"], cfg, pd.Series({"BAS": "Basic Materials"}))
    eur = data.cargar_diario("BAS.DE", cache_4a)["Close"].iloc[-1]
    assert fake.cierres["BAS.DE"] == pytest.approx(eur * 1.1)                          # EURUSD = 1,1


def test_4a_en_usd_no_usa_tipo_de_cambio_futuro(cache_4a):
    """Las ruedas anteriores al primer EURUSD se descartan: no se convierten con un tipo de cambio posterior."""
    tasa = data.cargar_diario("EURUSD=X", cache_4a)
    data._guardar(tasa.iloc[5:], cache_4a / "diario" / "EURUSD=X.parquet")
    precios = data.cargar_diario("BAS.DE", cache_4a)
    usd = forecast_daily._en_usd(precios, "EUR", cache_4a)
    assert usd.index[0] == tasa.index[5] and len(usd) == len(precios) - 5
    assert (usd.Close / precios.Close.loc[usd.index]).round(9).eq(1.1).all()
    assert usd.Volume.equals(precios.Volume.loc[usd.index])                            # volumen sin tocar


def test_4a_error_en_un_ticker_no_corta(cfg, cache_4a, monkeypatch):
    monkeypatch.setattr(forecast_daily, "importar_vendor", lambda *a: FakeFD(falla=True))
    df = forecast_daily.run(["AAPL"], cfg, pd.Series({"AAPL": "Technology"})).set_index("ticker")
    assert df.at["AAPL", "conf"] == 0 and "sin convergencia" in df.at["AAPL", "motivo"]
    assert df[["ic_n_eff", "ic_p", "ic_p_ajustado"]].isna().all(axis=None) and pd.isna(df.at["AAPL", "ic_significativo"])


def test_secuencias_test_wf_a_mano():
    # n=400, w=10, h=5, 2 folds, burn 0,5: burn 200, fold 100, len_X 385
    # k=0: min(291, 385) − 190 = 101; k=1: min(391, 385) − 290 = 95
    assert forecast_daily.secuencias_test_wf(400, window=10, horizon=5, splits=2, burn_in=0.5) == 196
    # n=100: fold 25 ≥ 10+5+5 → k=0: min(66, 85) − 40 = 26; k=1: min(91, 85) − 65 = 20
    assert forecast_daily.secuencias_test_wf(100, window=10, horizon=5, splits=2, burn_in=0.5) == 46
    assert forecast_daily.secuencias_test_wf(60, window=10, horizon=5, splits=2, burn_in=0.5) == 0    # fold 15 < 20: corta
    # con los valores del vendor (60/20/5/0,60): n=3700 → 4 folds de 297 + el último recortado por len_X (276)
    assert forecast_daily.secuencias_test_wf(3700) == 4 * 297 + 276


def test_secuencias_test_wf_lee_el_vendor(monkeypatch):
    class Otro(FakeFD):
        WINDOW, HORIZON, WF_SPLITS, WF_BURN_IN = 10, 5, 2, 0.5
    monkeypatch.setattr(forecast_daily, "importar_vendor", lambda *a: Otro())
    assert forecast_daily.secuencias_test_wf(400) == 196


def test_significancia_ic_orden_y_nan(monkeypatch):
    """BHY sólo entre los tickers con IC; respeta el orden; sin modelo → NaN y no cuenta como prueba."""
    monkeypatch.setattr(forecast_daily, "importar_vendor", lambda *a: FakeFD())
    fc = pd.DataFrame({"ticker": ["A", "B", "C", "D"], "ic": [0.05, None, 0.35, -0.50]})
    out = forecast_daily.significancia(fc, pd.Series({"A": 3700, "C": 3700, "D": 1600}), 0.05, "bhy").set_index("ticker")
    n_eff = (4 * 297 + 276) / 20
    assert out.at["A", "ic_n_eff"] == pytest.approx(n_eff) and pd.isna(out.at["B", "ic_n_eff"])
    p = [pm.significancia_ic(0.05, n_eff)["p"], pm.significancia_ic(0.35, n_eff)["p"],
         pm.significancia_ic(-0.50, forecast_daily.secuencias_test_wf(1600) / 20)["p"]]
    assert out.loc[["A", "C", "D"], "ic_p"].tolist() == pytest.approx(p)
    assert out.loc[["A", "C", "D"], "ic_p_ajustado"].tolist() == pytest.approx(pm.ajustar_p(p, "bhy").tolist())
    assert pd.isna(out.at["B", "ic_p_ajustado"]) and pd.isna(out.at["B", "ic_significativo"])
    assert bool(out.at["C", "ic_significativo"]) and not out.at["A", "ic_significativo"]
    assert out.at["D", "ic_p_ajustado"] <= 0.05 and not out.at["D", "ic_significativo"]   # IC negativo no es señal


def test_4a_significancia_con_defaults_si_la_config_no_la_trae(cfg, cache_4a, monkeypatch):
    del cfg["pronostico"]["significancia"]
    monkeypatch.setattr(forecast_daily, "importar_vendor", lambda *a: FakeFD())
    df = forecast_daily.run(["AAPL"], cfg, pd.Series({"AAPL": "Technology"})).set_index("ticker")
    assert list(df.reset_index().columns) == forecast_daily.COLUMNAS
    assert df.at["AAPL", "ic_p"] == pytest.approx(df.at["AAPL", "ic_p_ajustado"])          # una sola prueba
    assert df.at["AAPL", "conf"] == pytest.approx(0.27 / 0.3)                             # IC ≥ crítico 0,23


# ── 4b ────────────────────────────────────────────────────────────────────────

VENTANAS = [{"label": "3-Month", "n_val": 84, "metrics": {"ic": 0.94}},     # la del IC más alto no es la elegida
            {"label": "6-Month", "n_val": 195, "metrics": {"ic": 0.20}},
            {"label": "1-Year", "n_val": 420, "metrics": {"ic": 0.676}},
            {"label": "2-Year", "n_val": 840, "metrics": {"ic": 0.10}}]


def test_significancia_ventana_4b():
    s = timing_hourly.significancia_ventana({"best_window": "1-Year", "model_config": {"horizon": 35},
                                             "all_windows": VENTANAS})
    simple = pm.significancia_ic(0.676, 12)                       # n_eff = 420 / 35
    assert s["ic"] == 0.676 and s["ic_n_eff"] == 12 and s["ic_p"] == pytest.approx(simple["p"])
    assert s["ic_p_ajustado"] == pytest.approx(1 - (1 - simple["p"]) ** 4)    # Šidák con las 4 ventanas
    assert simple["p"] < 0.05 < s["ic_p_ajustado"]
    viejo = timing_hourly.significancia_ventana({"best_window": "1-Year", "best_score": 0.6})  # sin all_windows
    assert all(np.isnan(v) for v in viejo.values())
    sin_ic = timing_hourly.significancia_ventana({"best_window": "1-Year", "model_config": {"horizon": 35},
                                                  "all_windows": [{"label": "1-Year", "n_val": 420, "metrics": {}}]})
    assert np.isnan(sin_ic["ic_p_ajustado"])                       # no 1,0: sin IC no hay prueba


class FakeCompare:
    SECTOR_TO_ETF = {"Technology": "XLK"}

    def __init__(self):
        self.llamadas = []

    def build_hourly_features(self, o, s, e):
        return o

    def autotune(self, df, und, sector, etf, out_path):
        self.llamadas.append("autotune")
        payload = {"ticker": und, "best_score": 0.6, "best_window": "1-Year",
                   "selected_at_utc": datetime.now(timezone.utc).isoformat(),
                   "best_forecast": {"p10": -4.0, "p50": -1.5, "p90": 2.0},
                   "model_config": {"horizon": 35}, "all_windows": VENTANAS}
        out_path.write_text(json.dumps(payload), encoding="utf-8")
        return {"payload": payload}


class FakePredict:
    def __init__(self):
        self.llamadas = []

    def predict_from_config(self, df, saved):
        self.llamadas.append("predict")
        return {"fc_p10": -2.0, "fc_p50": 0.5, "fc_p90": 3.0}


def _horario(cfg):
    c = cfg.ruta("cache")
    idx = pd.date_range("2025-01-02 14:30", periods=400, freq="h", tz="UTC")
    for t in ["AAPL", "SPY", "XLK"]:
        data._guardar(ohlcv_sintetico(n=400, seed=3).set_axis(idx), c / "horario" / f"{t}.parquet")


def test_4b_solo_eeuu_y_reusa_config_reciente(cfg, cache_4a, monkeypatch):
    _horario(cfg)
    comp, pred = FakeCompare(), FakePredict()
    monkeypatch.setattr(timing_hourly, "importar_vendor", lambda c, m: {"compare": comp, "predict": pred}[m])
    sect = pd.Series({"AAPL": "Technology", "BAS": "Basic Materials"})

    df = timing_hourly.run(["AAPL", "BAS"], cfg, sect).set_index("ticker")
    assert not df.at["BAS", "aplica"] and "fuera de EE.UU." in df.at["BAS", "motivo"]
    assert comp.llamadas == ["autotune"] and df.at["AAPL", "fuente"] == "autotune"
    assert df.at["AAPL", "score_4b"] == 0.6 and df.at["AAPL", "p50"] == pytest.approx(-0.015)
    assert df.at["AAPL", "ic"] == 0.676 and df.at["AAPL", "ic_n_eff"] == 12 and pd.isna(df.at["BAS", "ic_p"])

    df = timing_hourly.run(["AAPL"], cfg, sect).set_index("ticker")          # config de recién → predict
    assert pred.llamadas == ["predict"] and df.at["AAPL", "fuente"] == "reusado"
    assert df.at["AAPL", "score_4b"] == 0.6 and df.at["AAPL", "p50"] == pytest.approx(0.005)

    ruta = cfg.ruta("cache") / "modelos" / "timing_hourly" / "AAPL_best_config.json"
    vieja = json.loads(ruta.read_text(encoding="utf-8"))
    vieja["selected_at_utc"] = (datetime.now(timezone.utc) - timedelta(days=29)).isoformat()
    ruta.write_text(json.dumps(vieja), encoding="utf-8")
    timing_hourly.run(["AAPL"], cfg, sect)                                   # > 4 semanas → autotune
    assert comp.llamadas == ["autotune", "autotune"]


# ── score y cartera con 4a/4b ─────────────────────────────────────────────────

def test_score_final_con_pronostico(cfg):
    c = pd.DataFrame({"heat": [80.0, 20.0, 50.0], "upside": [0.5, 0.0, 0.3], "p_subvaluada": [0.8, 0.5, 0.5],
                      "p50_20d": [0.05, -0.30, None], "conf": [0.5, 1.0, 0.0]})
    s = build.score(c, cfg)
    # p50_norm = clip(P50/0,10, −1, 1): 0,5 / −1 / sin pronóstico → 0
    assert s.tolist() == pytest.approx([0.35 * 0.8 + 0.35 * 0.4 + 0.30 * 0.25,
                                        0.35 * 0.2 + 0 - 0.30,
                                        0.35 * 0.5 + 0.35 * 0.15])


def test_score_no_positivo_no_recibe_peso(cfg):
    sect = pd.Series({"AAPL": "Technology", "KO": "Consumer Defensive", "GGAL": "Financial Services",
                      "PAMP": "Utilities", "TXAR": "Basic Materials", "LOMA": "Basic Materials"})
    c = pd.DataFrame({"ticker": ["AAPL", "KO"], "sector": ["Technology", "Consumer Defensive"],
                      "score": [0.4, -0.05], "entrada_escalonada": [True, False]})
    w = build.construir(c, cfg, sect).set_index("ticker")
    assert w.at["KO", "peso"] == 0 and w.at["KO", "motivo"] == "score ≤ 0"
    assert w.at["AAPL", "peso"] > 0 and bool(w.at["AAPL", "entrada_escalonada"])
    assert w.peso.sum() == pytest.approx(1)


def test_candidatos_suma_pronostico_y_marca_entrada_escalonada(cfg, cache_sintetico):  # noqa: F811
    run_dir = cfg.ruta("runs") / "x"
    pipeline.etapa_0(cfg, run_dir)
    pipeline.etapa_2(cfg, run_dir)
    pipeline.fundamentals(cfg, ["AAPL", "BAS.DE", "ROTO"]).to_parquet(run_dir / "fundamentals.parquet")
    pipeline.etapa_3(cfg, run_dir)
    base = pipeline.candidatos(run_dir, cfg)
    assert base.ticker.tolist() == ["AAPL"]
    pd.DataFrame({"ticker": ["AAPL"], "p50": [0.03], "conf": [1.0], "ic": [0.4]}).to_parquet(run_dir / "forecast_20d.parquet")
    pd.DataFrame({"ticker": ["AAPL"], "aplica": [True], "score_4b": [0.55], "p50": [-0.01]}).to_parquet(run_dir / "timing.parquet")

    c = pipeline.candidatos(run_dir, cfg).iloc[0]
    assert c.score == pytest.approx(0.35 * c.heat / 100 + 0.35 * build.componente_valuacion(base).iloc[0] + 0.30 * 0.3)
    assert bool(c.entrada_escalonada)
    fast = pipeline.candidatos(run_dir, cfg, fast=True).iloc[0]                # --fast ignora 4a/4b
    assert fast.score == pytest.approx(base.score.iloc[0]) and "entrada_escalonada" not in fast

    # score_4b bajo o P50 ≥ 0 → sin entrada escalonada
    pd.DataFrame({"ticker": ["AAPL"], "aplica": [True], "score_4b": [0.45], "p50": [-0.01]}).to_parquet(run_dir / "timing.parquet")
    assert not bool(pipeline.candidatos(run_dir, cfg).iloc[0].entrada_escalonada)
