"""Etapa 5: construcción de cartera con topes duros y liquidez explícita."""
from __future__ import annotations

import dataclasses

import pandas as pd
import pytest

from portfolio import build

LOCALES = [("GGAL", "Finanzas"), ("PAMP", "Energia"), ("TXAR", "Industria"), ("LOMA", "Industria")]
CEDEARS = [("XOM", "Energia"), ("CVX", "Energia"), ("BP", "Energia"), ("TTE", "Energia"),
           ("AAPL", "Tecnologia"), ("MSFT", "Tecnologia"), ("JPM", "Finanzas"), ("KO", "Consumo")]


@pytest.fixture
def cfg_cartera(cfg):
    """Config real (bloque local 20%, topes 10%/30%) con un universo que incluye los locales."""
    filas = [[t, t, 1, s, "cedear", "US", "US", False, False] for t, s in CEDEARS]
    filas += [[t, f"{t}.BA", 1, s, "local", "AR", "AR", True, False] for t, s in LOCALES]
    uni = pd.DataFrame(filas, columns=cfg.universo.columns)
    return dataclasses.replace(cfg, universo=uni)


def _cands(tickers: list[str], scores: list[float] | None = None) -> pd.DataFrame:
    sector = dict(CEDEARS)
    return pd.DataFrame({"ticker": tickers, "sector": [sector[t] for t in tickers],
                         "score": scores or [1.0] * len(tickers)})


def _chequear(w: pd.DataFrame, cfg) -> None:
    c = cfg["cartera"]
    activos = w[w.bloque != "liquidez"]
    assert w.peso.sum() == pytest.approx(1, abs=1e-6)
    assert (activos.peso <= c["tope_activo"] + 1e-9).all()
    assert (activos.groupby("sector").peso.sum() <= c["tope_sector"] + 1e-9).all()
    assert (w.ticker == build.LIQUIDEZ).sum() == 1


def test_suma_1_y_topes_con_sector_cargado(cfg_cartera):
    # 4 de Energía + PAMP (6% local en Energía) → el sector se recorta a 30%
    w = build.construir(_cands([t for t, _ in CEDEARS], [3, 3, 2, 2, 1, 1, 1, 1]), cfg_cartera)
    _chequear(w, cfg_cartera)
    por_sector = w[w.bloque != "liquidez"].groupby("sector").peso.sum()
    assert por_sector["Energia"] == pytest.approx(0.30)
    assert (w.peso <= w.peso_objetivo + 1e-12)[w.bloque == "cedear"].all()   # nunca se redistribuye
    liq = w.set_index("ticker").loc[build.LIQUIDEZ]
    assert liq.peso > 0 and "tope sector Energia" in liq.motivo


def test_un_solo_ticker_aprobado(cfg_cartera):
    w = build.construir(_cands(["AAPL"]), cfg_cartera).set_index("ticker")
    _chequear(w.reset_index(), cfg_cartera)
    assert w.at["AAPL", "peso"] == pytest.approx(0.10)                  # 80% objetivo → tope 10%
    assert w.at[build.LIQUIDEZ, "peso"] == pytest.approx(0.70)
    assert w.at[build.LIQUIDEZ, "motivo"] == "tope activo 70.0%"
    assert w.loc[["GGAL", "PAMP", "TXAR", "LOMA"], "peso"].tolist() == pytest.approx([0.07, 0.06, 0.04, 0.03])


def test_sin_aprobados_todo_a_liquidez(cfg_cartera):
    w = build.construir(_cands([]), cfg_cartera).set_index("ticker")
    assert w.at[build.LIQUIDEZ, "peso"] == pytest.approx(0.80)
    assert w.at[build.LIQUIDEZ, "motivo"] == "sin CEDEARs aprobados"


def test_topes_endurecidos_por_parametro(cfg_cartera):
    w = build.construir(_cands([t for t, _ in CEDEARS]), cfg_cartera, tope_activo=0.08, tope_sector=0.24)
    activos = w[w.bloque != "liquidez"]
    assert activos.peso.max() <= 0.08 + 1e-9
    assert activos.groupby("sector").peso.sum().max() <= 0.24 + 1e-9


def test_score_absoluto_upside_por_confianza(cfg_cartera):
    c = pd.DataFrame({"heat": [80.0, 40.0, 50.0], "upside": [0.5, 1.8, 0.3], "p_subvaluada": [0.8, 1.0, None]})
    # val = clip(upside, 0, 1) × P; upside > 100% se recorta a 1; sin P (sin MC) → 0
    assert build.componente_valuacion(c).tolist() == pytest.approx([0.4, 1.0, 0.0])
    assert build.score(c, cfg_cartera).tolist() == pytest.approx([0.5 * 0.8 + 0.5 * 0.4, 0.5 * 0.4 + 0.5, 0.25])
    assert build.prioridad(c).tolist() == pytest.approx(build.score(c, cfg_cartera).tolist())  # sin 4a coinciden


def test_score_no_depende_de_los_otros_candidatos(cfg_cartera):
    a = pd.DataFrame({"heat": [70.0], "upside": [0.25], "p_subvaluada": [0.6]})
    otros = pd.DataFrame({"heat": [10.0, 95.0], "upside": [3.0, 0.11], "p_subvaluada": [0.99, 0.2]})
    solo = build.score(a, cfg_cartera).iloc[0]
    assert build.score(pd.concat([a, otros], ignore_index=True), cfg_cartera).iloc[0] == pytest.approx(solo)
    assert build.score(pd.concat([otros, a], ignore_index=True), cfg_cartera).iloc[-1] == pytest.approx(solo)


# ── etapa 6: puente con R y endurecimiento de topes ──────────────────────────

import json
from pathlib import Path

import numpy as np

import pipeline
from adapters import risk_r


def _precios_usd(tickers: list[str], n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2023-01-02", periods=n)
    p = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n, len(tickers) + 1)), axis=0)),
                     index=idx, columns=tickers + ["MERVAL"])
    p.iloc[5, 0] = np.nan                                   # feriado de una plaza
    return p


def test_preparar_precios_liquidez_constante_y_ventana():
    pesos = pd.DataFrame({"ticker": ["AAPL", "KO", "LIQUIDEZ"], "peso": [0.4, 0.4, 0.2]})
    p = risk_r.preparar_precios(pesos, _precios_usd(["AAPL", "KO"]), anios=1)
    assert list(p.columns) == ["AAPL", "KO", "LIQUIDEZ", "MERVAL"]
    assert (p.LIQUIDEZ == 1.0).all() and not p.isna().any().any()
    assert p.index.min() >= p.index.max() - pd.DateOffset(years=1)


def test_etapa_6_endurece_topes_hasta_entrar_en_el_perfil(cfg_cartera, tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _precios_usd([t for t, _ in CEDEARS]).to_parquet(run_dir / "prices_usd.parquet")
    monkeypatch.setattr(pipeline, "candidatos", lambda rd, cfg: _cands([t for t, _ in CEDEARS]))
    # R falso: la vol cae con la liquidez; perfil moderado = vol máx 25%
    def fake_run(pesos, precios, cfg, d):
        liq = float(pesos.loc[pesos.ticker == "LIQUIDEZ", "peso"].iloc[0])
        return {"cartera": {"Volatilidad_anualizada": 0.40 * (1 - liq), "Max_drawdown": -0.10}}
    monkeypatch.setattr(risk_r, "run", fake_run)

    pipeline.etapa_6(cfg_cartera, run_dir)
    riesgo = json.loads((run_dir / "risk.json").read_text(encoding="utf-8"))
    its = riesgo["iteraciones"]
    assert riesgo["dentro_del_perfil"] and its[-1]["dentro_del_perfil"] and len(its) > 1
    assert not any(i["dentro_del_perfil"] for i in its[:-1])
    assert its[1]["tope_activo"] == pytest.approx(0.10 * 0.8) and its[1]["tope_sector"] == pytest.approx(0.30 * 0.8)
    w = pd.read_csv(run_dir / "weights.csv")
    assert w.peso.sum() == pytest.approx(1, abs=1e-6)
    assert w[w.bloque == "cedear"].peso.max() <= its[-1]["tope_activo"] + 1e-9
    local = w[w.bloque == "local"].set_index("ticker").peso                  # el bloque local no se endurece
    assert local[["GGAL", "PAMP", "TXAR", "LOMA"]].tolist() == pytest.approx([0.07, 0.06, 0.04, 0.03])


def test_etapa_6_corta_en_max_iteraciones(cfg_cartera, tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _precios_usd([t for t, _ in CEDEARS]).to_parquet(run_dir / "prices_usd.parquet")
    monkeypatch.setattr(pipeline, "candidatos", lambda rd, cfg: _cands(["AAPL"]))
    monkeypatch.setattr(risk_r, "run", lambda *a: {"cartera": {"Volatilidad_anualizada": 0.9, "Max_drawdown": -0.5}})
    pipeline.etapa_6(cfg_cartera, run_dir)
    riesgo = json.loads((run_dir / "risk.json").read_text(encoding="utf-8"))
    assert not riesgo["dentro_del_perfil"]
    assert len(riesgo["iteraciones"]) == cfg_cartera["riesgo"]["max_iteraciones"] + 1


@pytest.mark.skipif(not Path(pipeline.config_mod.cargar()["riesgo"]["rscript"]).exists(), reason="sin R")
def test_puente_r_real(cfg_cartera, tmp_path):
    """Integración con Rscript (sin red): métricas por activo, cartera y MERVAL."""
    pesos = pd.DataFrame({"ticker": ["AAPL", "KO", "LIQUIDEZ"], "peso": [0.5, 0.3, 0.2]})
    r = risk_r.run(pesos, _precios_usd(["AAPL", "KO"]), cfg_cartera, tmp_path / "r")
    assert [a["Activo"] for a in r["activos"]] == ["AAPL", "KO", "LIQUIDEZ"]
    assert r["pesos"] == pytest.approx({"AAPL": 0.5, "KO": 0.3, "LIQUIDEZ": 0.2})
    vols = {a["Activo"]: a["Volatilidad_anualizada"] for a in r["activos"]}
    assert 0 < r["cartera"]["Volatilidad_anualizada"] < max(vols.values())
    assert r["merval"]["Volatilidad_anualizada"] > 0 and r["equity"][0]["Cartera"] == 1
