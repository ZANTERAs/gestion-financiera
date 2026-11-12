"""Etapa 5: construcción de cartera con topes duros y liquidez explícita."""
from __future__ import annotations

import dataclasses

import pandas as pd
import pytest

from portfolio import build

# Sectores con nombres de Yahoo. PAMP va en Energy a propósito (Yahoo hoy dice Industrials)
# para probar que el bloque local cuenta en el tope de sector.
LOCALES = [("GGAL", "Financial Services"), ("PAMP", "Energy"), ("TXAR", "Basic Materials"), ("LOMA", "Basic Materials")]
CEDEARS = [("XOM", "Energy"), ("CVX", "Energy"), ("BP", "Energy"), ("TTE", "Energy"),
           ("AAPL", "Technology"), ("MSFT", "Technology"), ("JPM", "Financial Services"), ("KO", "Consumer Defensive")]
SECTORES = pd.Series(dict(LOCALES + CEDEARS))


@pytest.fixture
def cfg_cartera(cfg):
    """Config real (bloque local 20%, topes 10%/30%) con un universo que incluye los locales."""
    filas = [[t, t, 1, None, "cedear", "US", "US", False, False, None, None] for t, _ in CEDEARS]
    filas += [[t, f"{t}.BA", 1, None, "local", "AR", "AR", True, False, None, None] for t, _ in LOCALES]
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
    w = build.construir(_cands([t for t, _ in CEDEARS], [3, 3, 2, 2, 1, 1, 1, 1]), cfg_cartera, SECTORES)
    _chequear(w, cfg_cartera)
    por_sector = w[w.bloque != "liquidez"].groupby("sector").peso.sum()
    assert por_sector["Energy"] == pytest.approx(0.30)
    assert (w.peso <= w.peso_objetivo + 1e-12)[w.bloque == "cedear"].all()   # nunca se redistribuye
    liq = w.set_index("ticker").loc[build.LIQUIDEZ]
    assert liq.peso > 0 and "tope sector Energy" in liq.motivo


def test_un_solo_ticker_aprobado(cfg_cartera):
    w = build.construir(_cands(["AAPL"]), cfg_cartera, SECTORES).set_index("ticker")
    _chequear(w.reset_index(), cfg_cartera)
    assert w.at["AAPL", "peso"] == pytest.approx(0.10)                  # 80% objetivo → tope 10%
    assert w.at[build.LIQUIDEZ, "peso"] == pytest.approx(0.70)
    assert w.at[build.LIQUIDEZ, "motivo"] == "tope activo 70.0%"
    assert w.loc[["GGAL", "PAMP", "TXAR", "LOMA"], "peso"].tolist() == pytest.approx([0.07, 0.06, 0.04, 0.03])


def test_sin_aprobados_todo_a_liquidez(cfg_cartera):
    w = build.construir(_cands([]), cfg_cartera, SECTORES).set_index("ticker")
    assert w.at[build.LIQUIDEZ, "peso"] == pytest.approx(0.80)
    assert w.at[build.LIQUIDEZ, "motivo"] == "sin CEDEARs aprobados"


def test_topes_endurecidos_por_parametro(cfg_cartera):
    w = build.construir(_cands([t for t, _ in CEDEARS]), cfg_cartera, SECTORES, tope_activo=0.08, tope_sector=0.24)
    activos = w[w.bloque != "liquidez"]
    assert activos.peso.max() <= 0.08 + 1e-9
    assert activos.groupby("sector").peso.sum().max() <= 0.24 + 1e-9


def test_score_absoluto_upside_por_confianza(cfg_cartera):
    c = pd.DataFrame({"heat": [80.0, 40.0, 50.0], "upside": [0.5, 1.8, 0.3], "p_subvaluada": [0.8, 1.0, 0.5]})
    # val = clip(upside, 0, 1) × P; upside > 100% se recorta a 1; sin MC la etapa 3 imputa P = 0,5
    assert build.componente_valuacion(c).tolist() == pytest.approx([0.4, 1.0, 0.15])
    assert build.score(c, cfg_cartera).tolist() == pytest.approx([0.5 * 0.8 + 0.5 * 0.4, 0.5 * 0.4 + 0.5, 0.325])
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


def _fundamentals(run_dir) -> None:
    pd.DataFrame({"ticker": SECTORES.index, "underlying": SECTORES.index, "sector": SECTORES.values,
                  "sector_yahoo": SECTORES.values, "industria": None}).to_parquet(run_dir / "fundamentals.parquet")


def _spy(n: int = 400) -> pd.Series:
    return pd.Series(np.linspace(100, 120, n), index=pd.bdate_range("2023-01-02", periods=n))


def _riesgo_falso(vol: float, dd: float) -> dict:
    """Lo mínimo de risk.json que usa la etapa 6: métricas de la cartera y curvas de equity."""
    idx = pd.bdate_range("2023-01-02", periods=300)
    eq = np.cumprod(1 + np.random.default_rng(1).normal(0.0015, 0.01, (300, 3)), axis=0)
    return {"cartera": {"Volatilidad_anualizada": vol, "Max_drawdown": dd}, "rf_anual": 0.045,
            "equity": [{"fecha": f"{d:%Y-%m-%d}", "Cartera": a, "Benchmark": b, "MERVAL": c}
                       for d, (a, b, c) in zip(idx, eq)]}


def test_significancia_del_backtest():
    r = _riesgo_falso(0.2, -0.1)
    sig = risk_r.significancia(r, anios=3, n_pruebas=5)
    c = sig["series"]["Cartera"]
    exceso = pd.DataFrame(r["equity"]).Cartera.pct_change().dropna() - (1.045 ** (1 / 252) - 1)
    sr = exceso.mean() / exceso.std() * np.sqrt(252)
    assert set(sig["series"]) == {"Cartera", "Benchmark", "MERVAL"} and sig["n_pruebas"] == 5
    assert c["sharpe_iid"] == pytest.approx(sr) and c["n_obs"] == 299 and sr > 0
    assert c["t"] == pytest.approx(sr * np.sqrt(299 / 252))
    assert c["p_ajustado"] > c["p_simple"] and c["sharpe_ajustado"] < c["sharpe_iid"]
    assert c["exceso_anual"] == pytest.approx(exceso.mean() * 252)
    # umbral con una prueba: 1,96 · vol / √años; contando 5 configs, más alto
    assert c["umbral_anual"] == pytest.approx(1.959964 * c["vol_anual"] / np.sqrt(3), rel=1e-5)
    assert c["umbral_anual_n"] == pytest.approx(2.575829 * c["vol_anual"] / np.sqrt(3), rel=1e-5)  # α/5 = 1%


def test_preparar_precios_corta_si_una_serie_recorta_la_ventana():
    """^MERV con 64 ruedas recortó el backtest de 3 años a 84 ruedas sin aviso (2026-11-11)."""
    pesos = pd.DataFrame({"ticker": ["AAPL", "KO"], "peso": [0.5, 0.5]})
    precios = _precios_usd(["AAPL", "KO"])
    precios.iloc[:300, precios.columns.get_loc("MERVAL")] = np.nan
    with pytest.raises(ValueError, match="MERVAL"):
        risk_r.preparar_precios(pesos, precios, _spy(), 0.045, anios=1)


def test_preparar_precios_liquidez_a_tasa_libre_y_ventana():
    pesos = pd.DataFrame({"ticker": ["AAPL", "KO", "LIQUIDEZ"], "peso": [0.4, 0.4, 0.2]})
    p = risk_r.preparar_precios(pesos, _precios_usd(["AAPL", "KO"]), _spy(), rf_anual=0.045, anios=1)
    assert list(p.columns) == ["AAPL", "KO", "LIQUIDEZ", "MERVAL", "GLOBAL"]
    assert not p.isna().any().any()
    assert p.index.min() >= p.index.max() - pd.DateOffset(years=1)
    r = p.LIQUIDEZ.pct_change().iloc[1:]
    assert np.allclose(r, 1.045 ** (1 / 252) - 1)                 # misma tasa por rueda que el Sharpe de R


def test_etapa_6_endurece_topes_hasta_entrar_en_el_perfil(cfg_cartera, tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _precios_usd([t for t, _ in CEDEARS]).to_parquet(run_dir / "prices_usd.parquet")
    _fundamentals(run_dir)
    monkeypatch.setattr(pipeline, "candidatos", lambda rd, cfg, fast=False: _cands([t for t, _ in CEDEARS]))
    # R falso: la vol cae con la liquidez; perfil moderado = vol máx 25%
    def fake_run(pesos, precios, cfg, d):
        liq = float(pesos.loc[pesos.ticker == "LIQUIDEZ", "peso"].iloc[0])
        return _riesgo_falso(0.40 * (1 - liq), -0.10)
    monkeypatch.setattr(risk_r, "run", fake_run)

    pipeline.etapa_6(cfg_cartera, run_dir)
    riesgo = json.loads((run_dir / "risk.json").read_text(encoding="utf-8"))
    assert riesgo["significancia"]["n_pruebas"] == 1 and "Cartera" in riesgo["significancia"]["series"]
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
    _fundamentals(run_dir)
    monkeypatch.setattr(pipeline, "candidatos", lambda rd, cfg, fast=False: _cands(["AAPL"]))
    monkeypatch.setattr(risk_r, "run", lambda *a: _riesgo_falso(0.9, -0.5))
    pipeline.etapa_6(cfg_cartera, run_dir)
    riesgo = json.loads((run_dir / "risk.json").read_text(encoding="utf-8"))
    assert not riesgo["dentro_del_perfil"]
    assert len(riesgo["iteraciones"]) == cfg_cartera["riesgo"]["max_iteraciones"] + 1


@pytest.mark.skipif(not Path(pipeline.config_mod.cargar()["riesgo"]["rscript"]).exists(), reason="sin R")
def test_puente_r_real(cfg_cartera, tmp_path):
    """Integración con Rscript (sin red): métricas por activo, cartera y MERVAL."""
    pesos = pd.DataFrame({"ticker": ["AAPL", "KO", "LIQUIDEZ"], "peso": [0.5, 0.3, 0.2]})
    from core import data
    spy = _spy().to_frame("Close").assign(Open=1.0, High=1.0, Low=1.0, Volume=0.0)
    data._guardar(spy, cfg_cartera.ruta("cache") / "diario" / "SPY.parquet")
    r = risk_r.run(pesos, _precios_usd(["AAPL", "KO"]), cfg_cartera, tmp_path / "r")
    assert [a["Activo"] for a in r["activos"]] == ["AAPL", "KO", "LIQUIDEZ"]
    assert [f["activo"] for f in r["correlaciones"]] == ["AAPL", "KO"]    # LIQUIDEZ fuera de la correlación
    assert set(r["correlaciones"][0]) == {"activo", "AAPL", "KO"}
    assert r["benchmark"]["Volatilidad_anualizada"] > 0
    # Sharpe con rf 4,5%: (retorno anual − rf) aprox. / vol, distinto del Sharpe crudo
    assert r["rf_anual"] == pytest.approx(0.045)
    assert r["pesos"] == pytest.approx({"AAPL": 0.5, "KO": 0.3, "LIQUIDEZ": 0.2})
    vols = {a["Activo"]: a["Volatilidad_anualizada"] for a in r["activos"]}
    assert 0 < r["cartera"]["Volatilidad_anualizada"] < max(vols.values())
    assert r["merval"]["Volatilidad_anualizada"] > 0 and r["equity"][0]["Cartera"] == 1
    assert r["equity"][0]["Benchmark"] == 1 and r["equity"][0]["MERVAL"] == 1

    # benchmark: 20% MERVAL + 80% GLOBAL rebalanceado a fin de cada mes (como la cartera)
    p = risk_r.preparar_precios(pesos, _precios_usd(["AAPL", "KO"]), _spy(), 0.045, cfg_cartera["riesgo"]["anios_backtest"])
    w = cfg_cartera["cartera"]["bloque_local"]["peso_total"]
    cortes = [p.index[0], *p.groupby(p.index.to_period("M")).tail(1).index]
    cortes = sorted(set(cortes))
    valor = 1.0
    for a_, b_ in zip(cortes[:-1], cortes[1:]):
        valor *= w * p.at[b_, "MERVAL"] / p.at[a_, "MERVAL"] + (1 - w) * p.at[b_, "GLOBAL"] / p.at[a_, "GLOBAL"]
    assert r["equity"][-1]["Benchmark"] == pytest.approx(valor, rel=1e-9)


# ── sector de Yahoo, prima pendiente y alerta de upside ───────────────────────

def test_fundamentals_toma_el_sector_de_yahoo_y_bp_shel_comparten(cfg, tmp_path):
    from core import data
    c = cfg.ruta("cache")
    uni = pd.DataFrame([["BP", "BP", 1, "Europa", "cedear", "GB", "GB", False, False, None, None],
                        ["SHEL", "SHEL", 1, "Europa", "cedear", "GB", "GB", False, False, None, None],
                        ["AAPL", "AAPL", 1, None, "cedear", "US", "US", False, False, None, None]], columns=cfg.universo.columns)
    cfg2 = dataclasses.replace(cfg, universo=uni)
    for t, s in [("BP", "Energy"), ("SHEL", "Energy"), ("AAPL", "Technology")]:
        data._guardar({"sector": s, "currency": "USD"}, c / "info" / f"{t}.json")
    f = pipeline.fundamentals(cfg2, ["BP", "SHEL", "AAPL"]).set_index("ticker").sector
    assert f["BP"] == f["SHEL"] == "Energy" and f["AAPL"] == "Technology"
    # el tope de 30% los cuenta juntos (más PAMP en Energy en este universo de prueba)
    sect = pd.concat([f, SECTORES[[t for t, _ in LOCALES]]])
    w = build.construir(pd.DataFrame({"ticker": ["BP", "SHEL", "AAPL"], "sector": f[["BP", "SHEL", "AAPL"]].values,
                                      "score": [1.0, 1.0, 1.0]}), cfg2, sect, tope_sector=0.15)
    energia = w[w.sector == "Energy"].peso.sum()
    assert energia == pytest.approx(0.15)


@pytest.mark.skipif(not (pipeline.config_mod.RAIZ / "cache" / "info" / "BP.json").exists(), reason="sin caché real")
def test_bp_y_shel_comparten_sector_en_la_cache_real():
    from core import data
    c = pipeline.config_mod.RAIZ / "cache"
    assert data.cargar_info("BP", c)["sector"] == data.cargar_info("SHEL", c)["sector"]


def test_prima_pendiente_no_recibe_peso(cfg_cartera):
    c = _cands(["AAPL", "KO", "JPM"]).assign(prima_pendiente=[False, True, False])
    w = build.construir(c, cfg_cartera, SECTORES).set_index("ticker")
    assert w.at["KO", "peso"] == 0 and w.at["KO", "motivo"] == "prima país pendiente"
    assert w.at["AAPL", "peso"] > 0 and w.peso.sum() == pytest.approx(1)


def test_alerta_upside_mayor_a_100_con_peso(cfg_cartera):
    c = _cands(["AAPL", "KO", "JPM"]).assign(upside=[1.5, 0.4, 2.0], prima_pendiente=[False, False, True])
    w = build.construir(c, cfg_cartera, SECTORES).set_index("ticker")
    assert w.at["AAPL", "alerta"] == "revisar manualmente: upside > 100%"   # no se excluye
    assert w.at["AAPL", "peso"] > 0
    assert w.at["KO", "alerta"] == "" and w.at["JPM", "alerta"] == ""         # JPM sin peso → sin alerta


def test_sector_override_reemplaza_al_de_yahoo(cfg):
    from core import data
    uni = pd.DataFrame([["PAMP", "PAMP.BA", 1, None, "local", "AR", "AR", True, False, "Utilities", "generación eléctrica"],
                        ["GGAL", "GGAL.BA", 1, None, "local", "AR", "AR", True, False, None, None]],
                       columns=cfg.universo.columns)
    cfg2 = dataclasses.replace(cfg, universo=uni)
    for und, s in [("PAMP.BA", "Industrials"), ("GGAL.BA", "Financial Services")]:
        data._guardar({"sector": s, "industry": "Banks - Regional"} if und == "GGAL.BA" else {"sector": s},
                      cfg.ruta("cache") / "info" / f"{und}.json")
    f = pipeline.fundamentals(cfg2, ["PAMP.BA", "GGAL.BA"]).set_index("ticker")
    assert f.at["PAMP", "sector"] == "Utilities" and f.at["PAMP", "sector_yahoo"] == "Industrials"
    assert f.at["GGAL", "sector"] == f.at["GGAL", "sector_yahoo"] == "Financial Services"
    assert f.at["GGAL", "industria"] == "Banks - Regional" and pd.isna(f.at["PAMP", "industria"])


def test_override_pamp_en_universe_real():
    u = pipeline.config_mod.cargar().universo.set_index("cedear")
    assert u.at["PAMP", "sector_override"] == "Utilities" and "Industrials" in u.at["PAMP", "motivo_override"]


# ── histéresis y banda sin operación ──────────────────────────────────────────

def _ranking(n: int, **cambios) -> pd.DataFrame:
    """n elegibles con prioridad decreciente (puesto i+1) y upside 20%; `cambios` = {ticker: (upside, puesto)}."""
    filas = [{"ticker": f"T{i:02d}", "elegible": True, "upside": 0.20, "prioridad": 1 - i / 100, "motivo": ""}
             for i in range(1, n + 1)]
    df = pd.DataFrame(filas)
    for t, (up, puesto) in cambios.items():
        df.loc[len(df)] = {"ticker": t, "elegible": True, "upside": up, "prioridad": 1 - (puesto - 0.5) / 100, "motivo": ""}
    return df


def test_en_cartera_con_upside_7_y_puesto_12_se_queda_y_uno_nuevo_igual_no_entra(cfg):
    df = _ranking(20, X=(0.07, 12))
    sel, salen, _ = build.seleccionar(df, ["X"], cfg)
    assert "X" in sel and len(sel) == 10 and not salen
    sel, _, no_entran = build.seleccionar(df, [], cfg)
    assert "X" not in sel and sel == [f"T{i:02d}" for i in range(1, 11)]
    assert "X" not in no_entran                                   # con upside 7% ni siquiera es aprobado


def test_salen_con_motivo_y_entran_por_prioridad(cfg):
    df = _ranking(20, BAJO=(0.04, 2), LEJOS=(0.30, 17))
    df.loc[len(df)] = {"ticker": "VIEJO", "elegible": False, "upside": float("nan"), "prioridad": float("nan"),
                       "motivo": "estados de 2024-12 (21 meses)"}
    sel, salen, no_entran = build.seleccionar(df, ["BAJO", "LEJOS", "VIEJO", "T03", "DESAPARECIDO"], cfg)
    assert salen == {"BAJO": "upside mediana +4.0% < permanencia 5%",
                     "DESAPARECIDO": "sin valuación en esta corrida",
                     "LEJOS": "puesto 17 por prioridad > top 15 de permanencia",
                     "VIEJO": "estados de 2024-12 (21 meses)"}
    assert sel[:3] == ["T01", "T02", "T03"] and len(sel) == 10    # T03 se queda; los nuevos llenan por prioridad
    assert no_entran["T11"].startswith("aprobado, puesto 11")


def test_la_cartera_nunca_pasa_de_n_posiciones(cfg):
    df = _ranking(30)
    previas = [f"T{i:02d}" for i in range(5, 18)]                  # 13 posiciones que cumplen permanencia
    for n in (1, 5, 10, 12):
        cfg["cartera"]["n_posiciones"] = n
        sel, _, _ = build.seleccionar(df, previas, cfg)
        assert len(sel) == n
    cfg["cartera"]["n_posiciones"] = 10


def test_cambio_de_medio_punto_no_se_ejecuta(cfg_cartera):
    cands = _cands(["AAPL", "MSFT", "KO", "XOM"], [1.0, 1.0, 1.0, 1.0])     # 20% objetivo → tope 10% cada uno
    previos = pd.Series({"AAPL": 0.095, "MSFT": 0.085, "KO": 0.10})
    w = build.construir(cands, cfg_cartera, SECTORES, previos=previos).set_index("ticker")
    _chequear(w.reset_index(), cfg_cartera)
    assert w.at["AAPL", "peso"] == pytest.approx(0.095)           # +0,5 pp: no se ejecuta, va a liquidez
    assert "sin operación (banda)" in w.at["AAPL", "motivo"]
    assert w.at["MSFT", "peso"] == pytest.approx(0.10)            # +1,5 pp: se ejecuta
    assert w.at["XOM", "peso"] == pytest.approx(0.10)             # nuevo
    sin_banda = build.construir(cands, cfg_cartera, SECTORES).set_index("ticker")
    assert w.at[build.LIQUIDEZ, "peso"] == pytest.approx(sin_banda.at[build.LIQUIDEZ, "peso"] + 0.005)
    assert w.at[build.LIQUIDEZ, "motivo"].endswith("banda sin operación +0.5%")


def test_la_banda_respeta_los_topes(cfg_cartera):
    cands = _cands(["AAPL", "MSFT", "KO"], [1.0, 1.0, 1.0])
    w = build.construir(cands, cfg_cartera, SECTORES, tope_activo=0.08,                    # etapa 6 endureció
                        previos=pd.Series({"AAPL": 0.085})).set_index("ticker")
    assert w.at["AAPL", "peso"] == pytest.approx(0.08)


def test_cambios_y_rotacion():
    ant = pd.DataFrame({"ticker": ["A", "B", "C", "GGAL", build.LIQUIDEZ], "bloque": ["cedear"] * 3 + ["local", "liquidez"],
                        "peso": [0.40, 0.30, 0.10, 0.10, 0.10]})
    hoy = pd.DataFrame({"ticker": ["A", "C", "D", "GGAL", build.LIQUIDEZ], "bloque": ["cedear"] * 3 + ["local", "liquidez"],
                        "peso": [0.405, 0.20, 0.25, 0.10, 0.045]})
    t = build.cambios(ant, hoy, 0.01).set_index("ticker")
    assert t.tipo.to_dict() == {"A": "igual", "B": "sale", "C": "cambia", "D": "entra", "GGAL": "igual",
                                build.LIQUIDEZ: "cambia"}
    assert build.cambios(ant, ant, 0.0).tipo.eq("igual").all()      # banda 0: sin Δ no hay cambio
    assert t.delta.abs().sum() / 2 == pytest.approx(0.355)          # (0,005 + 0,30 + 0,10 + 0,25 + 0,055) / 2
