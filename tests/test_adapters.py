"""Tests de las etapas 2 (heat) y 3 (valuación) con caché sintética."""
from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

import pipeline
from adapters import heat, importar_vendor, valuation
from core import data
from tests.conftest import ohlcv_sintetico

BASE_INFO = {
    "currency": "USD", "beta": 1.0, "sharesOutstanding": 1e9, "totalDebt": 0, "totalCash": 0,
    "recommendationMean": 2.0, "numberOfAnalystOpinions": 10, "revenueGrowth": 0.2,
    "earningsGrowth": 0.2, "profitMargins": 0.25, "sector": "Technology",
}


def _estados(ocf: float, capex: float, ebitda: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    col = pd.Timestamp("2025-12-31")
    cf = pd.DataFrame({col: [ocf, capex]}, index=["Operating Cash Flow", "Capital Expenditure"])
    return cf, pd.DataFrame({col: [ebitda]}, index=["EBITDA"])


@pytest.fixture
def cache_sintetico(cfg):
    """Caché como la dejaría la etapa 1, para AAPL (barata), BAS.DE (cara, EUR) y ROTO (estados en TWD)."""
    c = cfg.ruta("cache")
    casos = {
        # underlying: (info extra, (ocf, capex, ebitda), precio base, seed)
        "AAPL": ({"currentPrice": 100.0, "trailingEps": 5.0, "bookValue": 20.0, "pegRatio": 0.9,
                  "targetMeanPrice": 130.0}, (20e9, -5e9, 30e9), 100, 1),
        "BAS.DE": ({"currency": "EUR", "currentPrice": 50.0, "trailingEps": 0.5, "bookValue": 5.0,
                    "pegRatio": 4.5, "targetMeanPrice": 45.0}, (1e8, -5e7, 2e8), 50, 2),
        "ROTO": ({"financialCurrency": "TWD", "currentPrice": 40.0, "trailingEps": 30.0, "bookValue": 200.0,
                  "pegRatio": 1.5, "targetMeanPrice": 50.0}, (5e11, -1e11, 8e11), 40, 3),
    }
    for und, (extra, est, base, seed) in casos.items():
        data._guardar({**BASE_INFO, **extra}, c / "info" / f"{und}.json")
        cf, fin = _estados(*est)
        data._guardar(cf, c / "estados" / f"{und}_cashflow.parquet")
        data._guardar(fin, c / "estados" / f"{und}_financials.parquet")
        data._guardar(ohlcv_sintetico(base=base, seed=seed), c / "diario" / f"{und}.parquet")
        data._guardar(pd.DataFrame({"Dividends": pd.Series(dtype=float)}), c / "dividendos" / f"{und}.parquet")
    fx_eur = ohlcv_sintetico(seed=9) * 0 + 1.1
    data._guardar(fx_eur.assign(Volume=0.0), c / "diario" / "EURUSD=X.parquet")
    return c


# ── etapa 2 ───────────────────────────────────────────────────────────────────

def test_heat_puntua_y_rankea_con_simbolo_byma(cfg, cache_sintetico):
    df = heat.run(["AAPL", "BAS", "ROTO"], cfg)
    f = df.set_index("ticker")
    assert f.at["AAPL", "valuacion"] > f.at["BAS", "valuacion"]   # PEG 0,9 vs 4,5
    assert f.at["AAPL", "analistas"] > f.at["BAS", "analistas"]   # target +30% vs −10%
    assert df.heat.is_monotonic_decreasing
    assert set(df.ticker) == {"AAPL", "BAS", "ROTO"}       # símbolos BYMA, no "BAS.DE"
    assert df.loc[df.ticker == "BAS", "underlying"].item() == "BAS.DE"
    assert df["rank"].tolist() == [1, 2, 3]
    assert np.allclose(df.heat, df[["valuacion", "analistas", "earnings", "momentum", "tecnico"]].sum(axis=1), atol=0.02)


def test_heat_coincide_con_heat_finder_directo(cfg, cache_sintetico):
    """El adaptador no altera el cálculo: mismo resultado que llamar al repo a mano."""
    hf = importar_vendor("heat", "cedear_portfolio_ai")
    c = cfg.ruta("cache")
    unds = ["AAPL", "BAS.DE", "ROTO"]
    cierres = data.cierres(unds, c)
    cierres = cierres[cierres.index > cierres.index.max() - pd.Timedelta(days=365)]
    esperado = hf.compute_all_scores({u: data.cargar_info(u, c) for u in unds}, hf.compute_price_metrics(cierres))
    df = heat.run(["AAPL", "BAS", "ROTO"], cfg).set_index("underlying")
    assert np.allclose(df.loc[esperado.index, "heat"], esperado["total"])


# ── etapa 3 ───────────────────────────────────────────────────────────────────

def test_valuacion_filtra_y_convierte_a_usd(cfg, cache_sintetico):
    df = valuation.run(["AAPL", "BAS", "ROTO"], cfg).set_index("ticker")

    assert df.at["AAPL", "pasa"] and df.at["AAPL", "upside"] >= 0.10
    assert not df.at["BAS", "pasa"] and "bajo umbral" in df.at["BAS", "motivo"]
    assert not df.at["ROTO", "pasa"] and "TWD" in df.at["ROTO", "motivo"]

    assert df.at["BAS", "precio"] == pytest.approx(50 * 1.1)            # EUR → USD
    bruto = importar_vendor("valuation", "fundamental_analysis").graham_number(
        data.cargar_info("BAS.DE", cfg.ruta("cache")))
    assert df.at["BAS", "graham"] == pytest.approx(bruto * 1.1)
    assert df.at["AAPL", "upside"] == pytest.approx(df.at["AAPL", "composite_mediana"] / df.at["AAPL", "precio"] - 1)


@pytest.mark.parametrize("composite,iv,pasa", [
    (115.0, [50.0] * 10, True),               # upside 15%, P(sub)=0 → pasa (sólo decide el upside)
    (105.0, [110.0] * 10, False),             # upside 5%, P(sub)=1 → no pasa: P ya no es una vía
    (110.0, [50.0] * 10, True),               # upside exactamente 10% → pasa (≥)
    (109.0, [110.0] * 6 + [50.0] * 4, False), # justo debajo del umbral
])
def test_regla_del_filtro(cfg, cache_sintetico, monkeypatch, composite, iv, pasa):
    fa = importar_vendor("valuation", "fundamental_analysis")
    iv = np.array(iv)
    monkeypatch.setattr(fa, "valuate", lambda *a, **k: {
        "current_price": 100.0, "composite": composite, "dcf_val": composite, "graham": None, "ddm_val": None,
        "ev_val": composite, "wacc": 0.09, "mc": {"iv": iv, "p10": 1.0, "p50": 1.0, "p90": 1.0}})
    fila = valuation.valuar_uno("AAPL", cfg)
    assert fila["pasa"] is pasa
    assert fila["p_subvaluada"] == pytest.approx((iv > 100).mean())


def test_error_en_un_ticker_no_corta_la_etapa(cfg, cache_sintetico):
    (cfg.ruta("cache") / "estados" / "AAPL_cashflow.parquet").unlink()
    df = valuation.run(["AAPL", "BAS"], cfg).set_index("ticker")
    assert not df.at["AAPL", "pasa"] and df.at["AAPL", "motivo"].startswith("error")
    assert "bajo umbral" in df.at["BAS", "motivo"]


# ── etapas 2-3 en el pipeline ─────────────────────────────────────────────────

def test_etapas_2_y_3_registran_excluidos_por_etapa(cfg, cache_sintetico):
    run_dir = cfg.ruta("runs") / "x"
    pipeline.etapa_0(cfg, run_dir)
    pipeline.actualizar_run(run_dir, etapa="1", excluidos={"ROTO": {"etapa": "1", "motivo": "test"}})

    pipeline.etapa_2(cfg, run_dir)
    assert set(pd.read_parquet(run_dir / "heat_scores.parquet").ticker) == {"AAPL", "BAS"}
    pipeline.fundamentals(cfg, ["AAPL", "BAS.DE", "ROTO"]).to_parquet(run_dir / "fundamentals.parquet")
    pipeline.etapa_3(cfg, run_dir)
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert run["excluidos"]["BAS"]["etapa"] == "3"
    assert run["excluidos"]["ROTO"]["etapa"] == "1"
    assert "AAPL" not in run["excluidos"] and run["top_pronostico"] == ["AAPL"]

    # embudo: un aprobado sin lugar en la cartera queda registrado con motivo y no llega a la cartera
    cfg["cartera"]["n_posiciones"] = 0
    pipeline.etapa_3(cfg, run_dir)
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert run["top_pronostico"] == [] and "sin lugar: 0 posiciones" in run["excluidos"]["AAPL"]["motivo"]
    assert pipeline.candidatos(run_dir, cfg).empty
    cfg["cartera"]["n_posiciones"] = 10

    # re-correr la 2 después de la 3 no arrastra exclusiones de la 3 (idempotente)
    pipeline.etapa_2(cfg, run_dir)
    assert set(pd.read_parquet(run_dir / "heat_scores.parquet").ticker) == {"AAPL", "BAS"}


# ── piso de WACC, prima país y guarda del DCF ─────────────────────────────────

def _con_info(cfg, und: str, **extra) -> None:
    c = cfg.ruta("cache")
    data._guardar({**data.cargar_info(und, c), **extra}, c / "info" / f"{und}.json")


def _con_dividendos(cfg, und: str, monto: float, anios: int = 2) -> None:
    """Un pago anual de `monto` un mes antes del último precio, repetido `anios` años (2 = recurrente)."""
    c = cfg.ruta("cache")
    ultimo = data.cargar_diario(und, c).index.max()
    fechas = pd.DatetimeIndex([ultimo - pd.Timedelta(days=30 + 365 * k) for k in range(anios)])
    data._guardar(pd.DataFrame({"Dividends": monto}, index=fechas), c / "dividendos" / f"{und}.parquet")


def test_ddm_usa_los_dividendos_pagados_de_la_cache(cfg, cache_sintetico):
    _con_info(cfg, "AAPL", dividendRate=4.0)                 # forward de Yahoo: ya no se usa
    assert valuation.valuar_uno("AAPL", cfg)["ddm"] is None
    _con_dividendos(cfg, "AAPL", 4.0)
    assert valuation.valuar_uno("AAPL", cfg)["ddm"] > 0


def test_ddm_no_recurrente_queda_en_na_con_nota(cfg, cache_sintetico):
    _con_dividendos(cfg, "AAPL", 4.0, anios=1)              # pago único, como CAAP
    fila = valuation.valuar_uno("AAPL", cfg)
    assert fila["ddm"] is None and fila["nota_modelos"] == "DDM: dividendo no recurrente"
    fin = valuation.valuar_uno("AAPL", cfg, industria="Banks - Regional")
    assert fin["nota_modelos"] == "DCF y EV/EBITDA: no aplica a financieras; DDM: dividendo no recurrente"


def test_ddm_no_depende_del_dia_en_que_se_corre(cfg, cache_sintetico, monkeypatch):
    """Misma caché con --fecha 2026-10-03: el DDM es el mismo corrida hoy o dentro de un mes (as_of = último precio)."""
    c, run_dir = cfg.ruta("cache"), cfg.ruta("runs") / "2026-10-03"
    pipeline.etapa_0(cfg, run_dir)
    pipeline.etapa_2(cfg, run_dir)
    pipeline.fundamentals(cfg, ["AAPL", "BAS.DE", "ROTO"]).to_parquet(run_dir / "fundamentals.parquet")
    diario = data.cargar_diario("AAPL", c)
    diario.index = pd.bdate_range(end="2026-10-02", periods=len(diario))
    data._guardar(diario, c / "diario" / "AAPL.parquet")
    # con as_of = hoy + 1 mes el pago del 2025-10-20 saldría de la ventana de 12 meses
    pagos = pd.DatetimeIndex(["2024-10-20", "2025-01-20", "2025-04-20", "2025-07-20",       # año previo: recurrente
                              "2025-10-20", "2026-01-20", "2026-04-20", "2026-07-20"])
    data._guardar(pd.DataFrame({"Dividends": 1.0}, index=pagos), c / "dividendos" / "AAPL.parquet")
    monkeypatch.setattr(pipeline, "commits_submodules", lambda raiz: {})
    monkeypatch.setattr(pipeline.config_mod, "cargar", lambda ruta: cfg)
    fa = importar_vendor("valuation", "fundamental_analysis")

    filas = []
    for hoy in (date(2026, 10, 9), date(2026, 11, 9)):
        class Hoy(date):
            @classmethod
            def today(cls):
                return hoy
        for mod in (fa, valuation, pipeline):
            monkeypatch.setattr(mod, "date", Hoy)
        pipeline.main(["--only", "3", "--fecha", "2026-10-03"])
        filas.append(pd.read_parquet(run_dir / "valuation.parquet").set_index("ticker").loc["AAPL"])
    hoy_, en_un_mes = filas
    esperado = fa.ddm_valuation(data.cargar_info("AAPL", c), hoy_.wacc_usado, data.cargar_dividendos("AAPL", c),
                                date(2026, 10, 2))
    assert hoy_.as_of == pd.Timestamp("2026-10-02")
    assert hoy_.ddm == en_un_mes.ddm == pytest.approx(esperado) and esperado > 0


def test_beta_negativa_usa_el_piso(cfg, cache_sintetico):
    _con_info(cfg, "AAPL", beta=-0.5)
    fila = valuation.valuar_uno("AAPL", cfg)
    assert fila["wacc_auto"] < 0.03                       # CAPM con beta negativa
    assert fila["wacc_usado"] == cfg["valuacion"]["wacc_min"] == 0.07
    assert fila["wacc_ajustado"] and fila["dcf_aplica"]


def test_beta_normal_no_se_ajusta(cfg, cache_sintetico):
    fila = valuation.valuar_uno("AAPL", cfg)              # beta 1 → WACC ≈ 8,1%
    assert fila["wacc_usado"] == fila["wacc_auto"] > 0.07
    assert not fila["wacc_ajustado"]


def test_wacc_cerca_del_crecimiento_terminal_anula_el_dcf(cfg, cache_sintetico):
    fa = importar_vendor("valuation", "fundamental_analysis")
    cfg["valuacion"]["wacc_min"] = 0.0                    # sin piso, para poder acercarse
    _con_info(cfg, "AAPL", beta=0.01)                     # WACC ≈ 4,3%: a 1,8 pp del terminal (beta 0 el repo la toma como 1)
    fila = valuation.valuar_uno("AAPL", cfg)
    assert fila["wacc_usado"] - fa.TERMINAL_GROWTH < 0.03
    assert not fila["dcf_aplica"] and fila["dcf"] is None and fila["mc_p50"] is None
    assert fila["p_subvaluada"] == 0.5 and fila["p_imputada"]           # sin Monte Carlo → P neutra
    restantes = [m for m in (fila["graham"], fila["ddm"], fila["ev_ebitda"]) if m is not None]
    assert fila["composite_media"] == pytest.approx(sum(restantes) / len(restantes))


def test_prima_pais_se_suma_antes_del_piso(cfg, cache_sintetico):
    cfg["valuacion"]["prima_pais"] = {"AR": {"valor": 0.05, "fecha": date.today(), "fuente": "test"}}
    _con_info(cfg, "ROTO", beta=1.0)                      # ROTO está marcado pais=AR
    fila = valuation.valuar_uno("ROTO", cfg)
    assert fila["wacc_usado"] == pytest.approx(fila["wacc_auto"] + 0.05)
    _con_info(cfg, "ROTO", beta=-2.0)                     # auto + prima sigue bajo el piso
    fila = valuation.valuar_uno("ROTO", cfg)
    assert fila["wacc_auto"] + 0.05 < 0.07 and fila["wacc_usado"] == 0.07


def test_prima_pais_vacia_corta_la_etapa(cfg, cache_sintetico):
    cfg["valuacion"]["prima_pais"] = {"AR": {"valor": None, "fecha": date.today(), "fuente": "test"}}
    with pytest.raises(ValueError, match=r"prima_pais\[AR\] sin valor"):
        valuation.run(["AAPL"], cfg)                      # no se traga como error de un ticker


def test_prima_pais_vieja_avisa(caplog):
    v = {"prima_pais": {"AR": {"valor": 0.06, "fecha": "2026-01-01", "fuente": "x"}}}
    assert valuation.primas_vigentes(v, hoy=date(2026, 1, 31)) == {"AR": 0.06}
    assert "actualizarla" not in caplog.text
    valuation.primas_vigentes(v, hoy=date(2026, 2, 1))
    assert "actualizarla" in caplog.text
    caplog.clear()
    assert valuation.primas_vigentes({"prima_pais": {"US": {"valor": 0.0}}}) == {"US": 0.0}
    assert "actualizarla" not in caplog.text            # prima 0 de mercado desarrollado no vence
    damodaran = {"prima_pais": {"BR": {"valor": 0.02, "fecha": "2026-01-05", "vence_dias": 365}}}
    valuation.primas_vigentes(damodaran, hoy=date(2026, 10, 3))         # 271 días < 365
    assert "actualizarla" not in caplog.text
    valuation.primas_vigentes(damodaran, hoy=date(2027, 1, 6))          # 366 días
    assert "actualizarla" in caplog.text


# ── tope de crecimiento y antigüedad de estados ───────────────────────────────

def test_crecimiento_topeado_por_wacc(cfg, cache_sintetico):
    _con_info(cfg, "AAPL", beta=-0.5)                     # WACC al piso 7%
    fila = valuation.valuar_uno("AAPL", cfg)
    assert fila["g_usado"] == pytest.approx(0.07 - 0.02)
    cfg["valuacion"]["crecimiento"] = 0.03                # config por debajo del tope → se respeta
    assert valuation.valuar_uno("AAPL", cfg)["g_usado"] == 0.03


def test_estados_viejos_no_pasan(cfg, cache_sintetico):
    c = cfg.ruta("cache")
    cf, _ = _estados(20e9, -5e9, 30e9)
    as_of = data.cargar_diario("AAPL", c).index.max()
    for meses, pasa in [(15, True), (17, False)]:
        data._guardar(cf.set_axis([as_of - pd.DateOffset(months=meses)], axis=1),
                      c / "estados" / "AAPL_cashflow.parquet")
        fila = valuation.valuar_uno("AAPL", cfg)
        assert fila["pasa"] is pasa, fila["motivo"]
        assert ("meses" in fila["motivo"]) is not pasa


def test_composite_con_un_solo_modelo_no_pasa(cfg, cache_sintetico):
    fila = valuation.valuar_uno("AAPL", cfg)                # DCF, Graham y EV/EBITDA
    assert fila["n_modelos"] == 3 and fila["pasa"]
    _con_info(cfg, "AAPL", trailingEps=-1.0, ebitda=-1.0)  # Graham y EV/EBITDA fuera
    data._guardar(_estados(20e9, -5e9, -1.0)[1], cfg.ruta("cache") / "estados" / "AAPL_financials.parquet")
    fila = valuation.valuar_uno("AAPL", cfg)
    assert fila["n_modelos"] == 1
    assert not fila["pasa"] and fila["motivo"] == "composite con un solo modelo"


def test_upside_usa_la_mediana_y_no_la_arrastra_un_atipico(cfg, cache_sintetico, monkeypatch):
    fa = importar_vendor("valuation", "fundamental_analysis")
    monkeypatch.setattr(fa, "valuate", lambda *a, **k: {      # DDM atípico, como TTE con Ke ≈ g
        "current_price": 100.0, "composite": None, "dcf_val": 100.0, "graham": 95.0, "ddm_val": 600.0,
        "ev_val": 105.0, "wacc": 0.07, "mc": None})
    fila = valuation.valuar_uno("AAPL", cfg)
    assert fila["composite_media"] == pytest.approx(225.0)   # la media daría +125% y pasaría
    assert fila["composite_mediana"] == pytest.approx(102.5)
    assert fila["upside"] == pytest.approx(0.025) and not fila["pasa"]


# ── financieras ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("ticker, industria, conserva_dcf", [
    ("V", "Credit Services", True), ("MA", "Credit Services", True),
    ("BBAS3", "Banks - Regional", False), ("JPM", "Banks - Diversified", False),
    ("GS", "Capital Markets", False), ("seguros", "Insurance - Life", False),
    ("COIN", "Financial Data & Stock Exchanges", True), ("BX", "Asset Management", True),
])
def test_regla_financieras_por_industria(cfg, cache_sintetico, ticker, industria, conserva_dcf):
    fila = valuation.valuar_uno("AAPL", cfg, industria=industria)   # datos sintéticos; sólo cambia la industria
    assert fila["dcf_aplica"] is conserva_dcf and (fila["ev_ebitda"] is not None) is conserva_dcf


def test_financieras_extra_por_ticker(cfg, cache_sintetico):
    assert cfg["valuacion"]["financieras_extra"]["AXP"] == "holding bancario financiado con depósitos"
    cfg["valuacion"]["financieras_extra"] = {"AAPL": "holding bancario financiado con depósitos"}
    fila = valuation.valuar_uno("AAPL", cfg, industria="Credit Services")   # la industria sola no la haría financiera
    assert not fila["dcf_aplica"] and fila["ev_ebitda"] is None
    assert fila["nota_modelos"] == "DCF y EV/EBITDA: no aplica a financieras (holding bancario financiado con depósitos)"


def test_financieras_sin_dcf_ni_ev_ebitda(cfg, cache_sintetico):
    _con_dividendos(cfg, "AAPL", 4.0)
    normal = valuation.valuar_uno("AAPL", cfg, industria="Consumer Electronics")
    assert normal["dcf_aplica"] and normal["ev_ebitda"] is not None and normal["n_modelos"] == 4
    fin = valuation.valuar_uno("AAPL", cfg, industria="Banks - Regional")
    assert not fin["dcf_aplica"] and fin["dcf"] is None and fin["ev_ebitda"] is None
    assert fin["nota_modelos"] == "DCF y EV/EBITDA: no aplica a financieras"
    assert fin["n_modelos"] == 2 and fin["p_imputada"]                     # Graham y DDM; sin Monte Carlo
    assert fin["composite_mediana"] == pytest.approx((fin["graham"] + fin["ddm"]) / 2)


def test_financiera_con_un_solo_modelo_no_pasa(cfg, cache_sintetico):
    fin = valuation.valuar_uno("AAPL", cfg, industria="Banks - Regional")    # sin dividendo: sólo Graham
    assert fin["n_modelos"] == 1 and not fin["pasa"] and fin["motivo"] == "composite con un solo modelo"
