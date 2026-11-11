"""Etapa 6: puente con R (vendor/risk_r). Python escribe precios y pesos, ejecuta Rscript y lee risk.json."""
from __future__ import annotations

import json
import logging
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from core import data
from core import pruebas_multiples as pm
from core.config import RAIZ, Config

log = logging.getLogger(__name__)

LIQUIDEZ = "LIQUIDEZ"
MERVAL = "MERVAL"
GLOBAL = "GLOBAL"
PERIODOS_ANIO = 252     # mismo factor que R (PERIODOS_ANIO en config.R)
SERIES_EQUITY = ("Cartera", "Benchmark", MERVAL)


def significancia(riesgo: dict, anios: int, n_pruebas: int, alfa: float = 0.05) -> dict:
    """¿El Sharpe de cada curva de equity de R se distingue de la suerte? (Harvey & Liu, 2015).

    Retornos diarios en exceso de la tasa libre de riesgo (la misma tasa por rueda que usa R). t, p simple y
    haircut (Šidák con `n_pruebas` = configs distintas probadas) salen del Sharpe iid, el mismo que reporta R;
    el de Lo (2002) corrige por autocorrelación y queda informativo. `umbral_anual` es el exceso de retorno
    medio anual mínimo para ser significativo al `alfa` con `anios` de historia y la volatilidad de la serie:
    con una sola prueba y, en `umbral_anual_n`, contando las `n_pruebas` (Bonferroni, tabla 2 del paper).
    """
    eq = pd.DataFrame(riesgo["equity"]).set_index("fecha")
    rf = (1 + riesgo["rf_anual"]) ** (1 / PERIODOS_ANIO) - 1
    n_umbral = anios * PERIODOS_ANIO
    series = {}
    for s in SERIES_EQUITY:
        exceso = eq[s].pct_change().dropna() - rf
        lo = pm.sharpe_lo(exceso, PERIODOS_ANIO)
        h = pm.haircut_sharpe(lo["sharpe_iid"], lo["n_obs"], n_pruebas, PERIODOS_ANIO)
        vol = float(exceso.std(ddof=1) * np.sqrt(PERIODOS_ANIO))
        umbral = lambda n: PERIODOS_ANIO * pm.umbral_retorno(vol, n_umbral, n, alfa, PERIODOS_ANIO)
        series[s] = {"sharpe_iid": lo["sharpe_iid"], "sharpe_lo": lo["sharpe_lo"], "n_obs": lo["n_obs"],
                     **{k: h[k] for k in ("t", "p_simple", "p_ajustado", "sharpe_ajustado", "haircut")},
                     "exceso_anual": float(exceso.mean() * PERIODOS_ANIO), "vol_anual": vol,
                     "umbral_anual": umbral(1), "umbral_anual_n": umbral(n_pruebas)}
    return {"metodo": "Harvey y Liu (2015), Backtesting: haircut Šidák, umbral Bonferroni",
            "n_pruebas": n_pruebas, "alfa": alfa, "anios_umbral": anios, "series": series}


def preparar_precios(pesos: pd.DataFrame, precios_usd: pd.DataFrame, global_: pd.Series,
                     rf_anual: float, anios: int) -> pd.DataFrame:
    """Precios USD de la cartera + MERVAL + GLOBAL (SPY), en la ventana del backtest.

    R arma el benchmark compuesto con MERVAL y GLOBAL (rebalanceo mensual, igual que la
    cartera). LIQUIDEZ rinde la tasa libre de riesgo: precio (1 + rf)^(k/252) en la rueda k,
    la misma tasa por rueda que usa R para el Sharpe. Los feriados distintos entre plazas
    se rellenan con el último precio; las fechas sin dato inicial se descartan.

    Raises:
        ValueError: si alguna serie empieza más de 10 días después que la ventana (la recortaría para todas).
    """
    activos = [t for t in pesos.ticker if t != LIQUIDEZ]
    desde = precios_usd.index.max() - pd.DateOffset(years=anios)
    p = precios_usd[activos + [MERVAL]].join(global_.rename(GLOBAL), how="left")
    p = p.loc[p.index >= desde]
    inicio = pd.to_datetime(p.apply(pd.Series.first_valid_index))
    tarde = inicio[inicio.isna() | (inicio > p.index.min() + pd.Timedelta(days=10))]   # 10 días: feriados de una plaza
    if not tarde.empty:
        raise ValueError(f"recortan la ventana del backtest ({anios} años desde {p.index.min():%Y-%m-%d}): "
                         f"{tarde.dt.strftime('%Y-%m-%d').fillna('sin datos').to_dict()}")
    fin = pd.to_datetime(p.apply(pd.Series.last_valid_index))
    viejas = fin[fin < p.index.max() - pd.Timedelta(days=7)]
    if not viejas.empty:
        log.warning("sin datos en la última semana, se rellenan con el último precio: %s",
                    viejas.dt.strftime("%Y-%m-%d").to_dict())
    p = p.ffill().dropna()
    if LIQUIDEZ in set(pesos.ticker):
        p.insert(len(activos), LIQUIDEZ, (1 + rf_anual) ** (np.arange(len(p)) / PERIODOS_ANIO))
    return p


def run(pesos: pd.DataFrame, precios_usd: pd.DataFrame, cfg: Config, dir_trabajo: Path) -> dict:
    """Corre R/run_pipeline.R sobre `pesos` (ticker, peso) y devuelve risk.json como dict.

    Raises:
        RuntimeError: si Rscript termina con error (incluye su stderr).
    """
    r = cfg["riesgo"]
    dir_trabajo.mkdir(parents=True, exist_ok=True)
    global_ = data.cargar_diario(r["benchmark_global"], cfg.ruta("cache"))["Close"]
    precios = preparar_precios(pesos, precios_usd, global_, r["rf_anual"], r["anios_backtest"])
    precios.rename_axis("fecha").reset_index().to_csv(dir_trabajo / "precios.csv", index=False, date_format="%Y-%m-%d")
    pesos[["ticker", "peso"]].to_csv(dir_trabajo / "pesos.csv", index=False, float_format="%.12g")

    proc = subprocess.run([r["rscript"], "R/run_pipeline.R"], cwd=RAIZ / "vendor" / "risk_r",
                          env={**os.environ, "PPL_DIR": str(dir_trabajo.resolve()), "PPL_RF_ANUAL": str(r["rf_anual"]),
                               "PPL_PESO_MERVAL": str(cfg["cartera"]["bloque_local"]["peso_total"])},
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    for linea in (proc.stdout + proc.stderr).splitlines():
        log.debug("R: %s", linea)
    if proc.returncode != 0:
        raise RuntimeError(f"Rscript falló ({proc.returncode}):\n{proc.stderr[-2000:]}")
    return json.loads((dir_trabajo / "risk.json").read_text(encoding="utf-8"))
