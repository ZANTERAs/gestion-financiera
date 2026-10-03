"""Etapa 6: puente con R (vendor/risk_r). Python escribe precios y pesos, ejecuta Rscript y lee risk.json."""
from __future__ import annotations

import json
import logging
import os
import subprocess
from pathlib import Path

import pandas as pd

from core import data
from core.config import RAIZ, Config

log = logging.getLogger(__name__)

LIQUIDEZ = "LIQUIDEZ"
MERVAL = "MERVAL"
BENCHMARK = "BENCHMARK"


def preparar_precios(pesos: pd.DataFrame, precios_usd: pd.DataFrame, global_: pd.Series,
                     peso_merval: float, anios: int) -> pd.DataFrame:
    """Precios USD de la cartera + BENCHMARK compuesto + MERVAL (informativo), en la ventana del backtest.

    BENCHMARK = peso_merval · MERVAL + (1 − peso_merval) · `global_` (SPY), como índice base 1.
    ponytail: rebalanceo diario del benchmark (la cartera rebalancea mensual en R); la
    diferencia es chica en 3 años, pasar a mensual si se quiere comparar exacto.
    LIQUIDEZ entra como un activo de precio constante (retorno 0 en USD). Los feriados
    distintos entre plazas se rellenan con el último precio; las fechas sin dato inicial
    se descartan.
    """
    activos = [t for t in pesos.ticker if t != LIQUIDEZ]
    desde = precios_usd.index.max() - pd.DateOffset(years=anios)
    p = precios_usd[activos + [MERVAL]].join(global_.rename("_global"), how="left")
    p = p.loc[p.index >= desde].ffill().dropna()
    ret = peso_merval * p[MERVAL].pct_change() + (1 - peso_merval) * p["_global"].pct_change()
    p.insert(len(activos), BENCHMARK, (1 + ret.fillna(0)).cumprod())
    p = p.drop(columns="_global")
    if LIQUIDEZ in set(pesos.ticker):
        p.insert(len(activos), LIQUIDEZ, 1.0)
    return p


def run(pesos: pd.DataFrame, precios_usd: pd.DataFrame, cfg: Config, dir_trabajo: Path) -> dict:
    """Corre R/run_pipeline.R sobre `pesos` (ticker, peso) y devuelve risk.json como dict.

    Raises:
        RuntimeError: si Rscript termina con error (incluye su stderr).
    """
    r = cfg["riesgo"]
    dir_trabajo.mkdir(parents=True, exist_ok=True)
    global_ = data.cargar_diario(r["benchmark_global"], cfg.ruta("cache"))["Close"]
    precios = preparar_precios(pesos, precios_usd, global_, cfg["cartera"]["bloque_local"]["peso_total"],
                               r["anios_backtest"])
    precios.rename_axis("fecha").reset_index().to_csv(dir_trabajo / "precios.csv", index=False, date_format="%Y-%m-%d")
    pesos[["ticker", "peso"]].to_csv(dir_trabajo / "pesos.csv", index=False, float_format="%.12g")

    proc = subprocess.run([r["rscript"], "R/run_pipeline.R"], cwd=RAIZ / "vendor" / "risk_r",
                          env={**os.environ, "PPL_DIR": str(dir_trabajo.resolve()), "PPL_RF_ANUAL": str(r["rf_anual"])},
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    for linea in (proc.stdout + proc.stderr).splitlines():
        log.debug("R: %s", linea)
    if proc.returncode != 0:
        raise RuntimeError(f"Rscript falló ({proc.returncode}):\n{proc.stderr[-2000:]}")
    return json.loads((dir_trabajo / "risk.json").read_text(encoding="utf-8"))
