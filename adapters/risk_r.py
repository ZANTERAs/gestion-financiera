"""Etapa 6: puente con R (vendor/risk_r). Python escribe precios y pesos, ejecuta Rscript y lee risk.json."""
from __future__ import annotations

import json
import logging
import os
import subprocess
from pathlib import Path

import pandas as pd

from core.config import RAIZ, Config

log = logging.getLogger(__name__)

LIQUIDEZ = "LIQUIDEZ"
BENCHMARK = "MERVAL"


def preparar_precios(pesos: pd.DataFrame, precios_usd: pd.DataFrame, anios: int) -> pd.DataFrame:
    """Precios USD de los activos de la cartera + MERVAL en la ventana del backtest.

    LIQUIDEZ entra como un activo de precio constante (retorno 0 en USD). Los feriados
    distintos entre plazas se rellenan con el último precio; las fechas sin dato inicial
    se descartan.
    """
    activos = [t for t in pesos.ticker if t != LIQUIDEZ]
    desde = precios_usd.index.max() - pd.DateOffset(years=anios)
    p = precios_usd.loc[precios_usd.index >= desde, activos + [BENCHMARK]].ffill().dropna()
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
    precios = preparar_precios(pesos, precios_usd, r["anios_backtest"])
    precios.rename_axis("fecha").reset_index().to_csv(dir_trabajo / "precios.csv", index=False, date_format="%Y-%m-%d")
    pesos[["ticker", "peso"]].to_csv(dir_trabajo / "pesos.csv", index=False, float_format="%.12g")

    proc = subprocess.run([r["rscript"], "R/run_pipeline.R"], cwd=RAIZ / "vendor" / "risk_r",
                          env={**os.environ, "PPL_DIR": str(dir_trabajo.resolve())},
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    for linea in (proc.stdout + proc.stderr).splitlines():
        log.debug("R: %s", linea)
    if proc.returncode != 0:
        raise RuntimeError(f"Rscript falló ({proc.returncode}):\n{proc.stderr[-2000:]}")
    return json.loads((dir_trabajo / "risk.json").read_text(encoding="utf-8"))
