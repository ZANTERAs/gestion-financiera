"""Etapa 2: heat score 0-100 de Heat Finder (vendor/heat)."""
from __future__ import annotations

import logging

import pandas as pd

from adapters import importar_vendor
from core import data, schemas
from core.config import Config

log = logging.getLogger(__name__)

FACTORES = ["Valuacion", "Analistas", "Earnings", "Momentum", "Tecnico"]


def run(tickers: list[str], cfg: Config) -> pd.DataFrame:
    """Calcula el heat score de cada CEDEAR sobre su subyacente.

    El momentum de Heat Finder es un percentil dentro del universo recibido, así
    que hay que pasarle el universo completo y recortar el top N después.

    Args:
        tickers: símbolos BYMA de los CEDEARs a puntuar.
        cfg: configuración.

    Returns:
        DataFrame ordenado por `heat` desc con ticker, underlying, as_of, heat,
        los 5 factores y `rank` (1 = mejor).
    """
    hf = importar_vendor("heat", "cedear_portfolio_ai")
    cache = cfg.ruta("cache")
    a_ticker = {cfg.underlying(t): t for t in tickers}

    # Heat Finder trabaja con 1 año de cierres (52 semanas para el máximo).
    cierres = data.cierres(list(a_ticker), cache)
    cierres = cierres[cierres.index > cierres.index.max() - pd.Timedelta(days=365)]
    metricas = hf.compute_price_metrics(cierres)
    infos = {u: data.cargar_info(u, cache) for u in a_ticker}

    sc = hf.compute_all_scores(infos, metricas).reset_index()
    as_of = cierres.index.max().normalize()
    out = pd.DataFrame({
        "ticker": sc["ticker"].map(a_ticker),
        "underlying": sc["ticker"],
        "as_of": as_of,
        "heat": sc["total"].astype(float),
        **{f.lower(): sc[f].astype(float) for f in FACTORES},
    }).sort_values("heat", ascending=False, ignore_index=True)
    out["rank"] = range(1, len(out) + 1)
    log.info("heat score de %d CEDEARs; top: %s", len(out), ", ".join(out.ticker.head(5)))
    return schemas.HEAT.validate(out)
