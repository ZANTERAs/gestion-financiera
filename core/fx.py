"""Tipo de cambio: CCL implícito y conversiones a USD."""
from __future__ import annotations

import logging

import pandas as pd

from core import schemas

log = logging.getLogger(__name__)


def ccl_implicito(
    precios: pd.DataFrame, pares: list[tuple[str, str, float]], tolerancia: float = 0.20
) -> pd.Series:
    """CCL implícito diario = mediana de (precio local × ratio / ADR) entre los pares.

    Antes de la mediana final se descartan los pares que se alejan más de
    `tolerancia` de la mediana del día (ratio mal cargado, dato roto de Yahoo).

    Args:
        precios: tabla ancha fecha × ticker con cierres (locales en ARS, ADRs en USD).
        pares: lista de (ticker local, ticker ADR, acciones locales por ADR).
        tolerancia: desvío relativo máximo respecto de la mediana diaria.

    Returns:
        Serie `ccl` indexada por fecha; sólo fechas con al menos dos pares que coinciden.
    """
    tramos = pd.DataFrame({
        local: precios[local] * ratio / precios[adr]
        for local, adr, ratio in pares
        if local in precios and adr in precios
    })
    if tramos.empty:
        raise ValueError("ningún par CCL tiene datos")
    ok = (tramos.div(tramos.median(axis=1), axis=0) - 1).abs() <= tolerancia
    # fracción sobre las fechas en que el par tiene dato (no sobre feriados de otros mercados)
    descartes = (~ok & tramos.notna()).sum() / tramos.notna().sum()
    for par, frac in descartes[descartes > 0.05].items():
        log.warning("par CCL %s descartado en %.0f%% de sus fechas (¿ratio mal cargado?)", par, frac * 100)
    # Con 1 par o 2 que no coinciden no hay forma de saber cuál está roto:
    # el día sólo vale si al menos 2 pares coinciden; si no, queda NaN.
    ccl = tramos.where(ok).median(axis=1).where(ok.sum(axis=1) >= 2).dropna().rename("ccl")
    return schemas.CCL.validate(ccl)


def a_usd(precios: pd.DataFrame | pd.Series, tasa: pd.Series, divide: bool = True) -> pd.DataFrame | pd.Series:
    """Convierte precios a USD con una serie de tipo de cambio alineada por fecha.

    La tasa se arrastra hacia adelante (feriados distintos entre mercados) y
    nunca hacia atrás, para no usar información futura.

    Args:
        precios: precios en moneda local.
        tasa: tipo de cambio por fecha.
        divide: True si la tasa es moneda local por USD (ARS/USD, el CCL);
            False si es USD por moneda local (p. ej. EURUSD=X).
    """
    t = tasa.reindex(tasa.index.union(precios.index)).ffill().reindex(precios.index)
    return precios.div(t, axis=0) if divide else precios.mul(t, axis=0)
