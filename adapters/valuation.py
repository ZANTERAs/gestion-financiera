"""Etapa 3: valor intrínseco (vendor/valuation) y filtro por upside / P(subvaluada)."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from adapters import importar_vendor
from core import data, schemas
from core.config import Config

log = logging.getLogger(__name__)

MONETARIAS = ["precio", "dcf", "graham", "ddm", "ev_ebitda", "composite", "mc_p10", "mc_p50", "mc_p90"]


def _tasa_usd(moneda: str, cache) -> float:
    """USD por unidad de `moneda` al último cierre disponible."""
    if moneda == "USD":
        return 1.0
    return float(data.cargar_diario(f"{moneda}USD=X", cache)["Close"].iloc[-1])


def valuar_uno(ticker: str, cfg: Config) -> dict:
    """Valúa un CEDEAR sobre su subyacente y decide si pasa el filtro.

    Returns:
        dict con valores monetarios en USD, upside, p_subvaluada, pasa y motivo.
    """
    fa = importar_vendor("valuation", "fundamental_analysis")
    v_cfg, cache = cfg["valuacion"], cfg.ruta("cache")
    und = cfg.underlying(ticker)
    info = data.cargar_info(und, cache)
    cashflow, financials = data.cargar_estados(und, cache)

    v = fa.valuate(info, cashflow, financials, growth_rate=v_cfg["crecimiento"],
                   years=v_cfg["anios"], include_mc=True, n_sims=v_cfg["simulaciones"])
    precio, comp, mc = v["current_price"], v["composite"], v["mc"]

    fila = {
        "ticker": ticker, "underlying": und,
        "as_of": data.cargar_diario(und, cache).index.max().normalize(),
        "precio": precio, "dcf": v["dcf_val"], "graham": v["graham"], "ddm": v["ddm_val"],
        "ev_ebitda": v["ev_val"], "composite": comp, "wacc": v["wacc"],
        "mc_p10": mc and mc["p10"], "mc_p50": mc and mc["p50"], "mc_p90": mc and mc["p90"],
        "upside": comp / precio - 1 if comp and precio else np.nan,
        "p_subvaluada": float(np.mean(mc["iv"] > precio)) if mc and precio else np.nan,
    }

    moneda, moneda_estados = info.get("currency") or "USD", info.get("financialCurrency")
    if moneda_estados and moneda_estados != moneda:
        # El modelo divide valores en moneda de los estados por un precio en otra moneda
        # (y en ADRs, por acciones ordinarias): el upside no es interpretable.
        fila.update(pasa=False, motivo=f"estados en {moneda_estados}, cotiza en {moneda}")
    elif not precio or comp is None:
        fila.update(pasa=False, motivo="sin precio o sin ningún modelo aplicable")
    else:
        up_ok = fila["upside"] >= v_cfg["upside_min"]
        p_ok = not np.isnan(fila["p_subvaluada"]) and fila["p_subvaluada"] >= v_cfg["prob_subvaluada_min"]
        fila.update(pasa=bool(up_ok or p_ok),
                    motivo="" if up_ok or p_ok else
                    f"upside {fila['upside']:+.1%} y P(subvaluada) "
                    f"{'s/d' if np.isnan(fila['p_subvaluada']) else format(fila['p_subvaluada'], '.2f')} bajo umbral")

    tasa = _tasa_usd(moneda, cache)
    for col in MONETARIAS:
        if fila[col] is not None:
            fila[col] = fila[col] * tasa
    return fila


def run(tickers: list[str], cfg: Config) -> pd.DataFrame:
    """Valúa cada ticker; una falla individual se registra y no corta la etapa.

    Returns:
        DataFrame con ticker, underlying, as_of, valores en USD, upside,
        p_subvaluada, pasa y motivo.
    """
    filas = []
    for t in tickers:
        try:
            filas.append(valuar_uno(t, cfg))
        except Exception as e:
            log.warning("valuación de %s falló: %s", t, e)
            filas.append({"ticker": t, "underlying": cfg.underlying(t), "pasa": False,
                          "motivo": f"error: {type(e).__name__}: {e}"})
    out = pd.DataFrame(filas).reindex(columns=[
        "ticker", "underlying", "as_of", *MONETARIAS, "wacc", "upside", "p_subvaluada", "pasa", "motivo"])
    out[MONETARIAS + ["wacc", "upside", "p_subvaluada"]] = out[MONETARIAS + ["wacc", "upside", "p_subvaluada"]].astype(float)
    log.info("valuación: %d/%d pasan el filtro", out.pasa.sum(), len(out))
    return schemas.VALUACION.validate(out)
