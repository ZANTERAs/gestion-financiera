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


def wacc_a_usar(fa, info: dict, pais: str, v_cfg: dict) -> tuple[float, float]:
    """(wacc_auto, wacc_usado) con wacc_usado = max(auto_wacc + prima_pais, wacc_min).

    El piso corrige betas no confiables (negativas o casi nulas), como sugiere el
    README del repo de valuación para el override --wacc. Una prima de país sin
    cargar en config cuenta como 0 y se avisa.
    """
    wacc_auto = fa.auto_wacc(info)
    primas = v_cfg.get("prima_pais") or {}
    prima = primas.get(pais)
    if pais in primas and prima is None:
        log.warning("prima_pais[%s] sin cargar en config.yaml; se usa 0", pais)
    return wacc_auto, max(wacc_auto + (prima or 0.0), v_cfg["wacc_min"])


def valuar_uno(ticker: str, cfg: Config) -> dict:
    """Valúa un CEDEAR sobre su subyacente y decide si pasa el filtro.

    Returns:
        dict con valores monetarios en USD, WACC auto/usado, si el DCF aplicó,
        upside, p_subvaluada, pasa y motivo.
    """
    fa = importar_vendor("valuation", "fundamental_analysis")
    v_cfg, cache = cfg["valuacion"], cfg.ruta("cache")
    und = cfg.underlying(ticker)
    info = data.cargar_info(und, cache)
    cashflow, financials = data.cargar_estados(und, cache)

    pais = cfg.universo.set_index("cedear").at[ticker, "pais"]
    wacc_auto, wacc_usado = wacc_a_usar(fa, info, pais, v_cfg)
    # Guarda: con WACC demasiado cerca del crecimiento terminal el valor terminal explota.
    # Se trata igual que un FCF no disponible: sin cash flow el repo no calcula DCF ni
    # Monte Carlo, y el composite promedia los modelos restantes.
    dcf_fuera = wacc_usado - fa.TERMINAL_GROWTH < v_cfg["dcf_margen_min"]
    v = fa.valuate(info, None if dcf_fuera else cashflow, financials, growth_rate=v_cfg["crecimiento"],
                   wacc=wacc_usado, years=v_cfg["anios"], include_mc=True, n_sims=v_cfg["simulaciones"])
    precio, comp, mc = v["current_price"], v["composite"], v["mc"]

    fila = {
        "ticker": ticker, "underlying": und,
        "as_of": data.cargar_diario(und, cache).index.max().normalize(),
        "precio": precio, "dcf": v["dcf_val"], "graham": v["graham"], "ddm": v["ddm_val"],
        "ev_ebitda": v["ev_val"], "composite": comp,
        "wacc_auto": wacc_auto, "wacc_usado": wacc_usado,
        "wacc_ajustado": abs(wacc_usado - wacc_auto) > 1e-12, "dcf_aplica": v["dcf_val"] is not None,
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
                          "wacc_ajustado": False, "dcf_aplica": False, "motivo": f"error: {type(e).__name__}: {e}"})
    out = pd.DataFrame(filas).reindex(columns=[
        "ticker", "underlying", "as_of", *MONETARIAS, "wacc_auto", "wacc_usado", "wacc_ajustado",
        "dcf_aplica", "upside", "p_subvaluada", "pasa", "motivo"])
    flotantes = MONETARIAS + ["wacc_auto", "wacc_usado", "upside", "p_subvaluada"]
    out[flotantes] = out[flotantes].astype(float)
    log.info("valuación: %d/%d pasan el filtro", out.pasa.sum(), len(out))
    return schemas.VALUACION.validate(out)
