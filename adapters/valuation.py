"""Etapa 3: valor intrínseco (vendor/valuation) y filtro por upside / P(subvaluada)."""
from __future__ import annotations

import logging
from datetime import date

import numpy as np
import pandas as pd

from adapters import importar_vendor
from core import data, schemas
from core.config import Config

log = logging.getLogger(__name__)

MONETARIAS = ["precio", "dcf", "graham", "ddm", "ev_ebitda", "composite_media", "composite_mediana", "mc_p10", "mc_p50", "mc_p90"]


def _tasa_usd(moneda: str, cache) -> float:
    """USD por unidad de `moneda` al último cierre disponible."""
    if moneda == "USD":
        return 1.0
    return float(data.cargar_diario(f"{moneda}USD=X", cache)["Close"].iloc[-1])


PRIMA_MAX_DIAS = 30


def primas_vigentes(v_cfg: dict, hoy: date | None = None) -> dict[str, float]:
    """{pais: prima} desde config `prima_pais: {XX: {valor, fecha, fuente}}`.

    Raises:
        ValueError: si alguna prima no tiene valor cargado.
    Avisa con warning si la fecha supera `vence_dias` de la entrada (default PRIMA_MAX_DIAS).
    """
    hoy = hoy or date.today()
    primas = {}
    for pais, p in (v_cfg.get("prima_pais") or {}).items():
        p = p or {}
        if p.get("valor") is None:
            raise ValueError(f"prima_pais[{pais}] sin valor en config.yaml")
        fecha = pd.Timestamp(p.get("fecha")).date() if p.get("fecha") else None
        vence = p.get("vence_dias", PRIMA_MAX_DIAS)
        if float(p["valor"]) != 0 and (fecha is None or (hoy - fecha).days > vence):  # prima 0 no vence
            log.warning("prima_pais[%s] = %s con fecha %s (> %d días): actualizarla",
                        pais, p["valor"], fecha or "s/d", vence)
        primas[pais] = float(p["valor"])
    return primas


def wacc_a_usar(fa, info: dict, pais: str, primas: dict[str, float], wacc_min: float) -> tuple[float, float]:
    """(wacc_auto, wacc_usado) con wacc_usado = max(auto_wacc + prima_pais, wacc_min).

    El piso corrige betas no confiables (negativas o casi nulas), como sugiere el
    README del repo de valuación para el override --wacc.
    """
    wacc_auto = fa.auto_wacc(info)
    return wacc_auto, max(wacc_auto + primas.get(pais, 0.0), wacc_min)


# Prefijos de industria de Yahoo: bancos, aseguradoras y Capital Markets (decisión 2026-10-07).
# Credit Services (V, MA, PYPL), Asset Management (BX), COIN e Insurance Brokers no entran.
# Excepciones por ticker en config `valuacion.financieras_extra` (AXP, 2026-10-09).
INDUSTRIAS_FINANCIERAS = ("Banks - ", "Insurance - ", "Capital Markets")
NOTA_FINANCIERAS = "DCF y EV/EBITDA: no aplica a financieras"
NOTA_DDM_NO_RECURRENTE = "DDM: dividendo no recurrente"


def valuar_uno(ticker: str, cfg: Config, primas: dict[str, float] | None = None,
               industria: str | None = None) -> dict:
    """Valúa un CEDEAR sobre su subyacente y decide si pasa el filtro.

    En financieras (industria de Yahoo en `INDUSTRIAS_FINANCIERAS` o ticker en `financieras_extra`)
    DCF y EV/EBITDA no aplican:
    el flujo operativo de un banco incluye depósitos y préstamos y la "deuda" es su materia prima.
    Quedan Graham y DDM, y rige igual la regla de mínimo 2 modelos.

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
    primas = primas_vigentes(v_cfg) if primas is None else primas
    wacc_auto, wacc_usado = wacc_a_usar(fa, info, pais, primas, v_cfg["wacc_min"])
    # Guarda: con WACC demasiado cerca del crecimiento terminal el valor terminal explota.
    # Se trata igual que un FCF no disponible: sin cash flow el repo no calcula DCF ni
    # Monte Carlo, y el composite promedia los modelos restantes.
    dcf_fuera = wacc_usado - fa.TERMINAL_GROWTH < v_cfg["dcf_margen_min"]
    motivo_extra = (v_cfg.get("financieras_extra") or {}).get(ticker)
    financiera = bool(motivo_extra) or (isinstance(industria, str) and industria.startswith(INDUSTRIAS_FINANCIERAS))
    # Tope de crecimiento: con g ≥ WACC los flujos descontados crecen año a año.
    g_usado = min(v_cfg["crecimiento"], wacc_usado - v_cfg["crecimiento_margen"])
    as_of = data.cargar_diario(und, cache).index.max().normalize()
    # DDM con el dividendo pagado en los 12 meses previos a as_of (por ADR, moneda del precio).
    dividendos = data.cargar_dividendos(und, cache)
    v = fa.valuate(info=info, cashflow=None if dcf_fuera or financiera else cashflow, financials=financials,
                   growth_rate=g_usado, wacc=wacc_usado, years=v_cfg["anios"], include_mc=True,
                   n_sims=v_cfg["simulaciones"], dividends=dividendos, as_of=as_of.date())
    # El repo deja el DDM en N/A si hubo pagos en menos de 2 de los últimos 3 años (pago único o pagador nuevo).
    no_recurrente = 0 < fa.paying_years(dividendos, as_of.date()) < fa.DDM_MIN_PAYING_YEARS
    precio, mc = v["current_price"], v["mc"]
    ev = None if financiera else v["ev_val"]
    # Mismo criterio que el composite del repo: un modelo vale si dio un número positivo.
    # El filtro usa la mediana: con 3-4 modelos, uno atípico (ej. DDM con Ke ≈ g) no la arrastra.
    validos = [m for m in (v["dcf_val"], v["graham"], v["ddm_val"], ev) if m is not None and m > 0]
    n_modelos = len(validos)
    media, comp = (float(np.mean(validos)), float(np.median(validos))) if validos else (None, None)
    cierre_estados = pd.to_datetime(cashflow.columns).max() if cashflow is not None and not cashflow.empty else None
    meses_estados = (as_of - cierre_estados).days / 30.44 if cierre_estados is not None else None

    fila = {
        "ticker": ticker, "underlying": und, "elegible": False,
        "as_of": as_of,
        "precio": precio, "dcf": v["dcf_val"], "graham": v["graham"], "ddm": v["ddm_val"],
        "ev_ebitda": ev, "composite_media": media, "composite_mediana": comp, "n_modelos": n_modelos,
        "wacc_auto": wacc_auto, "wacc_usado": wacc_usado, "g_usado": g_usado, "cierre_estados": cierre_estados,
        "wacc_ajustado": abs(wacc_usado - wacc_auto) > 1e-12, "dcf_aplica": v["dcf_val"] is not None,
        "mc_p10": mc and mc["p10"], "mc_p50": mc and mc["p50"], "mc_p90": mc and mc["p90"],
        "upside": comp / precio - 1 if comp and precio else np.nan,
        # Sin Monte Carlo (DCF no aplicable) P se imputa neutra (0,5) y queda marcada.
        "p_subvaluada": float(np.mean(mc["iv"] > precio)) if mc and precio else 0.5,
        "p_imputada": not (mc and precio),
        "nota_modelos": "; ".join(n for n in [
            f"{NOTA_FINANCIERAS} ({motivo_extra})" if motivo_extra else NOTA_FINANCIERAS if financiera else
            ("DCF: WACC demasiado cerca del crecimiento terminal" if dcf_fuera else ""),
            NOTA_DDM_NO_RECURRENTE if no_recurrente else ""] if n),
    }

    moneda, moneda_estados = info.get("currency") or "USD", info.get("financialCurrency")
    if moneda_estados and moneda_estados != moneda:
        # El modelo divide valores en moneda de los estados por un precio en otra moneda
        # (y en ADRs, por acciones ordinarias): el upside no es interpretable.
        fila.update(pasa=False, motivo=f"estados en {moneda_estados}, cotiza en {moneda}")
    elif meses_estados is not None and meses_estados > v_cfg["estados_max_meses"]:
        fila.update(pasa=False, motivo=f"estados de {cierre_estados:%Y-%m} ({meses_estados:.0f} meses)")
    elif not precio or comp is None:
        fila.update(pasa=False, motivo="sin precio o sin ningún modelo aplicable")
    elif n_modelos < 2:
        fila.update(pasa=False, motivo="composite con un solo modelo")
    else:
        # Sólo la mediana decide: P(subvaluada) sale del DCF solo y no puede ganarle (entra al score).
        up_ok = bool(fila["upside"] >= cfg["cartera"]["entrada_upside_min"])
        fila.update(elegible=True, pasa=up_ok, motivo="" if up_ok else f"upside mediana {fila['upside']:+.1%} bajo umbral")

    tasa = _tasa_usd(moneda, cache)
    for col in MONETARIAS:
        if fila[col] is not None:
            fila[col] = fila[col] * tasa
    return fila


def run(tickers: list[str], cfg: Config, industrias: pd.Series | None = None) -> pd.DataFrame:
    """Valúa cada ticker; una falla individual se registra y no corta la etapa.

    `industrias` (ticker → industria de Yahoo, de fundamentals.parquet) activa la regla de financieras.

    Returns:
        DataFrame con ticker, underlying, as_of, valores en USD, upside,
        p_subvaluada, pasa y motivo.
    """
    primas = primas_vigentes(cfg["valuacion"])   # fuera del try: prima vacía corta la etapa
    filas = []
    for t in tickers:
        try:
            filas.append(valuar_uno(t, cfg, primas, None if industrias is None else industrias.get(t)))
        except Exception as e:
            log.warning("valuación de %s falló: %s", t, e)
            filas.append({"ticker": t, "underlying": cfg.underlying(t), "pasa": False,
                          "wacc_ajustado": False, "dcf_aplica": False, "p_imputada": False, "elegible": False,
                          "motivo": f"error: {type(e).__name__}: {e}"})
    out = pd.DataFrame(filas).reindex(columns=[
        "ticker", "underlying", "as_of", *MONETARIAS, "n_modelos", "wacc_auto", "wacc_usado", "g_usado", "wacc_ajustado",
        "dcf_aplica", "cierre_estados", "upside", "p_subvaluada", "p_imputada", "nota_modelos", "elegible", "pasa",
        "motivo"])
    flotantes = MONETARIAS + ["wacc_auto", "wacc_usado", "g_usado", "upside", "p_subvaluada"]
    out["cierre_estados"] = pd.to_datetime(out["cierre_estados"])
    out["n_modelos"] = out["n_modelos"].fillna(0).astype(int)
    out[flotantes] = out[flotantes].astype(float)
    log.info("valuación: %d/%d pasan el filtro", out.pasa.sum(), len(out))
    return schemas.VALUACION.validate(out)
