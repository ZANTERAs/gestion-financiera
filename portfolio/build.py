"""Etapa 5: construcción de cartera (bloque Panel Líder + bloque CEDEAR con topes duros)."""
from __future__ import annotations

import logging

import pandas as pd

from core.config import Config

log = logging.getLogger(__name__)

LIQUIDEZ = "LIQUIDEZ"
EPS = 1e-9


def componente_valuacion(cands: pd.DataFrame) -> pd.Series:
    """clip(upside_mediana, 0, 1) × P(subvaluada), en escala absoluta (no depende de otros candidatos).

    Sin Monte Carlo (DCF no aplicable) P es NaN y el componente vale 0: sin confianza medible.
    """
    return cands["upside"].clip(0, 1) * cands["p_subvaluada"].fillna(0)


def prioridad(cands: pd.DataFrame) -> pd.Series:
    """Orden del embudo tras la etapa 3: 0,5 · heat/100 + 0,5 · componente de valuación."""
    return 0.5 * cands["heat"] / 100 + 0.5 * componente_valuacion(cands)


def score(cands: pd.DataFrame, cfg: Config) -> pd.Series:
    """Score combinado S en 0–1 a partir de heat (0–100) y el componente de valuación.

    ponytail: sin etapa 4a todavía; los pesos de heat y val se renormalizan para
    sumar 1 (0,5/0,5). El término P50·conf entra cuando exista forecast_20d.parquet.
    """
    s = cfg["score"]
    w_heat, w_val = s["peso_heat"], s["peso_val"]
    return (w_heat * cands["heat"] / 100 + w_val * componente_valuacion(cands)) / (w_heat + w_val)


def construir(cands: pd.DataFrame, cfg: Config, tope_activo: float | None = None,
              tope_sector: float | None = None) -> pd.DataFrame:
    """Arma los pesos de la cartera.

    Args:
        cands: CEDEARs aprobados con columnas ticker, sector y score (S ≥ 0).
        tope_activo, tope_sector: topes duros; por defecto los de config (la etapa 6
            los pasa endurecidos). El bloque local es fijo por config (validado contra el
            tope_activo de config) y no se endurece; sí cuenta para el tope de sector.

    Returns:
        DataFrame ticker, bloque (local|cedear|liquidez), sector, score, peso_objetivo,
        peso, motivo. Lo que los topes no dejan asignar queda en la fila LIQUIDEZ, sin
        redistribuir; los pesos suman 1.
    """
    c = cfg["cartera"]
    tope_activo = c["tope_activo"] if tope_activo is None else tope_activo
    tope_sector = c["tope_sector"] if tope_sector is None else tope_sector
    sectores = cfg.universo.set_index("cedear")["sector"]

    local = pd.DataFrame({"ticker": list(c["bloque_local"]["pesos"])})
    local["peso"] = local.ticker.map(c["bloque_local"]["pesos"]) * c["bloque_local"]["peso_total"]
    local = local.assign(bloque="local", sector=local.ticker.map(sectores), score=float("nan"),
                         peso_objetivo=local.peso, motivo="")

    ced = cands[["ticker", "sector", "score"]].copy()
    presupuesto = 1 - c["bloque_local"]["peso_total"]
    ced["peso_objetivo"] = presupuesto * ced.score / ced.score.sum() if ced.score.sum() > 0 else 0.0
    ced["peso"] = ced.peso_objetivo.clip(upper=tope_activo)
    ced["motivo"] = ["tope activo" if o > tope_activo + EPS else "" for o in ced.peso_objetivo]
    recorte = {"tope activo": float((ced.peso_objetivo - ced.peso).sum())}

    local_sector = local.groupby("sector").peso.sum()
    for sector, grupo in ced.groupby("sector"):
        fijo = local_sector.get(sector, 0.0)
        if fijo > tope_sector + EPS:
            raise ValueError(f"el bloque local sólo ya supera el tope del sector {sector}")
        asignado = grupo.peso.sum()
        if fijo + asignado > tope_sector + EPS:
            factor = (tope_sector - fijo) / asignado
            ced.loc[grupo.index, "peso"] *= factor
            ced.loc[grupo.index, "motivo"] = ced.loc[grupo.index, "motivo"].map(
                lambda m: f"{m}; tope sector" if m else "tope sector")
            recorte[f"tope sector {sector}"] = asignado * (1 - factor)

    liquidez = 1 - local.peso.sum() - ced.peso.sum()
    if ced.empty:
        motivo = "sin CEDEARs aprobados"
    else:
        motivo = "; ".join(f"{k} {v:.1%}" for k, v in recorte.items() if v > EPS)
    liq = pd.DataFrame([{"ticker": LIQUIDEZ, "bloque": "liquidez", "sector": "", "score": float("nan"),
                         "peso_objetivo": 0.0, "peso": liquidez, "motivo": motivo}])
    out = pd.concat([local, ced.assign(bloque="cedear"), liq], ignore_index=True)[
        ["ticker", "bloque", "sector", "score", "peso_objetivo", "peso", "motivo"]]

    # invariantes: suma 1 y topes duros
    activos = out[out.bloque != "liquidez"]
    assert abs(out.peso.sum() - 1) < 1e-6 and liquidez > -1e-9
    assert (activos.peso[activos.bloque == "cedear"] <= tope_activo + 1e-9).all()
    assert (activos.peso[activos.bloque == "local"] <= c["tope_activo"] + 1e-9).all()
    assert (activos.groupby("sector").peso.sum() <= tope_sector + 1e-9).all()
    log.info("cartera: %d CEDEARs, liquidez %.1f%% (%s)", len(ced), 100 * liquidez, motivo or "sin recortes")
    return out
