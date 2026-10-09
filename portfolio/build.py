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

    Sin Monte Carlo la etapa 3 ya imputa P = 0,5 (p_imputada).
    """
    return cands["upside"].clip(0, 1) * cands["p_subvaluada"]


def prioridad(cands: pd.DataFrame) -> pd.Series:
    """Orden del embudo tras la etapa 3: 0,5 · heat/100 + 0,5 · componente de valuación."""
    return 0.5 * cands["heat"] / 100 + 0.5 * componente_valuacion(cands)


def seleccionar(cands: pd.DataFrame, previas, cfg: Config) -> tuple[list[str], dict[str, str], dict[str, str]]:
    """Histéresis del embudo: qué CEDEARs forman la cartera (como mucho `n_posiciones`).

    Primero se quedan las posiciones actuales (`previas`) que cumplen permanencia: upside ≥
    permanencia_upside_min y puesto ≤ top_n_permanencia por prioridad entre los elegibles con ese
    upside (o que cumplen la regla de entrada). Los lugares libres se llenan, por prioridad, con
    nuevos de upside ≥ entrada_upside_min y puesto ≤ top_n_entrada entre los elegibles con ese upside.

    Args:
        cands: tickers valuados con ticker, elegible (pasa todo salvo el umbral de upside), upside,
            prioridad y motivo (el de la etapa 3, para los no elegibles).
        previas: CEDEARs con peso > 0 en la corrida completa anterior.

    Returns:
        (selección ordenada por prioridad, {ticker: motivo} de las previas que salen,
         {ticker: motivo} de los aprobados nuevos que no entran)
    """
    c = cfg["cartera"]
    el = cands[cands.elegible.astype(bool)].sort_values("prioridad", ascending=False)
    puestos = lambda umbral: {t: i + 1 for i, t in enumerate(el.ticker[el.upside >= umbral])}
    p_perm, p_ent = puestos(c["permanencia_upside_min"]), puestos(c["entrada_upside_min"])
    entra = {t for t, p in p_ent.items() if p <= c["top_n_entrada"]}
    previas = set(previas)
    quedan = [t for t in el.ticker if t in previas and (p_perm.get(t, 1e9) <= c["top_n_permanencia"] or t in entra)]
    quedan = quedan[:c["n_posiciones"]]
    nuevos = [t for t in el.ticker if t in entra and t not in previas]
    entran = nuevos[:max(c["n_posiciones"] - len(quedan), 0)]
    seleccion = [t for t in el.ticker if t in set(quedan) | set(entran)]

    info = cands.set_index("ticker")
    def por_que_sale(t: str) -> str:
        if t not in info.index:
            return "sin valuación en esta corrida"
        if not info.at[t, "elegible"]:
            return str(info.at[t, "motivo"])
        if info.at[t, "upside"] < c["permanencia_upside_min"]:
            return f"upside mediana {info.at[t, 'upside']:+.1%} < permanencia {c['permanencia_upside_min']:.0%}"
        if p_perm[t] > c["top_n_permanencia"]:
            return f"puesto {p_perm[t]} por prioridad > top {c['top_n_permanencia']} de permanencia"
        return f"fuera de las {c['n_posiciones']} posiciones"
    salen = {t: por_que_sale(t) for t in sorted(previas - set(quedan))}
    no_entran = {t: (f"aprobado, sin lugar: {c['n_posiciones']} posiciones completas" if t in entra
                     else f"aprobado, puesto {p} por prioridad > top {c['top_n_entrada']} de entrada")
                 for t, p in p_ent.items() if t not in seleccion and t not in previas}
    return seleccion, salen, no_entran


def cambios(anterior: pd.DataFrame, actual: pd.DataFrame, banda: float) -> pd.DataFrame:
    """Diferencias de peso por ticker entre dos weights.csv (incluye bloque local y LIQUIDEZ).

    `tipo`: entra / sale (CEDEARs que pasan de 0 a > 0 o al revés), cambia (|Δ| ≥ banda) o igual.
    La rotación de la semana es `delta.abs().sum() / 2`.
    """
    a, n = anterior.set_index("ticker"), actual.set_index("ticker")
    t = pd.DataFrame({"bloque": n.bloque.combine_first(a.bloque), "peso_anterior": a.peso, "peso": n.peso})
    t[["peso_anterior", "peso"]] = t[["peso_anterior", "peso"]].fillna(0.0)
    t["delta"] = t.peso - t.peso_anterior
    ced = t.bloque == "cedear"
    t["tipo"] = "igual"
    t.loc[(t.delta.abs() >= banda - EPS) & (t.delta.abs() > EPS), "tipo"] = "cambia"
    t.loc[ced & (t.peso_anterior <= EPS) & (t.peso > EPS), "tipo"] = "entra"
    t.loc[ced & (t.peso_anterior > EPS) & (t.peso <= EPS), "tipo"] = "sale"
    return t.rename_axis("ticker").reset_index()


def componente_pronostico(cands: pd.DataFrame, cfg: Config) -> pd.Series:
    """clip(P50_20d / p50_escala, -1, 1) × conf; sin pronóstico (4a falló) vale 0."""
    p50_norm = (cands["p50_20d"] / cfg["pronostico"]["p50_escala"]).clip(-1, 1)
    return (p50_norm * cands["conf"]).fillna(0.0)


def score(cands: pd.DataFrame, cfg: Config) -> pd.Series:
    """Score combinado S = 0,35·heat/100 + 0,35·comp_val + 0,30·comp_pron (puede ser ≤ 0).

    Sin columnas de la etapa 4a (p50_20d, conf), como en --fast, los pesos de heat y val
    se renormalizan para sumar 1.
    """
    s = cfg["score"]
    w_heat, w_val = s["peso_heat"], s["peso_val"]
    base = w_heat * cands["heat"] / 100 + w_val * componente_valuacion(cands)
    if {"p50_20d", "conf"} <= set(cands.columns):
        return base + s["peso_pronostico"] * componente_pronostico(cands, cfg)
    return base / (w_heat + w_val)


UPSIDE_REVISAR = 1.0   # upside > 100% con peso > 0 → alerta "revisar manualmente" (no excluye)


def construir(cands: pd.DataFrame, cfg: Config, sectores: pd.Series, tope_activo: float | None = None,
              tope_sector: float | None = None, previos: pd.Series | None = None) -> pd.DataFrame:
    """Arma los pesos de la cartera.

    Args:
        cands: CEDEARs aprobados con ticker, sector, score y, opcionales, prima_pendiente
            (regla dura: peso 0), upside (alerta > 100%) y entrada_escalonada (4b).
            Score ≤ 0 → peso 0 con motivo.
        sectores: ticker → sector de Yahoo, para ubicar el bloque local en el tope de sector.
        tope_activo, tope_sector: topes duros; por defecto los de config (la etapa 6
            los pasa endurecidos). El bloque local es fijo por config (validado contra el
            tope_activo de config) y no se endurece; sí cuenta para el tope de sector.
        previos: ticker → peso de la corrida completa anterior. Con `cartera.banda_sin_operacion`,
            si |peso nuevo − anterior| < banda queda el anterior y la diferencia va a liquidez;
            los topes siguen siendo duros sobre el resultado.

    Returns:
        DataFrame ticker, bloque (local|cedear|liquidez), sector, score, peso_objetivo,
        peso, motivo, alerta, entrada_escalonada. Lo que los topes no dejan asignar queda en la fila LIQUIDEZ, sin
        redistribuir; los pesos suman 1.
    """
    c = cfg["cartera"]
    tope_activo = c["tope_activo"] if tope_activo is None else tope_activo
    tope_sector = c["tope_sector"] if tope_sector is None else tope_sector

    local = pd.DataFrame({"ticker": list(c["bloque_local"]["pesos"])})
    local["peso"] = local.ticker.map(c["bloque_local"]["pesos"]) * c["bloque_local"]["peso_total"]
    local = local.assign(bloque="local", sector=local.ticker.map(sectores), score=float("nan"),
                         peso_objetivo=local.peso, motivo="")

    ced = cands.reindex(columns=["ticker", "sector", "score", "prima_pendiente", "upside",
                                 "entrada_escalonada"]).copy()
    pendiente = ced.prima_pendiente.eq(True)   # regla dura: sin prima país no hay peso
    sin_score = ced.score <= 0
    elegible = ced.score.where(~pendiente & ~sin_score, 0.0)
    presupuesto = 1 - c["bloque_local"]["peso_total"]
    ced["peso_objetivo"] = presupuesto * elegible / elegible.sum() if elegible.sum() > 0 else 0.0
    ced["peso"] = ced.peso_objetivo.clip(upper=tope_activo)
    ced["motivo"] = ["tope activo" if o > tope_activo + EPS else "" for o in ced.peso_objetivo]
    ced.loc[sin_score, "motivo"] = "score ≤ 0"
    ced.loc[pendiente, "motivo"] = "prima país pendiente"
    recorte = {"tope activo": float((ced.peso_objetivo - ced.peso).sum())}

    nuevo, quieto = ced.peso.copy(), pd.Series(False, index=ced.index)
    if previos is not None and c.get("banda_sin_operacion", 0) > 0:
        ant = ced.ticker.map(previos).fillna(0.0)
        quieto = ((ced.peso - ant).abs() < c["banda_sin_operacion"]) & ~pendiente & ~sin_score
        ced.loc[quieto, "peso"] = ant[quieto].clip(upper=tope_activo)
        movido = quieto & ((nuevo - ant).abs() > EPS)
        ced.loc[movido, "motivo"] = ced.loc[movido, "motivo"].map(lambda m: f"{m}; sin operación (banda)" if m
                                                                   else "sin operación (banda)")
        recorte["banda sin operación"] = float((nuevo - ced.peso)[quieto].sum())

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

    exceso = local.peso.sum() + ced.peso.sum() - 1
    # ponytail: si la banda deja más peso que el disponible, se ejecutan las ventas que frenó (la mayor primero)
    for i in (ced.peso - nuevo)[quieto].sort_values(ascending=False).index:
        if exceso <= EPS:
            break
        baja = min(max(ced.at[i, "peso"] - nuevo[i], 0.0), exceso)
        ced.at[i, "peso"] -= baja
        exceso -= baja

    liquidez = 1 - local.peso.sum() - ced.peso.sum()
    if ced.empty:
        motivo = "sin CEDEARs aprobados"
    else:
        motivo = "; ".join(f"{k} {v:+.1%}" if k == "banda sin operación" else f"{k} {v:.1%}"
                           for k, v in recorte.items() if abs(v) > EPS)   # la banda puede restar liquidez
    liq = pd.DataFrame([{"ticker": LIQUIDEZ, "bloque": "liquidez", "sector": "", "score": float("nan"),
                         "peso_objetivo": 0.0, "peso": liquidez, "motivo": motivo}])
    ced["alerta"] = ["revisar manualmente: upside > 100%" if u > UPSIDE_REVISAR and w > EPS else ""
                     for u, w in zip(ced.upside.fillna(0), ced.peso)]
    ced["entrada_escalonada"] = ced.entrada_escalonada.eq(True)
    out = pd.concat([local.assign(alerta="", entrada_escalonada=False), ced.assign(bloque="cedear"),
                     liq.assign(alerta="", entrada_escalonada=False)], ignore_index=True)[
        ["ticker", "bloque", "sector", "score", "peso_objetivo", "peso", "motivo", "alerta", "entrada_escalonada"]]

    # invariantes: suma 1 y topes duros
    activos = out[out.bloque != "liquidez"]
    assert abs(out.peso.sum() - 1) < 1e-6 and liquidez > -1e-9
    assert (activos.peso[activos.bloque == "cedear"] <= tope_activo + 1e-9).all()
    assert (activos.peso[activos.bloque == "local"] <= c["tope_activo"] + 1e-9).all()
    assert (activos.groupby("sector").peso.sum() <= tope_sector + 1e-9).all()
    log.info("cartera: %d CEDEARs, liquidez %.1f%% (%s)", len(ced), 100 * liquidez, motivo or "sin recortes")
    return out
