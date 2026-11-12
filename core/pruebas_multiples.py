"""Significancia estadística con pruebas múltiples (Harvey & Liu, 2015, "Backtesting", SSRN 2345489).

Funciones puras, sin I/O ni red. Responden siempre la misma pregunta: si para llegar a este resultado
se probaron N alternativas (tickers, ventanas, configs), ¿cuánto de lo que se ve es suerte?

Pasos del paper: Sharpe → t-ratio → p-valor simple → p-valor ajustado por N pruebas → t ajustado →
Sharpe ajustado ("haircut Sharpe ratio"). Lo mismo vale para un IC (correlación pronóstico/realizado).

Métodos de ajuste:
- `sidak`: ecuación (4) del paper, pruebas independientes y se reporta la mejor: p_M = 1 − (1 − p)^N.
- `bonferroni`: min(N·p, 1). Controla la probabilidad de al menos un falso positivo (FWER).
- `holm`: secuencial, controla FWER y es menos estricto que Bonferroni.
- `bhy`: Benjamini-Hochberg-Yekutieli, controla la proporción de falsos positivos (FDR) con
  dependencia arbitraria; es el que recomiendan los autores.
Holm y BHY necesitan los p-valores de TODAS las pruebas (`ajustar_p`). Para una estrategia suelta,
de la que sólo se sabe N, se usan `sidak` o `bonferroni` (el paper usa para Holm/BHY la distribución
estimada en Harvey-Liu-Zhu, que acá no se replica).
"""
from __future__ import annotations

import math
from typing import Literal, Sequence

import numpy as np
from scipy import stats

Metodo = Literal["sidak", "bonferroni", "holm", "bhy"]
Distribucion = Literal["t", "normal"]


# ── t-ratio ↔ p-valor ─────────────────────────────────────────────────────────

def t_desde_sharpe(sharpe_anual: float, n_obs: int, periodos_anio: int = 12) -> float:
    """t-ratio de la hipótesis "retorno medio = 0": t = SR_anual · √(n_obs / periodos_anio).

    Args:
        sharpe_anual: Sharpe anualizado (sin la tasa libre de riesgo si se testea el exceso).
        n_obs: cantidad de retornos (meses, ruedas...).
        periodos_anio: 12 para mensuales, 252 para diarios.
    """
    return sharpe_anual * math.sqrt(n_obs / periodos_anio)


def sharpe_desde_t(t: float, n_obs: int, periodos_anio: int = 12) -> float:
    """Inversa de `t_desde_sharpe`."""
    return t / math.sqrt(n_obs / periodos_anio)


def p_valor(t: float, gl: float | None = None, dist: Distribucion = "t") -> float:
    """p-valor a dos colas de un t-ratio (t de Student con `gl` grados de libertad, o normal)."""
    if dist == "normal" or gl is None or not np.isfinite(gl):
        return float(2 * stats.norm.sf(abs(t)))
    return float(2 * stats.t.sf(abs(t), gl))


def t_desde_p(p: float, gl: float | None = None, dist: Distribucion = "t") -> float:
    """t-ratio (≥ 0) que corresponde a un p-valor a dos colas. p ≥ 1 → 0."""
    if p >= 1:
        return 0.0
    if dist == "normal" or gl is None or not np.isfinite(gl):
        return float(stats.norm.isf(p / 2))
    return float(stats.t.isf(p / 2, gl))


# ── ajuste de p-valores ───────────────────────────────────────────────────────

def ajustar_p_suelto(p: float, n_pruebas: int, metodo: Literal["sidak", "bonferroni"] = "sidak") -> float:
    """p-valor ajustado de UNA estrategia elegida entre `n_pruebas` (sólo se conoce N, no las otras)."""
    if n_pruebas < 1:
        raise ValueError("n_pruebas debe ser ≥ 1")
    if metodo == "sidak":
        return float(-math.expm1(n_pruebas * math.log1p(-p))) if p < 1 else 1.0   # 1 − (1 − p)^N, estable
    if metodo == "bonferroni":
        return min(1.0, n_pruebas * p)
    raise ValueError(f"método {metodo!r}: para holm/bhy usar ajustar_p con todos los p-valores")


def ajustar_p(p: Sequence[float], metodo: Metodo = "bhy") -> np.ndarray:
    """p-valores ajustados de un conjunto de pruebas (en el orden recibido).

    Fórmulas de la sección 3 del paper. Los NaN se ignoran (no cuentan como prueba) y vuelven como NaN.
    BHY es el de Benjamini-Yekutieli estándar (igual que statsmodels `fdr_by`): el texto del paper deja
    el p-valor más grande sin ajustar (p_(M) = p(M)), lo que sólo cambia los valores no significativos.
    """
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    m = len(pv)
    if m == 0:
        return out
    orden = np.argsort(pv)
    ps = pv[orden]
    i = np.arange(1, m + 1)
    if metodo == "bonferroni":
        adj = np.minimum(1.0, m * ps)
    elif metodo == "sidak":
        adj = -np.expm1(m * np.log1p(-np.minimum(ps, 1 - 1e-16)))
    elif metodo == "holm":
        adj = np.minimum(1.0, np.maximum.accumulate((m - i + 1) * ps))
    elif metodo == "bhy":
        c = np.sum(1.0 / i)
        adj = np.minimum(1.0, np.minimum.accumulate((m * c / i * ps)[::-1])[::-1])
    else:
        raise ValueError(f"método desconocido: {metodo!r}")
    res = np.empty(m)
    res[orden] = adj
    out[ok] = res
    return out


# ── haircut Sharpe ratio ──────────────────────────────────────────────────────

def haircut_sharpe(sharpe_anual: float, n_obs: int, n_pruebas: int, periodos_anio: int = 12,
                   metodo: Literal["sidak", "bonferroni"] = "sidak", dist: Distribucion = "t") -> dict:
    """Sharpe ajustado por pruebas múltiples (ecuaciones 3-5 del paper).

    Returns:
        dict con sharpe, t, p_simple, p_ajustado, sharpe_ajustado y haircut (fracción del Sharpe que se
        pierde: (SR − HSR) / SR; 1.0 si el ajustado es 0). Un Sharpe ≤ 0 no tiene nada que recortar.
    """
    gl = n_obs - 1
    t = t_desde_sharpe(sharpe_anual, n_obs, periodos_anio)
    p_s = p_valor(t, gl, dist)
    p_m = ajustar_p_suelto(p_s, n_pruebas, metodo)
    hsr = math.copysign(sharpe_desde_t(t_desde_p(p_m, gl, dist), n_obs, periodos_anio), sharpe_anual)
    hc = (sharpe_anual - hsr) / sharpe_anual if sharpe_anual > 0 else float("nan")
    return {"sharpe": sharpe_anual, "t": t, "p_simple": p_s, "p_ajustado": p_m,
            "sharpe_ajustado": hsr if sharpe_anual > 0 else sharpe_anual, "haircut": hc,
            "n_obs": n_obs, "n_pruebas": n_pruebas, "metodo": metodo}


def haircut_sharpe_conjunto(sharpes: Sequence[float], n_obs: Sequence[int] | int, metodo: Metodo = "bhy",
                            periodos_anio: int = 12, dist: Distribucion = "t") -> list[dict]:
    """Haircut de cada estrategia cuando se conocen todas las que se probaron (Holm/BHY con datos reales)."""
    n = np.broadcast_to(np.asarray(n_obs), (len(sharpes),))
    ts = [t_desde_sharpe(s, int(k), periodos_anio) for s, k in zip(sharpes, n)]
    ps = [p_valor(t, int(k) - 1, dist) for t, k in zip(ts, n)]
    adj = ajustar_p(ps, metodo)
    out = []
    for s, k, t, p, pa in zip(sharpes, n, ts, ps, adj):
        hsr = math.copysign(sharpe_desde_t(t_desde_p(pa, int(k) - 1, dist), int(k), periodos_anio), s)
        out.append({"sharpe": s, "t": t, "p_simple": p, "p_ajustado": float(pa),
                    "sharpe_ajustado": hsr if s > 0 else s,
                    "haircut": (s - hsr) / s if s > 0 else float("nan"), "metodo": metodo})
    return out


def umbral_retorno(vol_anual: float, n_obs: int, n_pruebas: int = 1, alfa: float = 0.05,
                   periodos_anio: int = 12, metodo: Literal["sidak", "bonferroni"] = "bonferroni",
                   dist: Distribucion = "normal") -> float:
    """Retorno medio POR PERÍODO mínimo para ser significativo ("profit hurdle", tabla 2 del paper).

    Despeja μ de t = μ / (σ_periodo / √n_obs) con el t crítico ajustado por `n_pruebas`.
    La tabla 2 usa la normal; con `n_pruebas` = 1 es el umbral de una prueba simple.
    """
    alfa_ind = alfa / n_pruebas if metodo == "bonferroni" else -math.expm1(math.log1p(-alfa) / n_pruebas)
    t_crit = t_desde_p(alfa_ind, n_obs - 1, dist)
    return t_crit * (vol_anual / math.sqrt(periodos_anio)) / math.sqrt(n_obs)


# ── autocorrelación (Lo, 2002) ────────────────────────────────────────────────

def sharpe_lo(retornos: Sequence[float], periodos_anio: int = 252, max_lag: int = 10,
              rf_periodo: float = 0.0) -> dict:
    """Sharpe anualizado corregido por autocorrelación (Lo, 2002).

    SR_anual = η(q) · SR_periodo, η(q) = q / √(q + 2 Σ_{k=1}^{q−1} (q − k) ρ_k), q = periodos_anio.
    Se usan las autocorrelaciones muestrales hasta `max_lag` y se asume ρ_k = 0 más allá (estimar
    250 rezagos con 3 años de datos es puro ruido). Con ρ = 0 da el √q de siempre.
    """
    r = np.asarray(retornos, dtype=float) - rf_periodo
    r = r[~np.isnan(r)]
    q = periodos_anio
    sr_p = r.mean() / r.std(ddof=1)
    x = r - r.mean()
    den = float(np.dot(x, x))
    rho = [float(np.dot(x[:-k], x[k:]) / den) for k in range(1, min(max_lag, q - 1, len(r) - 1) + 1)]
    suma = sum((q - k) * rk for k, rk in enumerate(rho, start=1))
    eta = q / math.sqrt(max(q + 2 * suma, 1e-12))
    return {"sharpe_iid": sr_p * math.sqrt(q), "sharpe_lo": sr_p * eta, "eta": eta,
            "rho": rho, "n_obs": len(r)}


# ── IC (correlación pronóstico / realizado) ───────────────────────────────────

def n_efectivo(n_obs: int, horizonte: int) -> float:
    """Observaciones independientes de retornos superpuestos: con horizonte h, una de cada h."""
    return n_obs / max(horizonte, 1)


def significancia_ic(ic: float, n_eff: float, dist: Distribucion = "t") -> dict:
    """t-ratio y p-valor de un IC (Pearson): t = IC · √((n − 2) / (1 − IC²)), gl = n − 2."""
    gl = n_eff - 2
    if gl <= 0 or ic is None or not np.isfinite(ic):
        return {"ic": ic, "n_eff": n_eff, "t": float("nan"), "p": float("nan")}
    t = ic * math.sqrt(gl / max(1 - ic * ic, 1e-12))
    return {"ic": ic, "n_eff": n_eff, "t": t, "p": p_valor(t, gl, dist)}


def ic_desde_p(p: float, n_eff: float, signo: float = 1.0, dist: Distribucion = "t") -> float:
    """IC equivalente a un p-valor (análogo del haircut Sharpe): r = t / √(gl + t²)."""
    gl = n_eff - 2
    t = t_desde_p(p, gl, dist)
    return math.copysign(t / math.sqrt(gl + t * t), signo)
