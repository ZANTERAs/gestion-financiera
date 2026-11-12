"""Etapa 4a: pronóstico de retorno a 20 ruedas (vendor/forecast_daily) sobre el top N del embudo."""
from __future__ import annotations

import contextlib
import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from adapters import importar_vendor
from core import data, fx
from core import pruebas_multiples as pm
from core.config import Config

log = logging.getLogger(__name__)

COLUMNAS = ["ticker", "underlying", "as_of", "ic", "conf", "p_lo", "p50", "p_hi", "q_lo", "q_hi",
            "coverage", "fuente", "vencido", "entrenado_en", "vence_el", "motivo",
            "ic_n_eff", "ic_t", "ic_p", "ic_p_ajustado", "ic_significativo"]
SIN_VENCIMIENTO = 10 ** 6   # max_age_days para forzar el reuso de un modelo vencido
SIGNIFICANCIA = {"alfa": 0.05, "metodo": "bhy"}   # default de `pronostico.significancia` (configs viejas)


def secuencias_test_wf(n_rows: int, window: int | None = None, horizon: int | None = None,
                       splits: int | None = None, burn_in: float | None = None) -> int:
    """Secuencias de test que suma el walk-forward de vendor/forecast_daily (`walk_forward_evaluate`).

    Copia su lógica de índices: burn = int(n · burn_in), fold = (n − burn) // splits, len_X = n − window −
    horizon; por fold k, train_end = burn + k·fold, test_end = min(train_end + fold, n), corta si
    test_end − train_end < window + horizon + 5 y suma min(test_end − window + 1, len_X) − (train_end −
    window). Igual que el vendor, un fold con menos de 2 secuencias no cuenta. Los parámetros que no se
    pasan se leen del módulo vendorizado (WINDOW, HORIZON, WF_SPLITS, WF_BURN_IN).
    """
    if None in (window, horizon, splits, burn_in):
        fd = importar_vendor("forecast_daily", "main")
        window = fd.WINDOW if window is None else window
        horizon = fd.HORIZON if horizon is None else horizon
        splits = fd.WF_SPLITS if splits is None else splits
        burn_in = fd.WF_BURN_IN if burn_in is None else burn_in
    burn = int(n_rows * burn_in)
    fold = (n_rows - burn) // splits
    len_x = n_rows - window - horizon
    total = 0
    for k in range(splits):
        train_end = burn + k * fold
        test_end = min(train_end + fold, n_rows)
        if test_end - train_end < window + horizon + 5:
            break
        seqs = min(test_end - window + 1, len_x) - (train_end - window)
        total += seqs if seqs >= 2 else 0          # vendor: `if len(Xt) < 2: continue`
    return total


def significancia(fc: pd.DataFrame, n_rows: pd.Series, alfa: float, metodo: str) -> pd.DataFrame:
    """Agrega a la salida de 4a el t y p-valor de cada IC y su p-valor ajustado entre los tickers.

    n_eff = secuencias de test del walk-forward / horizonte (los retornos a 20 ruedas se superponen).
    `ic_p_ajustado` ajusta por pruebas múltiples (`metodo`) sólo entre los tickers con IC: los que no
    tienen modelo o fallaron quedan en NaN y no cuentan como prueba. Informativo: no cambia `conf`.

    Args:
        fc: salida de `run` (columnas ticker e ic).
        n_rows: filas de entrenamiento por ticker (`meta["n_rows"]`).
        alfa: nivel de significancia para `ic_significativo`.
        metodo: 'bhy', 'holm', 'bonferroni' o 'sidak' (`pm.ajustar_p`).
    """
    horizon = importar_vendor("forecast_daily", "main").HORIZON
    out = fc.copy()
    n = out.ticker.map(n_rows)
    out["ic_n_eff"] = [secuencias_test_wf(int(x)) / horizon if pd.notna(x) else np.nan for x in n]
    s = [pm.significancia_ic(ic, ne) for ic, ne in zip(out.ic.astype(float), out.ic_n_eff)]
    out["ic_t"] = [d["t"] for d in s]
    out["ic_p"] = [d["p"] for d in s]
    out["ic_p_ajustado"] = pm.ajustar_p(out.ic_p.to_numpy(float), metodo)
    sig = (out.ic_p_ajustado <= alfa) & (out.ic.astype(float) > 0)
    out["ic_significativo"] = sig.astype("boolean").mask(out.ic_p_ajustado.isna())
    return out


def edad_modelo(dir_modelo: Path, und: str) -> int | None:
    """Días desde el entrenamiento del ensemble guardado; None si no hay uno reusable."""
    meta = Path(dir_modelo) / f"{und}_model_metadata.json"
    if not meta.exists():
        return None
    m = json.loads(meta.read_text(encoding="utf-8"))
    if "scaler" not in m:                      # metadata vieja: no se puede reusar
        return None
    return (datetime.now() - datetime.fromisoformat(m["trained_at"])).days


def planificar(edades: dict[str, int | None], max_edad: int, max_reentrenos: int) -> dict[str, str]:
    """Qué hacer con cada ticker: 'reusar', 'entrenar', 'vencido' (usa el anterior) o 'sin_modelo'.

    Cada modelo vence a los `max_edad` días de SU entrenamiento. Por corrida se reentrenan
    como máximo `max_reentrenos`: primero los que no tienen modelo (si no, no hay pronóstico),
    después los vencidos más viejos. Así los vencimientos se escalonan solos.
    """
    plan = {t: "reusar" for t, e in edades.items() if e is not None and e < max_edad}
    sin = [t for t, e in edades.items() if e is None]
    vencidos = sorted((t for t, e in edades.items() if e is not None and e >= max_edad), key=lambda t: -edades[t])
    for i, t in enumerate(sin + vencidos):
        plan[t] = "entrenar" if i < max_reentrenos else ("sin_modelo" if edades[t] is None else "vencido")
    return plan


def confianza(ic: float | None, n_eff: float, alfa: float, ic_completo: float) -> float:
    """conf = min(1, IC / ic_completo); 0 si el IC no es significativo al `alfa` en una prueba simple.

    El IC mínimo es el IC crítico para las `n_eff` observaciones independientes del ticker
    (`pm.ic_desde_p(alfa, n_eff)`: ~0,23 con 70, ~0,35 con 32). Sin IC o sin n_eff (≤ 2) → 0.
    """
    if ic is None or pd.isna(ic) or pd.isna(n_eff) or n_eff <= 2 or ic < pm.ic_desde_p(alfa, n_eff):
        return 0.0
    return min(1.0, ic / ic_completo)


def _en_usd(ohlcv: pd.DataFrame, moneda: str, cache: Path) -> pd.DataFrame:
    """Precios del subyacente a USD (el inversor del CEDEAR gana el retorno en USD). Volumen sin tocar.

    Misma conversión que la etapa 1 (`fx.a_usd`: el tipo de cambio se arrastra hacia adelante, nunca
    hacia atrás); las ruedas anteriores al primer dato de tipo de cambio se descartan.
    """
    if moneda == "USD":
        return ohlcv
    precios = ["Open", "High", "Low", "Close"]
    out = ohlcv.copy()
    out[precios] = fx.a_usd(ohlcv[precios], data.cargar_diario(f"{moneda}USD=X", cache)["Close"], divide=False)
    return out.dropna(subset=["Close"])


def features(ticker: str, cfg: Config, sector: str) -> tuple[pd.DataFrame, str]:
    """Features diarias del subyacente desde la caché (sin red). Devuelve (df, etf_sector)."""
    fd = importar_vendor("forecast_daily", "main")
    cache, und = cfg.ruta("cache"), cfg.underlying(ticker)
    etf = fd.SECTOR_TO_ETF.get(sector, "SPY")
    moneda = data.cargar_info(und, cache).get("currency") or "USD"
    ohlcv = _en_usd(data.cargar_diario(und, cache), moneda, cache)
    try:
        earn = data.cargar_earnings(und, cache)
        earn = earn.tz_localize(None) if earn.tz is not None else earn
    except FileNotFoundError:
        earn = pd.DatetimeIndex([])
    cierre = lambda t: data.cargar_diario(t, cache)["Close"]
    with contextlib.redirect_stdout(open(os.devnull, "w", encoding="utf-8")):
        df = fd.build_features(ohlcv, cierre("SPY"), cierre(etf), cierre("^TNX"), earn)
    return df, etf


def _pronosticar(ticker: str, und: str, sector: str, etf: str, df: pd.DataFrame, dir_modelo: str,
                 accion: str, hilos: int) -> dict:
    """Ejecuta la acción planificada: reusar el ensemble (aunque esté vencido) o entrenar uno nuevo."""
    if hilos:                                  # en un proceso aparte: repartir núcleos
        import torch
        torch.set_num_threads(hilos)
    fd = importar_vendor("forecast_daily", "main")
    Path(dir_modelo).mkdir(parents=True, exist_ok=True)
    with open(Path(dir_modelo) / "salida.log", "a", encoding="utf-8") as f, contextlib.redirect_stdout(f):
        print(f"\n===== {datetime.now():%Y-%m-%d %H:%M} {ticker} ({und}) =====")
        if accion == "entrenar":
            meta = fd.train_and_forecast(df, und, sector, etf, dir_modelo)
            meta.pop("_plot", None)
        else:
            meta = fd.forecast_from_saved(df, und, dir_modelo, max_age_days=SIN_VENCIMIENTO)
            if meta is None:
                raise RuntimeError("no se pudo cargar el modelo guardado")
    return {"meta": meta, "fuente": {"entrenar": "entrenado", "reusar": "reusado",
                                     "vencido": "vencido (modelo anterior)"}[accion]}


def run(tickers: list[str], cfg: Config, sectores: pd.Series) -> pd.DataFrame:
    """Pronóstico 20d por ticker; una falla individual se registra y no corta la etapa.

    Returns:
        DataFrame con ic (promedio del walk-forward), conf, banda p_lo/p50/p_hi (decimales,
        retorno en USD a 20 ruedas), cuantiles de la banda, coverage del walk-forward y
        si el modelo se reusó, se entrenó o se usó vencido (cupo de reentrenos agotado).
    """
    p = cfg["pronostico"]
    cache = cfg.ruta("cache")
    procesos = max(1, min(p["procesos"], len(tickers)))
    hilos = max(1, (os.cpu_count() or 2) // procesos)
    dirs = {t: cache / "modelos" / "forecast_daily" / cfg.underlying(t) for t in tickers}
    plan = planificar({t: edad_modelo(dirs[t], cfg.underlying(t)) for t in tickers},
                      p["max_edad_modelo_dias"], p["max_reentrenos_por_corrida"])
    trabajos, filas = {}, []
    for t in tickers:
        und = cfg.underlying(t)
        if plan[t] == "sin_modelo":
            filas.append({"ticker": t, "underlying": und, "conf": 0.0,
                          "motivo": "sin modelo y sin cupo de reentreno en esta corrida"})
            continue
        try:
            df, etf = features(t, cfg, sectores.get(t, "Unknown"))
        except Exception as e:
            filas.append({"ticker": t, "underlying": und, "conf": 0.0, "motivo": f"sin datos: {e}"})
            continue
        trabajos[t] = (t, und, sectores.get(t, "Unknown"), etf, df, str(dirs[t]), plan[t], hilos)

    log.info("4a: %d tickers (entrenar %s; vencidos sin cupo %s), %d procesos × %d hilos", len(trabajos),
             [t for t in plan if plan[t] == "entrenar"], [t for t in plan if plan[t] == "vencido"], procesos, hilos)
    if procesos == 1:
        resultados = {t: _seguro(_pronosticar, *a[:-1], 0) for t, a in trabajos.items()}
    else:
        with ProcessPoolExecutor(max_workers=procesos) as ex:
            futuros = {t: ex.submit(_pronosticar, *a) for t, a in trabajos.items()}
            resultados = {t: _seguro(f.result) for t, f in futuros.items()}

    n_rows = {}
    for t, r in resultados.items():
        und = trabajos[t][1]
        if "error" in r:
            log.warning("4a %s falló: %s", t, r["error"])
            filas.append({"ticker": t, "underlying": und, "conf": 0.0, "motivo": f"error: {r['error']}"})
            continue
        meta, fc = r["meta"], r["meta"]["forecast"]
        n_rows[t] = meta.get("n_rows")
        ic = (meta.get("wf_metrics") or {}).get("wf_ic_mean")
        filas.append({
            "ticker": t, "underlying": und, "as_of": pd.Timestamp(fc["from_date"]),
            "ic": ic,
            "p_lo": fc["p10_pct"] / 100, "p50": fc["p50_pct"] / 100, "p_hi": fc["p90_pct"] / 100,
            "q_lo": meta["quantiles"][0], "q_hi": meta["quantiles"][-1],
            "coverage": (meta.get("wf_metrics") or {}).get("wf_coverage_mean"),
            "fuente": r["fuente"], "vencido": plan[t] == "vencido", "entrenado_en": meta["trained_at"],
            "vence_el": pd.Timestamp(meta["trained_at"]) + pd.Timedelta(days=p["max_edad_modelo_dias"]),
            "motivo": "",
        })
        log.info("4a %s: P50 %+.1f%%, IC %.3f (%s)", t, fc["p50_pct"], ic or float("nan"), r["fuente"])
    sig = {**SIGNIFICANCIA, **p.get("significancia", {})}
    out = significancia(pd.DataFrame(filas).reindex(columns=COLUMNAS), pd.Series(n_rows, dtype=float),
                        sig["alfa"], sig["metodo"])
    out["conf"] = [confianza(ic, n, p["ic_min_alfa"], p["ic_completo"]) for ic, n in zip(out.ic, out.ic_n_eff)]
    log.info("4a significancia (%s, alfa %.2f): %d de %d IC significativos", sig["metodo"], sig["alfa"],
             out.ic_significativo.sum(), out.ic_p.notna().sum())
    return out.reindex(columns=COLUMNAS)


def _seguro(f, *a) -> dict:
    """Ejecuta f(*a); devuelve {'error': ...} en vez de propagar."""
    try:
        return f(*a)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
