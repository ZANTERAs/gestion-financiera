"""Etapa 4a: pronóstico de retorno a 20 ruedas (vendor/forecast_daily) sobre el top N del embudo."""
from __future__ import annotations

import contextlib
import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import pandas as pd

from adapters import importar_vendor
from core import data, fx
from core.config import Config

log = logging.getLogger(__name__)

COLUMNAS = ["ticker", "underlying", "as_of", "ic", "conf", "p_lo", "p50", "p_hi", "q_lo", "q_hi",
            "coverage", "fuente", "vencido", "entrenado_en", "vence_el", "motivo"]
SIN_VENCIMIENTO = 10 ** 6   # max_age_days para forzar el reuso de un modelo vencido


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


def confianza(ic: float | None, ic_min: float, ic_completo: float) -> float:
    """conf = min(1, IC / ic_completo); 0 si IC < ic_min o no hay IC."""
    if ic is None or pd.isna(ic) or ic < ic_min:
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

    for t, r in resultados.items():
        und = trabajos[t][1]
        if "error" in r:
            log.warning("4a %s falló: %s", t, r["error"])
            filas.append({"ticker": t, "underlying": und, "conf": 0.0, "motivo": f"error: {r['error']}"})
            continue
        meta, fc = r["meta"], r["meta"]["forecast"]
        ic = (meta.get("wf_metrics") or {}).get("wf_ic_mean")
        filas.append({
            "ticker": t, "underlying": und, "as_of": pd.Timestamp(fc["from_date"]),
            "ic": ic, "conf": confianza(ic, p["ic_min"], p["ic_completo"]),
            "p_lo": fc["p10_pct"] / 100, "p50": fc["p50_pct"] / 100, "p_hi": fc["p90_pct"] / 100,
            "q_lo": meta["quantiles"][0], "q_hi": meta["quantiles"][-1],
            "coverage": (meta.get("wf_metrics") or {}).get("wf_coverage_mean"),
            "fuente": r["fuente"], "vencido": plan[t] == "vencido", "entrenado_en": meta["trained_at"],
            "vence_el": pd.Timestamp(meta["trained_at"]) + pd.Timedelta(days=p["max_edad_modelo_dias"]),
            "motivo": "",
        })
        log.info("4a %s: P50 %+.1f%%, IC %.3f (%s)", t, fc["p50_pct"], ic or float("nan"), r["fuente"])
    return pd.DataFrame(filas).reindex(columns=COLUMNAS)


def _seguro(f, *a) -> dict:
    """Ejecuta f(*a); devuelve {'error': ...} en vez de propagar."""
    try:
        return f(*a)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
