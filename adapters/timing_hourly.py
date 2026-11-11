"""Etapa 4b: timing a ~1 semana (vendor/timing_hourly). Informativa: no cambia el score S."""
from __future__ import annotations

import contextlib
import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from adapters import importar_vendor
from adapters.forecast_daily import _seguro
from core import data
from core import pruebas_multiples as pm
from core.config import Config

log = logging.getLogger(__name__)

COLUMNAS = ["ticker", "underlying", "aplica", "as_of", "score_4b", "p_lo", "p50", "p_hi", "ventana",
            "fuente", "motivo", "ic", "ic_n_eff", "ic_p", "ic_p_ajustado"]


def significancia_ventana(config_4b: dict) -> dict:
    """IC, n_eff y p-valor de la ventana elegida, con el p ajustado por la cantidad de ventanas probadas.

    La ganadora es la mejor de `all_windows` (4 en el autotune): su IC está inflado por haber elegido
    entre N, por eso se ajusta con Šidák (`pm.ajustar_p_suelto`). n_eff = n_val / horizon (los retornos
    a `horizon` barras se superponen). Informativo: no cambia `entrada_escalonada`. Sin datos → NaN.
    """
    nan = dict.fromkeys(["ic", "ic_n_eff", "ic_p", "ic_p_ajustado"], np.nan)
    ventanas = config_4b.get("all_windows") or []
    elegida = next((v for v in ventanas if v.get("label") == config_4b.get("best_window")), None)
    horizon = (config_4b.get("model_config") or {}).get("horizon")
    if elegida is None or not horizon or not elegida.get("n_val"):
        return nan
    ic = (elegida.get("metrics") or {}).get("ic")
    s = pm.significancia_ic(np.nan if ic is None else float(ic), pm.n_efectivo(elegida["n_val"], horizon))
    p_aj = pm.ajustar_p_suelto(s["p"], len(ventanas), "sidak") if np.isfinite(s["p"]) else np.nan
    return {"ic": s["ic"], "ic_n_eff": s["n_eff"], "ic_p": s["p"], "ic_p_ajustado": p_aj}


def cotiza_en_eeuu(underlying: str) -> bool:
    """El modelo asume sesión regular de EE.UU. (BARS_PER_DAY = 7): sólo símbolos sin sufijo de plaza."""
    return "." not in underlying


def _tunear(ticker: str, und: str, sector: str, etf: str, df: pd.DataFrame, ruta_cfg: str,
            max_edad: int, hilos: int) -> dict:
    """best_config.json reciente → predict (sólo la config ganadora); si no, autotune completo."""
    if hilos:                                  # en un proceso aparte: repartir núcleos
        import torch
        torch.set_num_threads(hilos)
    compare = importar_vendor("timing_hourly/src", "compare")
    predict = importar_vendor("timing_hourly/src", "predict")
    ruta = Path(ruta_cfg)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta.with_suffix(".log"), "a", encoding="utf-8") as f, contextlib.redirect_stdout(f):
        print(f"\n===== {datetime.now():%Y-%m-%d %H:%M} {ticker} ({und}) =====")
        guardada = json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else None
        if guardada:
            edad = datetime.now(timezone.utc) - pd.Timestamp(guardada["selected_at_utc"]).to_pydatetime()
        if guardada and edad.days < max_edad:
            r = predict.predict_from_config(df, guardada)
            fc = {"p10": r["fc_p10"], "p50": r["fc_p50"], "p90": r["fc_p90"]}
            return {"config": guardada, "forecast": fc, "fuente": "reusado"}
        out = compare.autotune(df, und, sector, etf, out_path=ruta)
        return {"config": out["payload"], "forecast": out["payload"]["best_forecast"], "fuente": "autotune"}


def run(tickers: list[str], cfg: Config, sectores: pd.Series) -> pd.DataFrame:
    """Timing por ticker. Los subyacentes que no cotizan en EE.UU. quedan con aplica=False y motivo."""
    p, cache = cfg["pronostico"], cfg.ruta("cache")
    compare = importar_vendor("timing_hourly/src", "compare")
    filas, trabajos = [], {}
    for t in tickers:
        und = cfg.underlying(t)
        if not cotiza_en_eeuu(und):
            filas.append({"ticker": t, "underlying": und, "aplica": False,
                          "motivo": "subyacente fuera de EE.UU. (el modelo asume sesión US de 7 barras)"})
            continue
        etf = compare.SECTOR_TO_ETF.get(sectores.get(t, ""), "SPY")
        try:
            h = lambda x: data.cargar_horario(x, cache)
            with contextlib.redirect_stdout(open(os.devnull, "w", encoding="utf-8")):
                df = compare.build_hourly_features(h(und), h("SPY")["Close"], h(etf)["Close"])
        except Exception as e:
            filas.append({"ticker": t, "underlying": und, "aplica": False, "motivo": f"sin datos horarios: {e}"})
            continue
        trabajos[t] = (t, und, sectores.get(t, ""), etf, df,
                       str(cache / "modelos" / "timing_hourly" / f"{und}_best_config.json"),
                       p["max_edad_modelo_dias"], 0)

    procesos = max(1, min(p["procesos"], len(trabajos) or 1))
    hilos = max(1, (os.cpu_count() or 2) // procesos)
    trabajos = {t: a[:-1] + (hilos,) for t, a in trabajos.items()}
    log.info("4b: %d tickers en EE.UU., %d procesos × %d hilos", len(trabajos), procesos, hilos)
    if procesos == 1:
        resultados = {t: _seguro(_tunear, *a[:-1], 0) for t, a in trabajos.items()}
    else:
        with ProcessPoolExecutor(max_workers=procesos) as ex:
            futuros = {t: ex.submit(_tunear, *a) for t, a in trabajos.items()}
            resultados = {t: _seguro(f.result) for t, f in futuros.items()}

    for t, r in resultados.items():
        und, df = trabajos[t][1], trabajos[t][4]
        if "error" in r:
            log.warning("4b %s falló: %s", t, r["error"])
            filas.append({"ticker": t, "underlying": und, "aplica": False, "motivo": f"error: {r['error']}"})
            continue
        fc = r["forecast"]
        filas.append({"ticker": t, "underlying": und, "aplica": True, "as_of": df.index.max(),
                      "score_4b": r["config"]["best_score"], "p_lo": fc["p10"] / 100, "p50": fc["p50"] / 100,
                      "p_hi": fc["p90"] / 100, "ventana": r["config"]["best_window"], "fuente": r["fuente"],
                      "motivo": "", **significancia_ventana(r["config"])})
        log.info("4b %s: P50 1 sem %+.2f%%, score %.2f (%s)", t, fc["p50"], r["config"]["best_score"], r["fuente"])
    out = pd.DataFrame(filas).reindex(columns=COLUMNAS)
    out["as_of"] = pd.to_datetime(out["as_of"], utc=True).dt.tz_localize(None)
    return out
