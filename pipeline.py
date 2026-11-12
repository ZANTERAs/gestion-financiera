"""CLI del pipeline de gestión de cartera.

Uso:
    python pipeline.py                 # todas las etapas
    python pipeline.py --fast          # saltea 4a y 4b
    python pipeline.py --only 3        # sólo una etapa (lee salidas previas de runs/<fecha>/)
    python pipeline.py --from 5        # desde una etapa hasta el final
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import re
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from core import config as config_mod
from core import data, fx, schemas
from core.config import Config

log = logging.getLogger("pipeline")

ETAPAS = ["1", "2", "3", "4a", "4b", "5", "6", "7"]
LENTAS = {"4a", "4b"}  # las que saltea --fast


# ── run.json ──────────────────────────────────────────────────────────────────

def actualizar_run(run_dir: Path, etapa: str | None = None, **campos: Any) -> dict[str, Any]:
    """Mergea `campos` en run_dir/run.json.

    `excluidos` reemplaza sólo las entradas de `etapa`, para que re-correr una
    etapa no deje exclusiones viejas ni pise las de otras etapas.
    """
    ruta = run_dir / "run.json"
    run = json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else {"excluidos": {}}
    excluidos = campos.pop("excluidos", None)
    if excluidos is not None:
        if etapa is None:
            raise ValueError("excluidos requiere etapa")
        run["excluidos"] = {t: e for t, e in run["excluidos"].items() if e["etapa"] != etapa}
        run["excluidos"].update(excluidos)
    run.update(campos)
    ruta.write_text(json.dumps(run, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return run


def commits_submodules(raiz: Path) -> dict[str, str]:
    """Commit HEAD de cada submodule en vendor/."""
    out = {}
    for d in sorted((raiz / "vendor").iterdir()):
        if d.is_dir():
            r = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True)
            out[d.name] = r.stdout.strip() or "desconocido"
    return out


# ── etapas ────────────────────────────────────────────────────────────────────

def commit_monorepo(raiz: Path) -> str:
    """HEAD del monorepo, con "+cambios" si hay archivos modificados sin commitear."""
    head = subprocess.run(["git", "-C", str(raiz), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    sucio = subprocess.run(["git", "-C", str(raiz), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True).stdout.strip()
    return (head or "desconocido") + ("+cambios" if sucio else "")


def corrida_anterior(run_dir: Path, cfg: Config) -> Path | None:
    """Última corrida completa anterior (runs/AAAA-MM-DD con weights.csv; nunca una -fast)."""
    raiz = cfg.ruta("runs")
    if not raiz.exists():
        return None
    previas = [d for d in raiz.iterdir() if re.fullmatch(r"\d{4}-\d{2}-\d{2}", d.name) and d.name < run_dir.name[:10]
               and (d / "weights.csv").exists()]
    return max(previas, default=None)


def hash_decisiones_de(run_dir: Path, cfg: Config) -> str | None:
    """hash_decisiones de una corrida: el de run.json o, en las viejas, calculado desde su config registrada
    y su universe.csv (sin universe.csv, el universo de hoy). None si la carpeta no tiene registro."""
    ruta = run_dir / "run.json"
    run = json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else {}
    if run.get("hash_decisiones") or "config" not in run:
        return run.get("hash_decisiones")
    u = run_dir / "universe.csv"
    universo = pd.read_csv(u) if u.exists() else cfg.universo
    return Config(raw=run["config"], universo=universo, raiz=cfg.raiz).hash_decisiones


COLUMNAS_PRUEBAS = ["fecha", "carpeta", "modo", "config_hash", "hash_decisiones", "commit", "sharpe", "t", "n_obs",
                    "vueltas"]


def fila_prueba(run_dir: Path, cfg: Config) -> dict:
    """Fila de pruebas.csv de una corrida: su registro en run.json y el Sharpe de la cartera en risk.json."""
    from adapters import risk_r

    leer = lambda n: json.loads((run_dir / n).read_text(encoding="utf-8")) if (run_dir / n).exists() else {}
    run, riesgo = leer("run.json"), leer("risk.json")
    c = risk_r.significancia(riesgo, 1, 1)["series"]["Cartera"] if "equity" in riesgo else {}  # Sharpe y t no dependen de N
    return {"fecha": str(run.get("fecha", run_dir.name))[:10], "carpeta": run_dir.name, "modo": run.get("modo"),
            "config_hash": run.get("config_hash"), "hash_decisiones": hash_decisiones_de(run_dir, cfg),
            "commit": run.get("commit"), "sharpe": c.get("sharpe_iid"), "t": c.get("t"), "n_obs": c.get("n_obs"),
            "vueltas": (run.get("riesgo") or {}).get("vueltas")}


def registro_pruebas(raiz: Path, cfg: Config) -> pd.DataFrame:
    """`<raiz>/pruebas.csv` (raiz = runs/): una fila por corrida. Si no existe, se arma con las que ya hay."""
    ruta = raiz / "pruebas.csv"
    if ruta.exists():
        return pd.read_csv(ruta, dtype={"config_hash": str, "hash_decisiones": str, "commit": str})
    filas = [fila_prueba(d, cfg) for d in sorted(raiz.iterdir()) if (d / "run.json").exists()] if raiz.exists() else []
    return pd.DataFrame(filas, columns=COLUMNAS_PRUEBAS)


def registrar_prueba(cfg: Config, run_dir: Path) -> None:
    """Agrega (o reemplaza: idempotente por carpeta) la fila de esta corrida en el pruebas.csv de su carpeta."""
    reg = registro_pruebas(run_dir.parent, cfg)
    filas = [f for f in reg.to_dict("records") if f["carpeta"] != run_dir.name] + [fila_prueba(run_dir, cfg)]
    pd.DataFrame(filas, columns=COLUMNAS_PRUEBAS).sort_values("carpeta").to_csv(
        run_dir.parent / "pruebas.csv", index=False, float_format="%.10g")   # %.10g: re-leer y re-escribir no cambia el archivo


def n_pruebas(cfg: Config, run_dir: Path) -> int:
    """N de Harvey & Liu: `hash_decisiones` distintos en pruebas.csv, con esta corrida en vez de su fila anterior."""
    reg = registro_pruebas(run_dir.parent, cfg)
    otras = set(reg.loc[reg.carpeta != run_dir.name, "hash_decisiones"].dropna())
    return len((otras | {hash_decisiones_de(run_dir, cfg)}) - {None}) or 1


def pesos_anteriores(run_dir: Path) -> pd.DataFrame | None:
    """weights.csv de la corrida anterior que registró la etapa 0 (run.json: corrida_anterior)."""
    ruta = run_dir / "run.json"
    prev = json.loads(ruta.read_text(encoding="utf-8")).get("corrida_anterior") if ruta.exists() else None
    return pd.read_csv(Path(prev) / "weights.csv", keep_default_na=False, na_values=[""]) if prev else None


def previos_cedear(run_dir: Path) -> pd.Series | None:
    """ticker → peso de los CEDEARs con peso > 0 en la corrida anterior (histéresis y banda)."""
    w = pesos_anteriores(run_dir)
    if w is None:
        return None
    w = w[(w.bloque == "cedear") & (w.peso > 0)]
    return w.set_index("ticker").peso


def etapa_0(cfg: Config, run_dir: Path, etapas: list[str] = ETAPAS) -> None:
    """Config: registra en run.json la config, su hash, los commits, el universo y la corrida anterior.

    Ese registro describe a weights.csv: lo escribe sólo una llamada que corre la etapa 5 o la 6 (las que
    arman weights.csv), o la primera de la carpeta. Cualquier otra (ej. --only 7 para rehacer un reporte)
    lo conserva; si la config o el código cambiaron, avisa y suma la llamada a `reejecuciones`.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    ruta = run_dir / "run.json"
    run = json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else {}
    actual = {"config_hash": cfg.hash, "submodules": commits_submodules(config_mod.RAIZ),
              "commit": commit_monorepo(config_mod.RAIZ)}
    if {"5", "6"} & set(etapas) or "config_hash" not in run:
        cfg.universo.to_csv(run_dir / "universe.csv", index=False)   # la atribución lo usa la semana siguiente
        prev = corrida_anterior(run_dir, cfg)
        actualizar_run(run_dir, fecha=run_dir.name, config=cfg.raw, **actual, hash_decisiones=cfg.hash_decisiones,
                       corrida_anterior=str(prev) if prev else None)
    elif any(run.get(k) != v for k, v in actual.items()):
        log.warning("config o código distintos de los que armaron weights.csv: run.json conserva el registro "
                    "y suma esta llamada (etapas %s) a 'reejecuciones'", ", ".join(etapas))
        actualizar_run(run_dir, reejecuciones=[*run.get("reejecuciones", []),
                                               {"etapas": etapas, "config": cfg.raw, **actual}])


def completar_prima_ar(cfg: Config, run_dir: Path, ingesta: bool) -> None:
    """Completa en `cfg` la prima AR con el último riesgo país de Rava (pb / 10.000), aunque sea intradiario.

    Sólo si config.yaml trae `rava` y no trae `valor` (el valor manual gana). Si esta llamada no corre la
    ingesta, usa la prima que registró la corrida en run.json, para no mezclar valores dentro de una misma
    corrida; si no hay registro, la de la caché. Si el dato tiene más de `vence_dias`, la deja vacía y la
    etapa 3 corta por prima sin valor.
    """
    ar = cfg["valuacion"]["prima_pais"].get("AR") or {}
    if not ar.get("rava") or ar.get("valor") is not None:
        return
    ruta = run_dir / "run.json"
    reg = json.loads(ruta.read_text(encoding="utf-8")).get("config", {}) if ruta.exists() else {}
    previa = reg.get("valuacion", {}).get("prima_pais", {}).get("AR", {})
    if not ingesta and previa.get("valor") is not None:
        ar.update(valor=previa["valor"], fecha=previa.get("fecha"))
        return
    try:
        rp = data.cargar_diario(ar["rava"].replace(" ", "_"), cfg.ruta("cache"))["Close"]
    except FileNotFoundError:
        log.warning("no hay riesgo país de Rava en la caché: la prima AR queda vacía")
        return
    fecha = rp.index.max().date()
    if (date.today() - fecha).days > ar.get("vence_dias", 7):
        log.warning("riesgo país de Rava al %s (> %s días): la prima AR queda vacía", fecha, ar.get("vence_dias", 7))
        return
    ar.update(valor=round(float(rp.iloc[-1]) / 10_000, 6), fecha=fecha.isoformat())
    log.info("prima AR %.4f: riesgo país %.0f pb al %s (Rava)", ar["valor"], rp.iloc[-1], fecha)


def config_de_corrida(cfg: Config, run_dir: Path) -> Config:
    """`cfg` con la config que registró run_dir/run.json (la que armó weights.csv). Las claves que esa
    corrida no tenía (código posterior) salen de `cfg`."""
    reg = json.loads((run_dir / "run.json").read_text(encoding="utf-8")).get("config", {})
    raw = {s: {**v, **reg.get(s, {})} if isinstance(v, dict) else reg.get(s, v) for s, v in cfg.raw.items()}
    return dataclasses.replace(cfg, raw=raw)


def precios_usd(cfg: Config, cierres: pd.DataFrame, monedas: dict[str, str]) -> tuple[pd.DataFrame, pd.Series]:
    """Arma la tabla fecha × ticker (símbolo BYMA) de cierres en USD, más MERVAL.

    - CEDEAR: precio del subyacente, convertido con `<MON>USD=X` si no cotiza en USD.
    - Local y benchmark: precio en ARS / CCL implícito.

    Args:
        cfg: configuración.
        cierres: cierres en moneda original, columnas = tickers de Yahoo.
        monedas: ticker de Yahoo → moneda de cotización (de `info["currency"]`).

    Returns:
        (precios en USD, serie CCL).
    """
    ccl = fx.ccl_implicito(cierres, [tuple(p) for p in cfg["ingesta"]["ccl_pares"]])
    cols: dict[str, pd.Series] = {}
    for fila in cfg.universo.itertuples():
        und = fila.underlying
        if und not in cierres:
            continue
        serie = cierres[und].dropna()
        mon = monedas.get(und, "USD")
        if fila.tipo == "local":
            cols[fila.cedear] = fx.a_usd(serie, ccl)
        elif mon == "USD":
            cols[fila.cedear] = serie
        elif f"{mon}USD=X" in cierres:
            cols[fila.cedear] = fx.a_usd(serie, cierres[f"{mon}USD=X"].dropna(), divide=False)
        else:
            log.warning("%s cotiza en %s y no hay tipo de cambio; se excluye", und, mon)
    bench = cfg["ingesta"]["benchmark"]
    if bench in cierres:
        cols["MERVAL"] = fx.a_usd(cierres[bench].dropna(), ccl)
    tabla = pd.DataFrame(cols).sort_index().dropna(how="all")
    return schemas.PRECIOS_USD.validate(tabla), ccl


def fundamentals(cfg: Config, unders: list[str]) -> pd.DataFrame:
    """Sector por símbolo BYMA (`sector_override` de universe.csv si tiene valor; si no, `info["sector"]`
    de Yahoo) e industria de Yahoo (regla de financieras de la etapa 3)."""
    filas = []
    for fila in cfg.universo[cfg.universo.underlying.isin(unders)].itertuples():
        try:
            info = data.cargar_info(fila.underlying, cfg.ruta("cache"))
        except FileNotFoundError:
            continue                           # sin info: la etapa 1 ya lo excluye
        sector = info.get("sector")
        usado = fila.sector_override if isinstance(fila.sector_override, str) and fila.sector_override else sector
        if not usado:
            log.warning("%s sin sector en Yahoo; se usa 'Sin sector'", fila.cedear)
        filas.append({"ticker": fila.cedear, "underlying": fila.underlying,
                      "sector": usado or "Sin sector", "sector_yahoo": sector, "industria": info.get("industry")})
    return schemas.FUNDAMENTALS.validate(
        pd.DataFrame(filas, columns=["ticker", "underlying", "sector", "sector_yahoo", "industria"]))


def sectores(run_dir: Path, columna: str = "sector") -> pd.Series:
    """ticker → `columna` (sector usado o industria de Yahoo), de fundamentals.parquet (etapa 1)."""
    f = schemas.FUNDAMENTALS.validate(pd.read_parquet(run_dir / "fundamentals.parquet"))
    return f.set_index("ticker")[columna]


def etapa_1(cfg: Config, run_dir: Path, fast: bool = False) -> None:
    """Ingesta: única etapa con red. Llena la caché y escribe prices_usd/ccl del día."""
    cache, ing = cfg.ruta("cache"), cfg["ingesta"]
    ttl, hilos = ing["ttl_horas"], ing["hilos"]
    u = cfg.universo
    unders = u["underlying"].tolist()
    cedears = u.loc[u.tipo == "cedear", "underlying"].tolist()
    pares = [x for p in ing["ccl_pares"] for x in p[:2]]

    log.info("info de %d tickers", len(unders))
    fallos_info = data.descargar_info(unders, cache, ttl["info"], hilos)
    monedas = {}
    for t in unders:
        try:
            monedas[t] = data.cargar_info(t, cache).get("currency") or "USD"
        except FileNotFoundError:
            pass
    fx_tk = sorted({f"{m}USD=X" for t, m in monedas.items() if m not in ("USD", "ARS")})

    contexto = [*ing["mercado"], *ing["etfs_sector"], *fx_tk]
    diarios = list(dict.fromkeys(unders + pares + contexto))
    log.info("precios diarios de %d tickers", len(diarios))
    fallos_diario = data.descargar_diario(diarios, cache, ing["anios_diario"], ttl["precios"])
    # S&P dejó de calcular el MERVAL el 16/10/2026 (desde el 19/10 es el MSCI MERVAL) y Yahoo no lo sigue
    data.descargar_rava(ing["benchmark"], "MERVAL", cache, ttl["precios"])
    diarios.append(ing["benchmark"])
    ar = cfg["valuacion"]["prima_pais"].get("AR") or {}
    if ar.get("rava") and ar.get("valor") is None:      # la prima AR sale del riesgo país (completar_prima_ar)
        data.descargar_rava(ar["rava"].replace(" ", "_"), ar["rava"], cache, ttl["precios"])

    log.info("estados contables de %d CEDEARs", len(cedears))
    fallos_estados = data.descargar_estados(cedears, cache, ttl["estados"], hilos)

    if not fast:
        horarios = list(dict.fromkeys(cedears + ["SPY", *ing["etfs_sector"]]))
        log.info("precios horarios de %d tickers", len(horarios))
        data.descargar_horario(horarios, cache, ttl["horario"])
        data.descargar_earnings(cedears, cache, ttl["earnings"], hilos)

    tabla, ccl = precios_usd(cfg, data.cierres(diarios, cache), monedas)
    tabla.to_parquet(run_dir / "prices_usd.parquet")
    ccl.to_frame().to_parquet(run_dir / "ccl.parquet")
    fundamentals(cfg, unders).to_parquet(run_dir / "fundamentals.parquet")

    excluidos = {}
    for fila in u.itertuples():
        und = fila.underlying
        motivo = fallos_diario.get(und) or (fallos_info.get(und) and f"sin info: {fallos_info[und]}")
        if not motivo and fila.cedear not in tabla:
            motivo = "sin precio en USD"
        if motivo:
            excluidos[fila.cedear] = {"etapa": "1", "motivo": motivo}
    for und, m in fallos_estados.items():
        ced = u.loc[u.underlying == und, "cedear"].iloc[0]
        excluidos.setdefault(ced, {"etapa": "1", "motivo": f"sin estados contables: {m}"})
    actualizar_run(run_dir, etapa="1", excluidos=excluidos)
    log.info("etapa 1 lista: %d tickers en USD, CCL último %.2f, %d excluidos",
             tabla.shape[1], ccl.iloc[-1], len(excluidos))


def etapa_2(cfg: Config, run_dir: Path) -> None:
    """Screening: heat score de los CEDEARs que sobrevivieron la ingesta."""
    from adapters import heat

    excl = _excluidos(run_dir, etapa="1")
    tickers = [t for t in cfg.universo.query("tipo == 'cedear'").cedear if t not in excl]
    df = heat.run(tickers, cfg)
    df.to_parquet(run_dir / "heat_scores.parquet")
    log.info("etapa 2 lista: %d CEDEARs; top 10 de heat = %s", len(df), ", ".join(df.ticker.head(10)))


def elegibles(run_dir: Path, cfg: Config) -> pd.DataFrame:
    """Elegibles de la etapa 3 (pasan todo salvo el umbral de upside) con heat, sector, prioridad y
    score S, ordenados por prioridad. `pasa` marca a los aprobados (upside ≥ entrada_upside_min)."""
    from portfolio import build

    val = schemas.VALUACION.validate(pd.read_parquet(run_dir / "valuation.parquet"))
    heat = schemas.HEAT.validate(pd.read_parquet(run_dir / "heat_scores.parquet"))
    c = val.loc[val.elegible, ["ticker", "upside", "p_subvaluada", "p_imputada", "pasa"]].merge(
        heat[["ticker", "heat"]], on="ticker")
    c["sector"] = c.ticker.map(sectores(run_dir))
    c["prima_pendiente"] = c.ticker.map(cfg.universo.set_index("cedear")["prima_pendiente"])
    c["prioridad"] = build.prioridad(c) if len(c) else []
    c["score"] = build.score(c, cfg) if len(c) else []
    return c.sort_values("prioridad", ascending=False, ignore_index=True)


def etapa_3(cfg: Config, run_dir: Path) -> None:
    """Valuación de todo el universo screeneado y selección con histéresis (run.json: top_pronostico)."""
    from adapters import valuation
    from portfolio import build

    heat_df = schemas.HEAT.validate(pd.read_parquet(run_dir / "heat_scores.parquet"))
    df = valuation.run(heat_df.ticker.tolist(), cfg, sectores(run_dir, "industria"))
    df.to_parquet(run_dir / "valuation.parquet")
    el = elegibles(run_dir, cfg)
    previos = previos_cedear(run_dir)
    cands = df[["ticker", "elegible", "upside", "motivo"]].merge(el[["ticker", "prioridad"]], on="ticker", how="left")
    seleccion, salen, no_entran = build.seleccionar(cands, [] if previos is None else previos.index, cfg)
    excluidos = {r.ticker: {"etapa": "3", "motivo": r.motivo} for r in df.itertuples()
                 if r.ticker not in seleccion and not r.pasa}
    excluidos |= {t: {"etapa": "3", "motivo": m} for t, m in no_entran.items()}
    excluidos |= {t: {"etapa": "3", "motivo": f"sale de la cartera: {m}"} for t, m in salen.items()}
    previas = set(previos.index) if previos is not None else set()
    actualizar_run(run_dir, etapa="3", excluidos=excluidos, top_pronostico=seleccion,
                   seleccion={"quedan": [t for t in seleccion if t in previas],
                              "entran": [t for t in seleccion if t not in previas], "salen": salen})
    log.info("etapa 3 lista: %d/%d aprobados; cartera (%d) = %s; salen %s", int(df.pasa.sum()), len(df),
             len(seleccion), ", ".join(seleccion) or "ninguno", ", ".join(salen) or "ninguno")


def candidatos(run_dir: Path, cfg: Config, fast: bool = False) -> pd.DataFrame:
    """Selección de la etapa 3 (run.json:top_pronostico) con pronóstico (4a) y timing (4b) si corrieron.

    Con --fast se ignoran las salidas de 4a/4b y S usa sólo heat y valuación.
    """
    from portfolio import build

    top = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["top_pronostico"]
    el = elegibles(run_dir, cfg)
    c = el[el.ticker.isin(top)].reset_index(drop=True)
    f4a, f4b = run_dir / "forecast_20d.parquet", run_dir / "timing.parquet"
    if not fast and f4a.exists():
        fc = pd.read_parquet(f4a).rename(columns={"p50": "p50_20d"})
        c = c.merge(fc[["ticker", "p50_20d", "conf", "ic"]], on="ticker", how="left")
        c["conf"] = c["conf"].fillna(0.0)
        c["score"] = build.score(c, cfg)
    if not fast and f4b.exists():
        tm = pd.read_parquet(f4b)
        tm["entrada_escalonada"] = tm.aplica.eq(True) & (tm.score_4b >= cfg["pronostico"]["timing_score_min"]) \
            & (tm.p50 < 0)
        c = c.merge(tm[["ticker", "entrada_escalonada"]], on="ticker", how="left")
    return c


def etapa_4a(cfg: Config, run_dir: Path) -> None:
    """Pronóstico a 20 ruedas del top N; reusa modelos de menos de 4 semanas."""
    from adapters import forecast_daily

    top = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["top_pronostico"]
    df = forecast_daily.run(top, cfg, sectores(run_dir))
    df.to_parquet(run_dir / "forecast_20d.parquet")
    log.info("etapa 4a lista: %d/%d con pronóstico, %d con conf > 0",
             df.p50.notna().sum(), len(df), (df.conf > 0).sum())


def etapa_4b(cfg: Config, run_dir: Path) -> None:
    """Timing a ~1 semana del top N (sólo subyacentes en EE.UU.); informativa, no cambia S."""
    from adapters import timing_hourly

    top = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["top_pronostico"]
    df = timing_hourly.run(top, cfg, sectores(run_dir))
    df.to_parquet(run_dir / "timing.parquet")
    log.info("etapa 4b lista: %d/%d con timing", df.aplica.sum(), len(df))


def etapa_5(cfg: Config, run_dir: Path, fast: bool = False) -> None:
    """Construcción de cartera: escribe weights.csv (incluye la fila LIQUIDEZ)."""
    from portfolio import build

    pesos = build.construir(candidatos(run_dir, cfg, fast), cfg, sectores(run_dir), previos=previos_cedear(run_dir))
    pesos.to_csv(run_dir / "weights.csv", index=False, float_format="%.10g")
    liq = pesos.set_index("ticker").loc[build.LIQUIDEZ]
    actualizar_run(run_dir, liquidez={"peso": float(liq.peso), "motivo": liq.motivo})


def etapa_6(cfg: Config, run_dir: Path, fast: bool = False) -> None:
    """Riesgo y backtest en R; si la cartera excede el perfil, vuelve a la etapa 5 con topes más duros.

    Cada vuelta multiplica ambos topes por `factor_endurecer`, hasta `max_iteraciones` vueltas.
    Deja weights.csv y risk.json de la última cartera evaluada; run.json guarda cada iteración.
    """
    from adapters import risk_r
    from portfolio import build

    r, c = cfg["riesgo"], cfg["cartera"]
    perfil = r["perfiles"][r["perfil"]]
    cands, sector, previos = candidatos(run_dir, cfg, fast), sectores(run_dir), previos_cedear(run_dir)
    precios = pd.read_parquet(run_dir / "prices_usd.parquet")
    tope_activo, tope_sector = c["tope_activo"], c["tope_sector"]
    iteraciones = []
    for vuelta in range(r["max_iteraciones"] + 1):
        pesos = build.construir(cands, cfg, sector, tope_activo, tope_sector, previos=previos)
        riesgo = risk_r.run(pesos, precios, cfg, run_dir / "riesgo")
        vol, dd = riesgo["cartera"]["Volatilidad_anualizada"], riesgo["cartera"]["Max_drawdown"]
        dentro = vol <= perfil["vol_max"] and dd >= perfil["drawdown_max"]
        iteraciones.append({"vuelta": vuelta, "tope_activo": tope_activo, "tope_sector": tope_sector,
                            "volatilidad": vol, "max_drawdown": dd, "dentro_del_perfil": dentro,
                            "liquidez": float(pesos.loc[pesos.ticker == build.LIQUIDEZ, "peso"].iloc[0])})
        log.info("riesgo vuelta %d: vol %.1f%% (máx %.0f%%), drawdown %.1f%% (máx %.0f%%) → %s",
                 vuelta, 100 * vol, 100 * perfil["vol_max"], 100 * dd, 100 * perfil["drawdown_max"],
                 "dentro del perfil" if dentro else "excede")
        if dentro:
            break
        tope_activo *= r["factor_endurecer"]
        tope_sector *= r["factor_endurecer"]
    else:
        log.warning("la cartera sigue fuera del perfil %s tras %d vueltas", r["perfil"], r["max_iteraciones"])

    pesos.to_csv(run_dir / "weights.csv", index=False, float_format="%.10g")
    riesgo.update(perfil={"nombre": r["perfil"], **perfil}, dentro_del_perfil=dentro, iteraciones=iteraciones,
                  significancia=risk_r.significancia(riesgo, r["anios_backtest"], n_pruebas(cfg, run_dir)))
    c = riesgo["significancia"]["series"]["Cartera"]
    log.info("significancia: cartera Sharpe %.2f (t %.2f, p %.2f; ajustado por %d configs %.2f)", c["sharpe_iid"],
             c["t"], c["p_simple"], riesgo["significancia"]["n_pruebas"], c["sharpe_ajustado"])
    (run_dir / "risk.json").write_text(json.dumps(riesgo, indent=2, ensure_ascii=False), encoding="utf-8")
    liq = pesos.set_index("ticker").loc[build.LIQUIDEZ]
    actualizar_run(run_dir, liquidez={"peso": float(liq.peso), "motivo": liq.motivo},
                   riesgo={"dentro_del_perfil": dentro, "vueltas": len(iteraciones) - 1})
    registrar_prueba(cfg, run_dir)


def etapa_7(cfg: Config, run_dir: Path) -> None:
    """Cambios contra la corrida anterior (cambios.csv, con atribución) y reporte PDF (runs/<fecha>/report.pdf),
    con la config registrada en run.json y no la de hoy (rehacer un reporte viejo muestra la suya)."""
    from report import atribucion, build_report

    cfg = config_de_corrida(cfg, run_dir)
    atribucion.calcular(run_dir, cfg)
    ruta = build_report.construir(run_dir, cfg)
    actualizar_run(run_dir, reporte=ruta.name)


def _excluidos(run_dir: Path, etapa: str) -> dict[str, dict]:
    """Excluidos que registró `etapa` en run.json."""
    ruta = run_dir / "run.json"
    todos = json.loads(ruta.read_text(encoding="utf-8"))["excluidos"] if ruta.exists() else {}
    return {t: e for t, e in todos.items() if e["etapa"] == etapa}


# ── CLI ───────────────────────────────────────────────────────────────────────

FUNCIONES: dict[str, Callable[..., None]] = {"1": etapa_1, "2": etapa_2, "3": etapa_3, "4a": etapa_4a, "4b": etapa_4b,
                                              "5": etapa_5, "6": etapa_6, "7": etapa_7}


def etapas_a_correr(only: str | None, desde: str | None, fast: bool) -> list[str]:
    """Resuelve la lista de etapas según --only / --from / --fast."""
    if only:
        sel = [only]
    elif desde:
        sel = ETAPAS[ETAPAS.index(desde):]
    else:
        sel = list(ETAPAS)
    return [e for e in sel if not (fast and e in LENTAS)]


def carpeta_corrida(cfg: Config, fecha: str, fast: bool) -> Path:
    """runs/<fecha>/ para la corrida completa y runs/<fecha>-fast/ para --fast: nunca se pisan."""
    return cfg.ruta("runs") / (f"{fecha}-fast" if fast else fecha)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--only", choices=ETAPAS, help="correr sólo esta etapa")
    g.add_argument("--from", dest="desde", choices=ETAPAS, help="correr desde esta etapa")
    p.add_argument("--fast", action="store_true", help="saltear 4a y 4b")
    p.add_argument("--fecha", default=date.today().isoformat(),
                   help="carpeta runs/<fecha> (con --fast: runs/<fecha>-fast)")
    p.add_argument("--config", default=str(config_mod.RAIZ / "config" / "config.yaml"))
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)

    sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # consola de Windows
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
    cfg = config_mod.cargar(a.config)
    run_dir = carpeta_corrida(cfg, a.fecha, a.fast)
    etapas = etapas_a_correr(a.only, a.desde, a.fast)
    run_dir.mkdir(parents=True, exist_ok=True)

    def correr(e: str) -> None:
        log.info("── etapa %s ──", e)
        FUNCIONES[e](cfg, run_dir, **({"fast": a.fast} if e in ("1", "5", "6") else {}))

    ingesta = etapas[0] == "1"
    if ingesta:                 # baja el riesgo país, que tiene que estar en la config que registra la etapa 0
        correr("1")
    completar_prima_ar(cfg, run_dir, ingesta)
    etapa_0(cfg, run_dir, etapas)
    actualizar_run(run_dir, modo="fast (sin 4a/4b)" if a.fast else "completo")
    for e in etapas[1:] if ingesta else etapas:
        correr(e)


if __name__ == "__main__":
    main()
