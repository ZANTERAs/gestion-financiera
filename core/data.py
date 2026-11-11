"""Descarga y caché de datos de mercado.

Es el ÚNICO módulo del monorepo que importa yfinance. Expone dos familias:

- `descargar_*`: usan la red (sólo las llama la etapa 1) y escriben la caché.
- `cargar_*`: leen exclusivamente la caché; levantan FileNotFoundError si falta.

Layout de la caché (`rutas.cache`):
    diario/<T>.parquet   dividendos/<T>.parquet   horario/<T>.parquet   info/<T>.json
    estados/<T>_cashflow.parquet   estados/<T>_financials.parquet
    earnings/<T>.parquet
"""
from __future__ import annotations

import io
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import requests
import yfinance as yf

from core import schemas

log = logging.getLogger(__name__)

COLS_OHLCV = ["Open", "High", "Low", "Close", "Volume"]
PAUSA_REINTENTO = 10   # segundos antes del único reintento de lo que falló (los rate limits de Yahoo son pasajeros)


# ── utilidades de caché ───────────────────────────────────────────────────────

def _fresco(ruta: Path, ttl_horas: float) -> bool:
    """True si el archivo existe y es más nuevo que `ttl_horas`."""
    return ruta.exists() and (time.time() - ruta.stat().st_mtime) < ttl_horas * 3600


def _guardar(obj: Any, ruta: Path) -> None:
    """Escribe DataFrame → parquet o dict → JSON, creando el directorio."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(obj, pd.DataFrame):
        obj = obj.copy()
        obj.columns = [str(c) for c in obj.columns]
        obj.to_parquet(ruta)
    else:
        ruta.write_text(json.dumps(obj, default=str), encoding="utf-8")


def _leer(ruta: Path) -> Any:
    if not ruta.exists():
        raise FileNotFoundError(f"falta en caché: {ruta} (corré la etapa 1)")
    if ruta.suffix == ".json":
        return json.loads(ruta.read_text(encoding="utf-8"))
    return pd.read_parquet(ruta)


def _limpiar_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza un OHLCV de yfinance: columnas estándar, índice sin tz, sin filas vacías."""
    df = df.reindex(columns=COLS_OHLCV).dropna(subset=["Close"])
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    df.index = idx
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return schemas.OHLCV.validate(df)


def _partir(raw: pd.DataFrame, tickers: list[str]) -> dict[str, pd.DataFrame]:
    """Separa la salida de yf.download(group_by='ticker') en un DataFrame por ticker."""
    if not isinstance(raw.columns, pd.MultiIndex):
        return {tickers[0]: raw}
    return {t: raw[t] for t in tickers if t in raw.columns.get_level_values(0)}


def _por_ticker(
    tickers: list[str],
    ruta_de: Callable[[str], Path],
    ttl_horas: float,
    bajar: Callable[[str], Any],
    hilos: int,
    reintento: bool = True,
) -> dict[str, str]:
    """Descarga en paralelo lo que no esté fresco en caché; lo que falla se reintenta una vez, de a uno.

    Returns:
        dict ticker → motivo de fallo (vacío si todo salió bien).
    """
    pendientes = [t for t in tickers if not _fresco(ruta_de(t), ttl_horas)]
    log.info("%d/%d en caché, descargando %d", len(tickers) - len(pendientes), len(tickers), len(pendientes))
    fallos: dict[str, str] = {}

    def tarea(t: str) -> None:
        try:
            _guardar(bajar(t), ruta_de(t))
        except Exception as e:  # yfinance falla de muchas formas distintas
            fallos[t] = f"{type(e).__name__}: {e}"
            log.warning("fallo %s: %s", t, fallos[t])

    with ThreadPoolExecutor(max_workers=hilos) as pool:
        list(pool.map(tarea, pendientes))
    if fallos and reintento:
        log.info("reintentando %d en %d s, de a uno", len(fallos), PAUSA_REINTENTO)
        time.sleep(PAUSA_REINTENTO)
        return _por_ticker(list(fallos), ruta_de, ttl_horas, bajar, 1, reintento=False)
    return fallos


# ── descargas (red) ───────────────────────────────────────────────────────────

def _descargar_ohlcv(
    tickers: list[str], ruta_de: Callable[[str], Path], ttl_horas: float,
    ruta_div: Callable[[str], Path] | None = None, reintento: bool = True, **kw: Any
) -> dict[str, str]:
    """Baja OHLCV en un solo `yf.download`; con `ruta_div` también guarda los dividendos pagados.
    Lo que falla se reintenta una vez, en otro `yf.download`."""
    pendientes = [t for t in tickers
                  if not _fresco(ruta_de(t), ttl_horas) or (ruta_div is not None and not ruta_div(t).exists())]
    log.info("%d/%d en caché, descargando %d", len(tickers) - len(pendientes), len(tickers), len(pendientes))
    if not pendientes:
        return {}
    raw = yf.download(pendientes, group_by="ticker", auto_adjust=True, progress=False, threads=True,
                      actions=ruta_div is not None, **kw)
    partes = _partir(raw, pendientes)
    fallos: dict[str, str] = {}
    for t in pendientes:
        try:
            df = _limpiar_ohlcv(partes[t])
            if df.empty:
                raise ValueError("sin datos")
            # Yahoo a veces devuelve sólo unos meses (^MERV, 2026-11-11): no pisar la historia completa
            previas = len(pd.read_parquet(ruta_de(t), columns=["Close"])) if ruta_de(t).exists() else 0
            if len(df) < previas / 2:
                log.warning("%s: la descarga trae %d filas y la caché %d; se conserva la caché", t, len(df), previas)
                continue
            _guardar(df, ruta_de(t))
            if ruta_div is not None:
                div = partes[t].reindex(columns=["Dividends"]).loc[df.index, "Dividends"]
                _guardar(div[div > 0].to_frame(), ruta_div(t))
        except Exception as e:
            fallos[t] = f"{type(e).__name__}: {e}"
            log.warning("fallo %s: %s", t, fallos[t])
    if fallos and reintento:
        log.info("reintentando %d en %d s", len(fallos), PAUSA_REINTENTO)
        time.sleep(PAUSA_REINTENTO)
        return _descargar_ohlcv(list(fallos), ruta_de, ttl_horas, ruta_div, reintento=False, **kw)
    return fallos


def descargar_diario(tickers: list[str], cache: Path, anios: int, ttl_horas: float) -> dict[str, str]:
    """Baja OHLCV diario ajustado de `anios` años y los dividendos pagados. Devuelve ticker → motivo de fallo."""
    inicio = (date.today() - timedelta(days=int(anios * 365.25))).isoformat()
    return _descargar_ohlcv(tickers, lambda t: cache / "diario" / f"{t}.parquet", ttl_horas,
                            ruta_div=lambda t: cache / "dividendos" / f"{t}.parquet", start=inicio)


URL_RAVA = "https://www.rava.com/perfil/descarga-historicos/{}"   # botón "Descargar Excel" del perfil (es un CSV)


def _csv_rava(especie: str) -> str:
    """CSV de cotizaciones históricas diarias de Rava Bursátil (~5 años, sin login)."""
    r = requests.get(URL_RAVA.format(especie), headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
    r.raise_for_status()
    return r.content.decode("utf-8-sig")


def descargar_rava(ticker: str, especie: str, cache: Path, ttl_horas: float) -> str | None:
    """Baja `especie` de Rava y la guarda en la caché como el OHLCV diario de `ticker`.

    Rava manda en las fechas que tiene. La historia anterior y las ruedas que a Rava le faltan
    salen de la caché, llevadas a la escala de Rava con la mediana del cociente en las fechas
    comunes (el MSCI MERVAL es el S&P MERVAL ÷ 28,4895). Las filas de feriado, que repiten el
    cierre anterior, se descartan.

    Returns:
        motivo del fallo, o None si salió bien. Si falla, la caché queda como estaba.
    """
    ruta = cache / "diario" / f"{ticker}.parquet"
    if _fresco(ruta, ttl_horas):
        return None
    ohlc = COLS_OHLCV[:4]
    try:
        r = pd.read_csv(io.StringIO(_csv_rava(especie)), parse_dates=["fecha"]).set_index("fecha")
        r = r.rename(columns={"apertura": "Open", "maximo": "High", "minimo": "Low", "cierre": "Close",
                              "volumen": "Volume"})[COLS_OHLCV].astype(float)
        nuevo = _limpiar_ohlcv(r[~r[ohlc].eq(r["Close"].shift(), axis=0).all(axis=1)])
        if ruta.exists():
            previo = pd.read_parquet(ruta)
            comun = previo.index.intersection(nuevo.index)
            if comun.empty:
                raise ValueError("sin fechas en común con la caché para empalmar")
            k = (previo.loc[comun, "Close"] / nuevo.loc[comun, "Close"]).median()
            if abs(k - 1) > 1e-6:
                log.info("%s: historia de la caché llevada a la escala de Rava (÷ %.4f)", ticker, k)
            previo[ohlc] = previo[ohlc] / k
            nuevo = _limpiar_ohlcv(nuevo.combine_first(previo))
        _guardar(nuevo, ruta)
        log.info("%s desde Rava (%s): %d ruedas hasta %s", ticker, especie, len(nuevo), f"{nuevo.index.max():%Y-%m-%d}")
        return None
    except Exception as e:  # red, formato del CSV o empalme: la caché anterior sigue sirviendo
        log.warning("fallo %s (Rava %s): %s: %s; se conserva la caché", ticker, especie, type(e).__name__, e)
        return f"{type(e).__name__}: {e}"


def descargar_horario(tickers: list[str], cache: Path, ttl_horas: float) -> dict[str, str]:
    """Baja OHLCV horario de 2 años (máximo de Yahoo), sólo sesión regular."""
    return _descargar_ohlcv(
        tickers, lambda t: cache / "horario" / f"{t}.parquet", ttl_horas,
        period="2y", interval="1h", prepost=False,
    )


def descargar_info(tickers: list[str], cache: Path, ttl_horas: float, hilos: int) -> dict[str, str]:
    """Baja `Ticker.info` (fundamentals, analistas, sector, moneda)."""
    def bajar(t: str) -> dict:
        info = yf.Ticker(t).info
        if not info:
            raise ValueError("info vacío")
        return info

    return _por_ticker(tickers, lambda t: cache / "info" / f"{t}.json", ttl_horas, bajar, hilos)


def descargar_estados(tickers: list[str], cache: Path, ttl_horas: float, hilos: int) -> dict[str, str]:
    """Baja cash flow y estado de resultados anuales (para DCF / EV-EBITDA)."""
    def bajar(t: str) -> pd.DataFrame:
        tk = yf.Ticker(t)
        _guardar(tk.financials, cache / "estados" / f"{t}_financials.parquet")
        return tk.cashflow

    return _por_ticker(tickers, lambda t: cache / "estados" / f"{t}_cashflow.parquet", ttl_horas, bajar, hilos)


def descargar_earnings(tickers: list[str], cache: Path, ttl_horas: float, hilos: int) -> dict[str, str]:
    """Baja fechas de resultados históricas y próximas."""
    def bajar(t: str) -> pd.DataFrame:
        tk = yf.Ticker(t)
        earn = tk.get_earnings_dates(limit=60)
        idx = earn.index if earn is not None else pd.DatetimeIndex([])
        idx = pd.DatetimeIndex(idx)
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        return pd.DataFrame({"fecha": idx})

    return _por_ticker(tickers, lambda t: cache / "earnings" / f"{t}.parquet", ttl_horas, bajar, hilos)


# ── lecturas (sólo caché) ─────────────────────────────────────────────────────

def cargar_diario(ticker: str, cache: Path) -> pd.DataFrame:
    """OHLCV diario desde caché."""
    return _leer(cache / "diario" / f"{ticker}.parquet")


def cargar_dividendos(ticker: str, cache: Path) -> pd.Series:
    """Dividendos pagados (fecha ex → monto) desde caché. Vienen con la serie de precios de Yahoo:
    por acción cotizada (por ADR en los ADRs) y en la moneda del precio. Vacía si no pagó."""
    return _leer(cache / "dividendos" / f"{ticker}.parquet")["Dividends"]


def cargar_horario(ticker: str, cache: Path) -> pd.DataFrame:
    """OHLCV horario desde caché."""
    return _leer(cache / "horario" / f"{ticker}.parquet")


def cargar_info(ticker: str, cache: Path) -> dict[str, Any]:
    """`Ticker.info` desde caché."""
    return _leer(cache / "info" / f"{ticker}.json")


def cargar_estados(ticker: str, cache: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(cashflow, financials) desde caché."""
    d = cache / "estados"
    return _leer(d / f"{ticker}_cashflow.parquet"), _leer(d / f"{ticker}_financials.parquet")


def cargar_earnings(ticker: str, cache: Path) -> pd.DatetimeIndex:
    """Fechas de resultados desde caché."""
    return pd.DatetimeIndex(_leer(cache / "earnings" / f"{ticker}.parquet")["fecha"])


def cierres(tickers: list[str], cache: Path) -> pd.DataFrame:
    """Tabla ancha fecha × ticker de cierres diarios; omite los que no estén en caché."""
    series = {}
    for t in tickers:
        try:
            series[t] = cargar_diario(t, cache)["Close"]
        except FileNotFoundError:
            log.debug("sin caché diaria para %s", t)
    return pd.DataFrame(series).sort_index()
