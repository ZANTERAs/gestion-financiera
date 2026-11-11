"""Fixtures compartidas: red bloqueada, yfinance falso y config mínima en tmp."""
from __future__ import annotations

import socket
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from core import config as config_mod  # noqa: E402
from core import data  # noqa: E402


@pytest.fixture(autouse=True)
def sin_red(monkeypatch):
    """Cualquier intento de abrir un socket hace fallar el test."""
    def bloqueado(*a, **k):
        raise RuntimeError("acceso a red en un test")
    monkeypatch.setattr(socket.socket, "connect", bloqueado)


def ohlcv_sintetico(n: int = 300, base: float = 100.0, seed: int = 0, freq: str = "B") -> pd.DataFrame:
    """Random walk geométrico con OHLCV coherente."""
    rng = np.random.default_rng(seed)
    close = base * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    idx = pd.date_range("2024-01-01", periods=n, freq=freq)
    return pd.DataFrame(
        {"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close,
         "Volume": rng.integers(1_000, 10_000, n).astype(float)},
        index=idx,
    )


def csv_rava(ohlcv: pd.DataFrame, especie: str) -> str:
    """El CSV de Rava (descarga-historicos) armado desde un OHLCV, con sus columnas en castellano."""
    return pd.DataFrame({"especie": especie, "apertura": ohlcv.Open, "maximo": ohlcv.High, "minimo": ohlcv.Low,
                         "ultimo": ohlcv.Close, "fecha": ohlcv.index.strftime("%Y-%m-%d"), "cierre": ohlcv.Close,
                         "volumen": 0}).to_csv(index=False)


class FakeTicker:
    def __init__(self, yf: "FakeYF", t: str):
        self.yf, self.t = yf, t

    @property
    def info(self) -> dict:
        self.yf.llamadas.append(("info", self.t))
        if self.t in self.yf.rotos or self.t in self.yf.pasajeros:
            self.yf.pasajeros.discard(self.t)
            raise ConnectionError("rate limited")
        return {"currency": self.yf.monedas.get(self.t, "USD"), "shortName": self.t}

    @property
    def cashflow(self) -> pd.DataFrame:
        return pd.DataFrame({pd.Timestamp("2025-12-31"): [100.0, -20.0]},
                            index=["Operating Cash Flow", "Capital Expenditure"])

    @property
    def financials(self) -> pd.DataFrame:
        return pd.DataFrame({pd.Timestamp("2025-12-31"): [50.0]}, index=["EBITDA"])

    def get_earnings_dates(self, limit: int = 60) -> pd.DataFrame:
        return pd.DataFrame(index=pd.DatetimeIndex(["2025-01-30", "2025-04-30"], tz="America/New_York"))


class FakeYF:
    """Imita la parte de la API de yfinance que usa core.data."""

    def __init__(self, precios: dict[str, pd.DataFrame], monedas: dict[str, str] | None = None,
                 rotos: set[str] | None = None):
        self.precios, self.monedas, self.rotos = precios, monedas or {}, rotos or set()
        self.pasajeros: set[str] = set()   # fallan sólo la primera vez que se piden (rate limit pasajero)
        self.llamadas: list[tuple] = []

    def download(self, tickers, group_by="ticker", **kw):
        self.llamadas.append(("download", tuple(tickers)))
        partes = {t: self.precios[t] for t in tickers if t in self.precios and t not in self.rotos | self.pasajeros}
        self.pasajeros -= set(tickers)
        if not partes:
            return pd.DataFrame()
        return pd.concat(partes, axis=1)

    def Ticker(self, t):
        return FakeTicker(self, t)


@pytest.fixture
def cfg(tmp_path) -> config_mod.Config:
    """Config real con universo reducido y rutas en tmp."""
    raw = yaml.safe_load((RAIZ / "config" / "config.yaml").read_text(encoding="utf-8"))
    raw["rutas"] = {"cache": "cache", "runs": "runs", "universo": "universe.csv"}
    raw["ingesta"].update(mercado=["SPY"], etfs_sector=["XLK"], hilos=2)
    raw["valuacion"]["prima_pais"]["AR"] = {"valor": 0.0852, "fecha": date.today().isoformat(), "fuente": "test"}  # sin Rava
    pd.DataFrame(
        [["AAPL", "AAPL", 20, None, "cedear", "US", "US", False, False, None, None],
         ["BAS", "BAS.DE", 10, "Europa", "cedear", "DE", "DE", False, False, None, None],
         ["ROTO", "ROTO", 1, None, "cedear", "AR", "AR", False, False, None, None],
         ["GGAL", "GGAL.BA", 1, None, "local", "AR", "AR", True, False, None, None]],
        columns=["cedear", "underlying", "ratio", "region", "tipo", "pais", "pais_constitucion", "ratio_verificado", "prima_pendiente", "sector_override", "motivo_override"],
    ).to_csv(tmp_path / "universe.csv", index=False)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")
    return config_mod.cargar(tmp_path / "config.yaml", raiz=tmp_path)


@pytest.fixture
def fake_yf(monkeypatch) -> FakeYF:
    """yfinance falso con precios coherentes: CCL ≈ 1000 ARS/USD, EURUSD = 1.1."""
    adr = ohlcv_sintetico(seed=1, base=40)
    precios = {
        "AAPL": ohlcv_sintetico(seed=2, base=200),
        "BAS.DE": ohlcv_sintetico(seed=3, base=50),
        "GGAL": adr,
        "GGAL.BA": adr * 1000 / 10,  # ratio 10 → CCL exacto 1000
        "YPF": ohlcv_sintetico(seed=4, base=30),
        "PAMP.BA": ohlcv_sintetico(seed=5, base=3000),
        "PAM": ohlcv_sintetico(seed=5, base=3000) * 25 / 1000,  # CCL 1000
        "^MERV": ohlcv_sintetico(seed=6, base=2_000_000),
        "SPY": ohlcv_sintetico(seed=7, base=500),
        "XLK": ohlcv_sintetico(seed=8, base=200),
        "EURUSD=X": ohlcv_sintetico(seed=9, base=1.1) * 0 + 1.1,
    }
    precios["YPFD.BA"] = precios["YPF"] * 1000  # ratio 1 → CCL 1000
    precios["EURUSD=X"]["Volume"] = 0.0
    fake = FakeYF(precios, monedas={"BAS.DE": "EUR", "GGAL.BA": "ARS"}, rotos={"ROTO"})
    monkeypatch.setattr(data, "yf", fake)
    monkeypatch.setattr(data, "_csv_rava", lambda especie: csv_rava(precios["^MERV"], especie))
    monkeypatch.setattr(data, "PAUSA_REINTENTO", 0)
    return fake
