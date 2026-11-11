"""Tests de core/: config, fx y caché de datos."""
from __future__ import annotations

import os
import time

import pandas as pd
import pandera.errors
import pytest

from core import config as config_mod
from core import data, fx, schemas
from tests.conftest import csv_rava, ohlcv_sintetico


# ── config ────────────────────────────────────────────────────────────────────

def test_config_real_es_valida():
    cfg = config_mod.cargar()
    assert len(cfg.universo) > 100
    assert set(cfg.universo.tipo) == {"cedear", "local"}
    assert len(cfg.hash) == 12


def _con(cfg, bloque: str, **cambios) -> config_mod.Config:
    return config_mod.Config(raw={**cfg.raw, bloque: {**cfg[bloque], **cambios}}, universo=cfg.universo, raiz=cfg.raiz)


def test_hash_decisiones_ignora_la_prima_pais(cfg):
    """Dos configs que sólo difieren en la prima AR (incluido manual ↔ rava) son la misma prueba."""
    def con_ar(ar: dict) -> config_mod.Config:
        return _con(cfg, "valuacion", prima_pais={**cfg["valuacion"]["prima_pais"], "AR": ar})

    manual = con_ar({"valor": 0.0588, "fecha": "2026-10-08", "fuente": "EMBI vía Ámbito", "vence_dias": 30})
    rava = con_ar({"rava": "RIESGO PAIS", "vence_dias": 7, "valor": 0.0853, "fecha": "2026-11-10"})
    assert manual.hash != rava.hash and manual.hash_decisiones == rava.hash_decisiones == cfg.hash_decisiones
    assert manual.raw["valuacion"]["prima_pais"]["AR"]["valor"] == 0.0588          # no muta la config


def test_hash_decisiones_ignora_claves_operativas(cfg):
    otra = _con(cfg, "pronostico", procesos=cfg["pronostico"]["procesos"] + 1)
    assert otra.hash != cfg.hash and otra.hash_decisiones == cfg.hash_decisiones


def test_hash_decisiones_cuenta_las_decisiones(cfg):
    otra = _con(cfg, "cartera", banda_sin_operacion=cfg["cartera"]["banda_sin_operacion"] + 0.01)
    assert otra.hash_decisiones != cfg.hash_decisiones


def test_config_rechaza_bloque_local_inviable(cfg):
    raw = {**cfg.raw, "cartera": {**cfg["cartera"], "bloque_local": {
        "peso_total": 0.40, "pesos": {"GGAL": 0.35, "PAMP": 0.30, "TXAR": 0.20, "LOMA": 0.15}}}}
    with pytest.raises(ValueError, match="inviable"):
        config_mod.validar(raw)


def test_config_rechaza_pesos_score_que_no_suman_1(cfg):
    raw = {**cfg.raw, "score": {"peso_heat": 0.5, "peso_val": 0.5, "peso_pronostico": 0.3}}
    with pytest.raises(ValueError, match="sumar 1"):
        config_mod.validar(raw)


def test_universo_rechaza_tickers_duplicados():
    df = pd.DataFrame([["A", "A", 1, None, "cedear", "US", "US", False, False, None, None], ["A", "B", 1, None, "cedear", "US", "US", False, False, None, None]],
                      columns=["cedear", "underlying", "ratio", "region", "tipo", "pais", "pais_constitucion", "ratio_verificado", "prima_pendiente", "sector_override", "motivo_override"])
    with pytest.raises(pandera.errors.SchemaError):
        schemas.UNIVERSO.validate(df)


# ── fx ────────────────────────────────────────────────────────────────────────

def test_ccl_es_la_mediana_de_los_pares():
    idx = pd.date_range("2025-01-01", periods=3)
    p = pd.DataFrame({"L1": [1000.0] * 3, "A1": [10.0] * 3,   # 1000×10/10 = 1000
                      "L2": [1100.0] * 3, "A2": [1.0] * 3,    # 1100
                      "L3": [1300.0] * 3, "A3": [1.0] * 3},   # 1300
                     index=idx)
    ccl = fx.ccl_implicito(p, [("L1", "A1", 10), ("L2", "A2", 1), ("L3", "A3", 1)])
    assert (ccl == 1100).all()


def test_ccl_descarta_par_con_ratio_mal_cargado():
    idx = pd.date_range("2025-01-01", periods=2)
    p = pd.DataFrame({"L1": [1600.0, 1600.0], "A1": [1.0, 1.0],
                      "L2": [160.0, 160.0], "A2": [1.0, None],   # 10× abajo: ratio mal
                      "L3": [1620.0, 1620.0], "A3": [1.0, 1.0]}, index=idx)
    ccl = fx.ccl_implicito(p, [("L1", "A1", 1), ("L2", "A2", 1), ("L3", "A3", 1)])
    assert ccl.tolist() == [1610.0, 1610.0]


def test_ccl_ignora_pares_faltantes():
    idx = pd.date_range("2025-01-01", periods=2)
    p = pd.DataFrame({"L1": [500.0, 600.0], "A1": [1.0, 1.0],
                      "L2": [510.0, 610.0], "A2": [1.0, 1.0]}, index=idx)
    ccl = fx.ccl_implicito(p, [("L1", "A1", 1), ("L2", "A2", 1), ("NO", "HAY", 1)])
    assert ccl.tolist() == [505.0, 605.0]


def test_ccl_sin_dos_pares_coincidentes_deja_el_dia_vacio():
    # día 1: un par roto + uno sano (la mediana de 2 es el promedio: no se sabe cuál está mal)
    # día 2: un único par (pasaría siempre su propio filtro)
    # día 3: dos sanos + el roto → el roto se descarta y el día vale
    idx = pd.date_range("2025-01-01", periods=3)
    p = pd.DataFrame({"L1": [1600.0, None, 1600.0], "A1": [1.0, 1.0, 1.0],
                      "L2": [160.0, 160.0, 160.0], "A2": [1.0, 1.0, 1.0],   # roto (10×)
                      "L3": [None, None, 1620.0], "A3": [1.0, 1.0, 1.0]}, index=idx)
    ccl = fx.ccl_implicito(p, [("L1", "A1", 1), ("L2", "A2", 1), ("L3", "A3", 1)])
    assert ccl.index.tolist() == [idx[2]]
    assert ccl.iloc[0] == 1610.0


def test_a_usd_arrastra_tasa_sin_mirar_al_futuro():
    precios = pd.Series([1000.0, 1000.0, 1000.0], index=pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03"]))
    tasa = pd.Series([100.0, 200.0], index=pd.to_datetime(["2025-01-02", "2025-01-04"]))
    usd = fx.a_usd(precios, tasa)
    assert pd.isna(usd.iloc[0])          # no hay tasa previa: no se rellena hacia atrás
    assert usd.iloc[1:].tolist() == [10.0, 10.0]  # el 3/1 usa la tasa del 2/1


def test_a_usd_multiplica_para_pares_usd_por_moneda():
    idx = pd.date_range("2025-01-01", periods=2)
    assert fx.a_usd(pd.Series([10.0, 20.0], idx), pd.Series([1.1, 1.1], idx), divide=False).round(6).tolist() == [11.0, 22.0]


# ── data ──────────────────────────────────────────────────────────────────────

def test_descarga_diaria_cachea_y_respeta_ttl(tmp_path, fake_yf):
    fallos = data.descargar_diario(["AAPL", "ROTO"], tmp_path, anios=1, ttl_horas=12)
    assert list(fallos) == ["ROTO"]
    df = data.cargar_diario("AAPL", tmp_path)
    schemas.OHLCV.validate(df)
    n = len(fake_yf.llamadas)
    data.descargar_diario(["AAPL"], tmp_path, anios=1, ttl_horas=12)
    assert len(fake_yf.llamadas) == n  # fresco en caché: no vuelve a descargar


def test_descarga_diaria_guarda_dividendos_pagados(tmp_path, fake_yf):
    p = fake_yf.precios["AAPL"].assign(Dividends=0.0)
    p.iloc[[10, 70], -1] = [0.25, 0.26]
    fake_yf.precios["AAPL"] = p
    data.descargar_diario(["AAPL"], tmp_path, anios=1, ttl_horas=12)
    div = data.cargar_dividendos("AAPL", tmp_path)
    assert div.tolist() == [0.25, 0.26] and list(div.index) == list(p.index[[10, 70]])
    assert "Dividends" not in data.cargar_diario("AAPL", tmp_path)
    (tmp_path / "dividendos" / "AAPL.parquet").unlink()      # precios frescos sin dividendos → vuelve a bajar
    n = len(fake_yf.llamadas)
    data.descargar_diario(["AAPL"], tmp_path, anios=1, ttl_horas=12)
    assert len(fake_yf.llamadas) == n + 1


def test_cache_vencida_se_vuelve_a_descargar(tmp_path, fake_yf):
    data.descargar_diario(["AAPL"], tmp_path, anios=1, ttl_horas=12)
    ruta = tmp_path / "diario" / "AAPL.parquet"
    viejo = time.time() - 13 * 3600
    os.utime(ruta, (viejo, viejo))
    n = len(fake_yf.llamadas)
    data.descargar_diario(["AAPL"], tmp_path, anios=1, ttl_horas=12)
    assert len(fake_yf.llamadas) == n + 1


def test_descarga_mucho_mas_corta_no_pisa_la_cache(tmp_path, fake_yf):
    """Yahoo devolvió ^MERV con 64 ruedas en vez de 15 años (2026-11-11): se conserva la caché."""
    data.descargar_diario(["AAPL"], tmp_path, anios=1, ttl_horas=12)
    completa = data.cargar_diario("AAPL", tmp_path)
    fake_yf.precios["AAPL"] = fake_yf.precios["AAPL"].iloc[-20:]
    ruta = tmp_path / "diario" / "AAPL.parquet"
    viejo = time.time() - 13 * 3600
    os.utime(ruta, (viejo, viejo))
    assert data.descargar_diario(["AAPL"], tmp_path, anios=1, ttl_horas=12) == {}
    pd.testing.assert_frame_equal(data.cargar_diario("AAPL", tmp_path), completa)


def test_rava_manda_y_la_cache_pone_la_historia_y_los_huecos(tmp_path, monkeypatch):
    """MERVAL desde Rava (2026-11-11): manda Rava; la historia previa y las ruedas que le faltan salen de
    la caché llevadas a su escala; las filas de feriado (copia del cierre anterior) se descartan."""
    k = 28.4895
    yahoo = ohlcv_sintetico(n=300, base=2_000_000, seed=6)
    feriado, hueco, distinto = yahoo.index[150], yahoo.index[220], yahoo.index[110]
    rava = yahoo.iloc[100:] / k
    rava.loc[feriado, ["Open", "High", "Low", "Close"]] = rava["Close"].shift()[feriado]
    rava = rava.drop(hueco)
    rava.loc[distinto, "Close"] *= 1.05
    data._guardar(yahoo.drop(feriado), tmp_path / "diario" / "^MERV.parquet")
    monkeypatch.setattr(data, "_csv_rava", lambda especie: csv_rava(rava, especie))

    assert data.descargar_rava("^MERV", "MERVAL", tmp_path, ttl_horas=0) is None
    m = data.cargar_diario("^MERV", tmp_path)
    assert len(m) == 299 and feriado not in m.index
    assert m.Close.iloc[0] == pytest.approx(yahoo.Close.iloc[0] / k)          # historia previa, a escala de Rava
    assert m.at[hueco, "Close"] == pytest.approx(yahoo.at[hueco, "Close"] / k)
    assert m.at[distinto, "Close"] == pytest.approx(rava.at[distinto, "Close"])  # donde difieren, manda Rava

    def sin_red(especie):
        raise OSError("sin red")
    monkeypatch.setattr(data, "_csv_rava", sin_red)
    assert data.descargar_rava("^MERV", "MERVAL", tmp_path, ttl_horas=0).startswith("OSError")
    pd.testing.assert_frame_equal(data.cargar_diario("^MERV", tmp_path), m)    # la caché queda como estaba


def test_falla_pasajera_se_reintenta_una_vez(tmp_path, fake_yf):
    """Un rate limit pasajero no excluye al ticker (si es una posición, la vendería); uno permanente sí."""
    fake_yf.pasajeros = {"AAPL"}
    assert list(data.descargar_diario(["AAPL", "ROTO"], tmp_path, anios=1, ttl_horas=12)) == ["ROTO"]
    fake_yf.pasajeros = {"AAPL"}
    assert list(data.descargar_info(["AAPL", "ROTO"], tmp_path, ttl_horas=24, hilos=2)) == ["ROTO"]
    assert fake_yf.llamadas.count(("info", "ROTO")) == 2                     # un solo reintento


def test_ohlcv_horario_queda_sin_timezone():
    df = ohlcv_sintetico(n=10, freq="h")
    df.index = df.index.tz_localize("America/New_York")
    assert data._limpiar_ohlcv(df).index.tz is None


def test_info_estados_y_earnings_ida_y_vuelta(tmp_path, fake_yf):
    assert data.descargar_info(["AAPL", "ROTO"], tmp_path, 24, 2).keys() == {"ROTO"}
    assert data.cargar_info("AAPL", tmp_path)["currency"] == "USD"
    data.descargar_estados(["AAPL"], tmp_path, 24, 2)
    cf, fin = data.cargar_estados("AAPL", tmp_path)
    assert cf.loc["Operating Cash Flow"].iloc[0] == 100.0
    assert fin.loc["EBITDA"].iloc[0] == 50.0
    data.descargar_earnings(["AAPL"], tmp_path, 24, 2)
    assert len(data.cargar_earnings("AAPL", tmp_path)) == 2


def test_cargar_sin_cache_falla_claro(tmp_path):
    with pytest.raises(FileNotFoundError, match="etapa 1"):
        data.cargar_diario("NADA", tmp_path)


def test_universo_real_marca_prima_pendiente():
    """prima_pendiente ⇔ el país no tiene prima cargada en config (regla del README)."""
    cfg = config_mod.cargar()
    sin_prima = ~cfg.universo.pais.isin(list(cfg["valuacion"]["prima_pais"]))
    assert (cfg.universo.prima_pendiente == sin_prima).all()
