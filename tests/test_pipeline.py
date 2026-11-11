"""Tests de las etapas 0-1 y de la resolución de etapas del CLI."""
from __future__ import annotations

import dataclasses
import json
from datetime import date

import pandas as pd
import pytest

import pipeline
from core import data
from core.config import Config


def test_prima_ar_sale_del_riesgo_pais_de_rava(cfg, tmp_path):
    """Prima AR = último riesgo país de Rava (pb / 10.000), aunque sea intradiario; sin ingesta, la registrada."""
    primas = cfg["valuacion"]["prima_pais"]
    auto = {"rava": "RIESGO PAIS", "vence_dias": 7}
    hoy = pd.Timestamp(date.today())
    rp = pd.DataFrame({c: [900.0, 852.0] for c in data.COLS_OHLCV}, index=[hoy - pd.Timedelta(days=1), hoy])
    ruta = cfg.ruta("cache") / "diario" / "RIESGO_PAIS.parquet"
    data._guardar(rp, ruta)
    run_dir = tmp_path / "runs" / "x"
    run_dir.mkdir(parents=True)

    primas["AR"] = dict(auto)
    pipeline.completar_prima_ar(cfg, run_dir, ingesta=True)
    assert primas["AR"]["valor"] == 0.0852 and primas["AR"]["fecha"] == hoy.date().isoformat()

    (run_dir / "run.json").write_text(json.dumps(
        {"config": {"valuacion": {"prima_pais": {"AR": {"valor": 0.0853, "fecha": "2026-11-10"}}}}}))
    primas["AR"] = dict(auto)
    pipeline.completar_prima_ar(cfg, run_dir, ingesta=False)       # --from 3 / --only 7: la de la corrida
    assert primas["AR"]["valor"] == 0.0853

    primas["AR"] = {**auto, "valor": 0.07}
    pipeline.completar_prima_ar(cfg, run_dir, ingesta=True)        # el valor manual gana
    assert primas["AR"]["valor"] == 0.07

    data._guardar(rp.set_axis(rp.index - pd.Timedelta(days=10)), ruta)
    primas["AR"] = dict(auto)
    pipeline.completar_prima_ar(cfg, run_dir, ingesta=True)        # dato viejo: vacía → la etapa 3 corta
    assert "valor" not in primas["AR"]


def test_etapa_1_arma_precios_en_usd(cfg, fake_yf):
    run_dir = cfg.ruta("runs") / "2026-10-01"
    pipeline.etapa_0(cfg, run_dir)
    pipeline.etapa_1(cfg, run_dir, fast=True)

    px = pd.read_parquet(run_dir / "prices_usd.parquet")
    ccl = pd.read_parquet(run_dir / "ccl.parquet")["ccl"]
    assert set(px.columns) == {"AAPL", "BAS", "GGAL", "MERVAL"}
    assert ccl.round(6).eq(1000).all()

    crudo = fake_yf.precios
    pd.testing.assert_series_equal(px["AAPL"].dropna(), crudo["AAPL"]["Close"], check_names=False, check_freq=False)
    assert (px["BAS"].dropna() / crudo["BAS.DE"]["Close"]).round(6).eq(1.1).all()       # EUR → USD
    assert (px["GGAL"].dropna() * 1000 / crudo["GGAL.BA"]["Close"]).round(6).eq(1).all()  # ARS / CCL
    assert (px["MERVAL"].dropna() * 1000 / crudo["^MERV"]["Close"]).round(6).eq(1).all()

    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert run["config_hash"] == cfg.hash and run["hash_decisiones"] == cfg.hash_decisiones
    assert run["excluidos"]["ROTO"]["etapa"] == "1"
    assert "AAPL" not in run["excluidos"]


def test_etapa_1_fast_no_baja_horario(cfg, fake_yf):
    run_dir = cfg.ruta("runs") / "x"
    pipeline.etapa_0(cfg, run_dir)
    pipeline.etapa_1(cfg, run_dir, fast=True)
    assert not (cfg.ruta("cache") / "horario").exists()
    pipeline.etapa_1(cfg, run_dir, fast=False)
    assert (cfg.ruta("cache") / "horario" / "AAPL.parquet").exists()
    assert (cfg.ruta("cache") / "earnings" / "AAPL.parquet").exists()


def test_etapa_1_es_idempotente(cfg, fake_yf):
    run_dir = cfg.ruta("runs") / "x"
    pipeline.etapa_0(cfg, run_dir)
    pipeline.etapa_1(cfg, run_dir, fast=True)
    primera = pd.read_parquet(run_dir / "prices_usd.parquet")
    n = len(fake_yf.llamadas)
    pipeline.etapa_1(cfg, run_dir, fast=True)
    pd.testing.assert_frame_equal(primera, pd.read_parquet(run_dir / "prices_usd.parquet"))
    # la 2ª corrida sólo reintenta lo que falló (ROTO), el resto sale de caché
    assert all("ROTO" in str(c) for c in fake_yf.llamadas[n:])


def _corrida(cfg, d, raw: dict, registrar: bool = True, riesgo: dict | None = None) -> None:
    """Carpeta de corrida mínima: run.json (con o sin hash_decisiones, como las viejas) y risk.json opcional."""
    d.mkdir(parents=True)
    run = {"fecha": d.name, "modo": "completo", "config": raw, "config_hash": "c" + d.name[-2:], "commit": "abc"}
    if registrar:
        run["hash_decisiones"] = Config(raw=raw, universo=cfg.universo, raiz=cfg.raiz).hash_decisiones
    if riesgo:
        run["riesgo"] = {"vueltas": 1}
        (d / "risk.json").write_text(json.dumps(riesgo), encoding="utf-8")
    (d / "run.json").write_text(json.dumps(run, default=str), encoding="utf-8")


def test_n_pruebas_cuenta_decisiones_distintas(cfg):
    """N = hash_decisiones distintos en runs/ (las corridas viejas, desde su config) más la corrida actual."""
    raiz = cfg.ruta("runs")
    otra_prima = {**cfg.raw, "valuacion": {**cfg["valuacion"], "prima_pais": {"AR": {"valor": 0.09}}}}
    _corrida(cfg, raiz / "2026-10-01", cfg.raw, registrar=False)       # vieja: sin hash_decisiones
    _corrida(cfg, raiz / "2026-10-08", otra_prima)                     # sólo cambia la prima: la misma prueba
    _corrida(cfg, raiz / "2026-10-15", {**cfg.raw, "cartera": {**cfg["cartera"], "banda_sin_operacion": 0.02}})
    (raiz / "vacia").mkdir()                                           # sin run.json: no cuenta
    assert pipeline.n_pruebas(cfg, raiz / "2026-10-15") == 2
    _corrida(cfg, cfg.raiz / "copia" / "2026-10-15", cfg.raw)
    assert pipeline.n_pruebas(cfg, cfg.raiz / "copia" / "2026-10-15") == 1   # una copia usa el registro de su carpeta


def test_registro_de_pruebas_idempotente_y_fuente_de_n(cfg):
    from tests.test_portfolio import _riesgo_falso

    raiz = cfg.ruta("runs")
    _corrida(cfg, raiz / "2026-10-01", cfg.raw, registrar=False)
    _corrida(cfg, raiz / "2026-10-08", {**cfg.raw, "cartera": {**cfg["cartera"], "banda_sin_operacion": 0.02}},
             riesgo=_riesgo_falso(0.2, -0.1))
    pipeline.registrar_prueba(cfg, raiz / "2026-10-08")                # crea pruebas.csv con las dos que había
    reg = pd.read_csv(raiz / "pruebas.csv")
    assert list(reg.columns) == pipeline.COLUMNAS_PRUEBAS and reg.carpeta.tolist() == ["2026-10-01", "2026-10-08"]
    vieja, nueva = reg.iloc[0], reg.iloc[1]
    assert pd.isna(vieja.sharpe) and vieja.hash_decisiones == cfg.hash_decisiones        # sin risk.json
    assert nueva.n_obs == 299 and nueva.vueltas == 1 and nueva.t == pytest.approx(nueva.sharpe * (299 / 252) ** 0.5)

    antes = (raiz / "pruebas.csv").read_text(encoding="utf-8")
    pipeline.registrar_prueba(cfg, raiz / "2026-10-08")                # re-correr la carpeta reemplaza su fila
    assert (raiz / "pruebas.csv").read_text(encoding="utf-8") == antes

    reg.loc[len(reg)] = {**reg.iloc[0].to_dict(), "carpeta": "a-mano", "hash_decisiones": "otra"}
    reg.to_csv(raiz / "pruebas.csv", index=False)                      # N sale del archivo, no de las carpetas
    assert pipeline.n_pruebas(cfg, raiz / "2026-10-08") == 3


def test_reejecucion_parcial_no_pisa_el_registro(cfg):
    """Rehacer el reporte con otra config no reescribe lo que armó weights.csv; rearmar los pesos sí."""
    run_dir = cfg.ruta("runs") / "2026-10-09"
    pipeline.etapa_0(cfg, run_dir)
    nueva = dataclasses.replace(cfg, raw={**cfg.raw, "cartera": {**cfg["cartera"], "tope_activo": 0.08}})
    pipeline.etapa_0(nueva, run_dir, ["7"])                                   # --only 7
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert run["config_hash"] == cfg.hash and [r["config_hash"] for r in run["reejecuciones"]] == [nueva.hash]
    assert pipeline.config_de_corrida(nueva, run_dir)["cartera"]["tope_activo"] == cfg["cartera"]["tope_activo"]
    pipeline.etapa_0(nueva, run_dir, ["5", "6", "7"])                         # --from 5
    assert json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["config_hash"] == nueva.hash


@pytest.mark.parametrize("only,desde,fast,esperado", [
    (None, None, False, pipeline.ETAPAS),
    (None, None, True, ["1", "2", "3", "5", "6", "7"]),
    ("3", None, False, ["3"]),
    (None, "5", False, ["5", "6", "7"]),
    ("4a", None, True, []),
])
def test_etapas_a_correr(only, desde, fast, esperado):
    assert pipeline.etapas_a_correr(only, desde, fast) == esperado


def test_fast_y_completa_escriben_en_carpetas_distintas(cfg, monkeypatch):
    vistos = []
    monkeypatch.setattr(pipeline, "FUNCIONES", {"5": lambda c, rd, **k: vistos.append((rd, k))})
    monkeypatch.setattr(pipeline, "commits_submodules", lambda raiz: {})
    monkeypatch.setattr(pipeline.config_mod, "cargar", lambda ruta: cfg)
    pipeline.main(["--only", "5", "--fecha", "2026-01-02"])
    pipeline.main(["--only", "5", "--fecha", "2026-01-02", "--fast"])
    (completa, _), (fast, kw) = vistos
    assert completa.name == "2026-01-02" and fast.name == "2026-01-02-fast" and kw == {"fast": True}
    assert json.loads((fast / "run.json").read_text(encoding="utf-8"))["modo"].startswith("fast")
    assert json.loads((completa / "run.json").read_text(encoding="utf-8"))["modo"] == "completo"
