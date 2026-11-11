"""Tests de las etapas 0-1 y de la resolución de etapas del CLI."""
from __future__ import annotations

import dataclasses
import json

import pandas as pd
import pytest

import pipeline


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
    assert run["config_hash"] == cfg.hash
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
    monkeypatch.setattr(pipeline, "registro", lambda: {"5": lambda c, rd, **k: vistos.append((rd, k))})
    monkeypatch.setattr(pipeline, "commits_submodules", lambda raiz: {})
    monkeypatch.setattr(pipeline.config_mod, "cargar", lambda ruta: cfg)
    pipeline.main(["--only", "5", "--fecha", "2026-01-02"])
    pipeline.main(["--only", "5", "--fecha", "2026-01-02", "--fast"])
    (completa, _), (fast, kw) = vistos
    assert completa.name == "2026-01-02" and fast.name == "2026-01-02-fast" and kw == {"fast": True}
    assert json.loads((fast / "run.json").read_text(encoding="utf-8"))["modo"].startswith("fast")
    assert json.loads((completa / "run.json").read_text(encoding="utf-8"))["modo"] == "completo"
