"""Cambios contra la corrida anterior y atribución por causa (etapa 7)."""
from __future__ import annotations

import dataclasses
import json

import pandas as pd
import pytest

import pipeline
from portfolio import build
from report import atribucion
from tests.test_adapters import cache_sintetico  # noqa: F401  (fixture)

CONFIG = {"valuacion": {"prima_pais": {"AR": {"valor": 0.065, "fecha": "2026-10-02"}}, "anios": 10},
          "cartera": {"tope_activo": 0.10}, "ingesta": {"hilos": 8}}


def _run(config, hash_, subs, commit="abc"):
    return {"config": config, "config_hash": hash_, "submodules": subs, "commit": commit}


def test_detectar_factores_y_no_separables(tmp_path):
    prev = _run(CONFIG, "h1", {"valuation": "v1", "heat": "h1"})
    assert atribucion.detectar(prev, prev, tmp_path, tmp_path) == ({}, [])          # nada cambió: todo es mercado
    nuevo = json.loads(json.dumps(CONFIG))
    nuevo["valuacion"]["prima_pais"]["AR"]["valor"] = 0.0588
    nuevo["cartera"]["n_posiciones"] = 10                                          # clave nueva
    nuevo["ingesta"]["hilos"] = 4                                                  # sección que no se rearma
    f, no_sep = atribucion.detectar(prev, _run(nuevo, "h2", {"valuation": "v2", "heat": "h2"}, "def"), tmp_path, tmp_path)
    assert f == {"valuacion.prima_pais": [("valuacion", "prima_pais", CONFIG["valuacion"]["prima_pais"])],
                 atribucion.CODIGO: "v1"}
    assert no_sep == ["cartera.n_posiciones (nueva)", "ingesta", "universo (la corrida anterior no guardó universe.csv)",
                      "submodule heat", "código del monorepo"]


def test_shapley_reparte_exacto_con_interaccion():
    # valor = 1·a + 2·b + 3·a·b: la interacción se reparte mitad y mitad
    valor = lambda S: pd.Series([1.0 * ("a" in S) + 2.0 * ("b" in S) + 3.0 * ({"a", "b"} <= S)])
    sh = atribucion.shapley(valor, ["a", "b"])
    assert sh["a"][0] == pytest.approx(2.5) and sh["b"][0] == pytest.approx(3.5)
    assert sh["a"][0] + sh["b"][0] == pytest.approx(valor({"a", "b"})[0] - valor(set())[0])


def test_corrida_anterior_es_la_ultima_completa(cfg):
    runs = cfg.ruta("runs")
    for nombre in ("2026-10-01", "2026-10-03", "2026-10-07-fast", "2026-10-08", "2026-10-12"):
        (runs / nombre).mkdir(parents=True)
        if nombre != "2026-10-08":                                                 # sin weights.csv: no cuenta
            (runs / nombre / "weights.csv").write_text("ticker,peso\n", encoding="utf-8")
    assert pipeline.corrida_anterior(runs / "2026-10-09", cfg).name == "2026-10-03"
    assert pipeline.corrida_anterior(runs / "2026-10-09-fast", cfg).name == "2026-10-03"
    assert pipeline.corrida_anterior(runs / "2026-10-01", cfg) is None


def test_sin_cambios_de_config_todo_es_mercado(cfg, tmp_path):
    prev, hoy = tmp_path / "2026-10-03", tmp_path / "2026-10-09"
    pesos = {prev: [0.10, 0.08, 0.0, 0.82], hoy: [0.10, 0.0, 0.07, 0.83]}
    for d, p in pesos.items():
        d.mkdir()
        pd.DataFrame({"ticker": ["A", "B", "C", build.LIQUIDEZ], "bloque": ["cedear"] * 3 + ["liquidez"],
                      "peso": p}).to_csv(d / "weights.csv", index=False)
        (d / "run.json").write_text(json.dumps({"excluidos": {}, **_run(CONFIG, "h", {"valuation": "v"}),
                                                "corrida_anterior": str(prev) if d == hoy else None}), encoding="utf-8")
    t = atribucion.calcular(hoy, cfg).set_index("ticker")
    assert t.at["B", "tipo"] == "sale" and t.at["C", "tipo"] == "entra"
    assert (t.mercado == t.delta).all() and t.at["B", "causa"] == "mercado"
    assert json.loads((hoy / "run.json").read_text(encoding="utf-8"))["atribucion"]["factores"] == []
    assert atribucion.calcular(prev, cfg) is None                                   # primera corrida


def test_cambio_de_tope_se_atribuye_al_factor_en_una_corrida_fast(cfg, cache_sintetico):  # noqa: F811
    """tope_activo 0,10 → 0,08 entre corridas: el escenario «todo nuevo» reproduce la cartera (control) y
    el −2 pp de AAPL va al factor, no a mercado. Hoy es --fast y la anterior tiene pronóstico con mucho
    peso: si los escenarios lo usaran, AAPL quedaría con S < 0 y peso 0."""
    cfg["score"].update(peso_heat=0.1, peso_val=0.1, peso_pronostico=0.8)

    def correr(c, run_dir):
        pipeline.etapa_0(c, run_dir)
        pipeline.etapa_2(c, run_dir)
        pipeline.fundamentals(c, ["AAPL", "BAS.DE", "ROTO"]).to_parquet(run_dir / "fundamentals.parquet")
        pipeline.etapa_3(c, run_dir)
        pipeline.etapa_5(c, run_dir, fast=True)
        it = {"vuelta": 0, "tope_activo": c["cartera"]["tope_activo"], "tope_sector": c["cartera"]["tope_sector"]}
        (run_dir / "risk.json").write_text(json.dumps({"iteraciones": [it]}), encoding="utf-8")

    prev, hoy = cfg.ruta("runs") / "2026-10-03", cfg.ruta("runs") / "2026-10-09-fast"
    correr(cfg, prev)
    pd.DataFrame({"ticker": ["AAPL"], "p50": [-0.5], "conf": [1.0], "ic": [0.5]}).to_parquet(prev / "forecast_20d.parquet")
    nueva = dataclasses.replace(cfg, raw={**cfg.raw, "cartera": {**cfg["cartera"], "tope_activo": 0.08}})
    correr(nueva, hoy)

    t = atribucion.calcular(hoy, nueva).set_index("ticker")
    at = json.loads((hoy / "run.json").read_text(encoding="utf-8"))["atribucion"]
    assert at["factores"] == ["cartera.tope_activo"] and at["control"]
    assert t.at["AAPL", "delta"] == pytest.approx(-0.02)
    assert t.at["AAPL", "cartera.tope_activo"] == pytest.approx(-0.02) and t.at["AAPL", "mercado"] == pytest.approx(0)
