"""Cambios contra la corrida anterior y atribución por causa (etapa 7)."""
from __future__ import annotations

import json

import pandas as pd
import pytest

import pipeline
from portfolio import build
from report import atribucion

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
