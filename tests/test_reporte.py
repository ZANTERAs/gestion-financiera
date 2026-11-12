"""Etapa 7: el reporte se arma con las salidas de una corrida sintética (sin red, sin 4a/4b)."""
from __future__ import annotations

import dataclasses
import json

import numpy as np
import pandas as pd

import pipeline
from adapters import risk_r
from report import build_report
from tests.test_adapters import cache_sintetico  # noqa: F401  (fixture)


def test_formato_local():
    assert build_report.pct(-0.1234, 1, True) == "−12,3%"
    assert build_report.num(1625.8) == "1.625,80"
    assert build_report.es("upside mediana -70.7% bajo umbral; BA.C") == "upside mediana −70,7% bajo umbral; BA.C"


def test_reporte_de_una_corrida_fast(cfg, cache_sintetico):  # noqa: F811
    run_dir = cfg.ruta("runs") / "x"
    pipeline.etapa_0(cfg, run_dir)
    pipeline.etapa_2(cfg, run_dir)
    pipeline.fundamentals(cfg, ["AAPL", "BAS.DE", "ROTO", "GGAL.BA"]).to_parquet(run_dir / "fundamentals.parquet")
    pipeline.etapa_3(cfg, run_dir)
    pipeline.etapa_5(cfg, run_dir, fast=True)
    idx = pd.bdate_range("2024-01-01", periods=60)
    pd.DataFrame({"ccl": np.linspace(1000, 1100, 60)}, index=idx).to_parquet(run_dir / "ccl.parquet")
    eq = np.cumprod(1 + np.random.default_rng(0).normal(0, 0.01, (60, 3)), axis=0)
    activos = ["GGAL", "AAPL"]
    metr = {"Retorno_anualizado": 0.1, "Volatilidad_anualizada": 0.2, "Sharpe_anualizado": 0.3,
            "Max_drawdown": -0.1, "VaR_hist_95": -0.02}
    riesgo = {"periodo": {"desde": "2024-01-01", "hasta": "2024-03-22", "ruedas": 60}, "rf_anual": 0.045,
              "activos": [{"Activo": a, **metr} for a in activos], "cartera": metr, "benchmark": metr, "merval": metr,
              "correlaciones": [{"activo": a, "GGAL": 1.0 if a == "GGAL" else 0.3, "AAPL": 0.3 if a == "GGAL" else 1.0}
                                for a in activos],
              "equity": [{"fecha": f"{d:%Y-%m-%d}", "Cartera": e[0], "Benchmark": e[1], "MERVAL": e[2]}
                         for d, e in zip(idx, eq)],
              "perfil": {"nombre": "moderado", "vol_max": 0.25, "drawdown_max": -0.3}, "dentro_del_perfil": True,
              "iteraciones": [{"vuelta": 0}]}
    (run_dir / "risk.json").write_text(json.dumps(riesgo), encoding="utf-8")

    pipeline.etapa_7(cfg, run_dir)                       # risk.json viejo: sin significancia
    pdf = (run_dir / "report.pdf").read_bytes()
    assert pdf.startswith(b"%PDF") and len(pdf) > 20_000
    assert json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["reporte"] == "report.pdf"

    riesgo["significancia"] = risk_r.significancia(riesgo, anios=3, n_pruebas=5)
    (run_dir / "risk.json").write_text(json.dumps(riesgo), encoding="utf-8")
    pipeline.etapa_7(cfg, run_dir)
    assert (run_dir / "report.pdf").read_bytes().startswith(b"%PDF")
    texto = build_report.texto_significancia(riesgo["significancia"])
    assert "5 configuraciones" in texto and build_report.escape(build_report.ETIQUETA_MERVAL) in texto


def test_nota_significancia_sólo_si_la_corrida_tiene_las_columnas(cfg):
    assert build_report.nota_significancia(pd.DataFrame({"ic": [0.2]}), cfg) == ""
    fc = pd.DataFrame({"ic": [0.2, 0.3, None], "ic_p": [0.1, 0.02, None], "ic_p_ajustado": [0.2, 0.06, None]})
    nota = build_report.nota_significancia(fc, cfg)
    assert "2 tickers" in nota and "BHY" in nota and "5%" in nota
    assert build_report._si_no(pd.NA) == "—" and build_report._si_no(True) == "Sí" and build_report._si_no(False) == "No"


def test_regla_conf_sigue_la_config_de_la_corrida(cfg):
    assert "no es significativo al 5%" in build_report.regla_conf(cfg)
    vieja = {**cfg["pronostico"], "ic_min": 0.10}
    del vieja["ic_min_alfa"]
    cfg_vieja = dataclasses.replace(cfg, raw={**cfg.raw, "pronostico": vieja})
    assert build_report.regla_conf(cfg_vieja) == "conf = min(1, IC / 0,30), y 0 si IC < 0,10."


def test_grupos_correlacionados_y_probabilidades():
    n = ["A", "B", "C", "D", "E"]
    c = pd.DataFrame(np.eye(5), index=n, columns=n)
    for a, b, v in [("A", "B", 0.75), ("B", "C", 0.79), ("D", "E", 0.71), ("A", "D", 0.5)]:
        c.loc[a, b] = c.loc[b, a] = v
    assert build_report.grupos_correlacionados(c) == ["A–B–C: 0,75–0,79", "D–E: 0,71"]
    assert build_report.prob(0.995) == ">99%" and build_report.prob(0.994) == "99%"
    assert build_report.motivo_legible("ValueError: sin datos") == "sin datos en Yahoo"
    assert build_report.categoria("upside mediana -3.1% bajo umbral") == build_report.categoria("upside mediana -70.7% bajo umbral")


def test_limitaciones_del_reporte_salen_del_readme(tmp_path):
    from core.config import RAIZ
    lim = build_report.limitaciones(RAIZ)
    fin = next(l for l in lim if l.startswith("<b>Financieras:</b>"))
    assert "financieras_extra" in fin and "AXP" in fin and "Credit Services (V, MA, PYPL), COIN" in fin
    assert not any("sector Financial Services" in l for l in lim)
    (tmp_path / "README.md").write_text("# x\n\n## Limitaciones conocidas\n\n- **A:** uno\n  dos `c` & d\n- **B:** tres\n\n## Otra\n- no\n",
                                        encoding="utf-8")
    assert build_report.limitaciones(tmp_path) == ["<b>A:</b> uno dos c &amp; d", "<b>B:</b> tres"]
