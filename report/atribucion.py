"""Cambios de cartera contra la corrida completa anterior y su atribución por causa (etapa 7).

Sin cambios de config (hash) ni de commits de submodules, todo el cambio es "mercado". Si cambiaron,
se rearman las etapas 3 (valuación y selección con histéresis) y 5 (pesos) sobre los datos de hoy en
cada combinación de factores (versión anterior o nueva) y el cambio de cada peso se reparte con Shapley:

    Δ peso = mercado + Σ factores,   mercado ≈ pesos(datos de hoy, factores como antes) − pesos anteriores

Factores separables: valores de config de las secciones que usan las etapas 3 y 5 presentes en ambas
corridas, el universo (si la corrida anterior guardó universe.csv) y el submodule de valuación (su
versión anterior se carga con `git show`). El resto (claves nuevas o borradas, otras secciones, otros
submodules, código del monorepo) se lista como no separable: su efecto queda dentro de "mercado".
"""
from __future__ import annotations

import copy
import dataclasses
import importlib.util
import inspect
import itertools
import json
import logging
import shutil
import subprocess
import sys
import tempfile
import types
from math import factorial
from pathlib import Path

import pandas as pd

from core.config import RAIZ, Config

log = logging.getLogger(__name__)

SECCIONES = ("valuacion", "cartera", "score")   # las que usan las etapas 3 y 5 (las que se rearman)
MAX_FACTORES = 5                                # 2^5 = 32 valuaciones de ~10 s; con más se agrupa por sección
CODIGO = "código de valuación"
MODULO = "fundamental_analysis"


def _norm(x):
    """Config comparable entre run.json (fechas como texto) y config.yaml (fechas como date)."""
    return json.loads(json.dumps(x, default=str, sort_keys=True))


def detectar(prev: dict, run: dict, prev_dir: Path, run_dir: Path) -> tuple[dict[str, list], list[str]]:
    """(factores separables {nombre: [(sección, clave, valor anterior)] o commit anterior}, no separables)."""
    if prev.get("config_hash") == run.get("config_hash") and prev.get("submodules") == run.get("submodules"):
        return {}, []
    a, b = _norm(prev["config"]), _norm(run["config"])
    factores, no_sep = {}, []
    for sec in sorted(set(a) | set(b)):
        sa, sb = a.get(sec), b.get(sec)
        if sa == sb:
            continue
        if sec not in SECCIONES or not (isinstance(sa, dict) and isinstance(sb, dict)):
            no_sep.append(sec)
            continue
        for k in sorted(set(sa) | set(sb)):
            if sa.get(k) != sb.get(k):
                if k in sa and k in sb:
                    factores[f"{sec}.{k}"] = [(sec, k, sa[k])]
                else:
                    no_sep.append(f"{sec}.{k} ({'nueva' if k in sb else 'borrada'})")
    if prev.get("config_hash") != run.get("config_hash"):
        u_prev, u_hoy = prev_dir / "universe.csv", run_dir / "universe.csv"
        if not u_prev.exists():
            no_sep.append("universo (la corrida anterior no guardó universe.csv)")
        elif u_hoy.exists() and u_prev.read_text(encoding="utf-8") != u_hoy.read_text(encoding="utf-8"):
            factores["universo"] = [("universo", None, str(u_prev))]
    sa, sb = prev.get("submodules", {}), run.get("submodules", {})
    for nombre in sorted(set(sa) | set(sb)):
        if sa.get(nombre) != sb.get(nombre):
            if nombre == "valuation" and sa.get(nombre):
                factores[CODIGO] = sa[nombre]
            else:
                no_sep.append(f"submodule {nombre}")
    if prev.get("commit") != run.get("commit"):
        no_sep.append("código del monorepo" + ("" if prev.get("commit") else " (sin registro en la corrida anterior)"))
    if len(factores) > MAX_FACTORES:   # agrupa la config por sección para no pasar de 2^MAX_FACTORES escenarios
        agrupados = {}
        for nombre, v in factores.items():
            if isinstance(v, list) and "." in nombre:
                agrupados.setdefault(nombre.split(".")[0], []).extend(v)
            else:
                agrupados[nombre] = v
        factores = agrupados
    return factores, no_sep


class _Compat(types.ModuleType):
    """Versión anterior de un módulo con la interfaz de la actual: descarta los kwargs que no conoce
    y toma de la actual lo que le falta."""

    def __init__(self, viejo: types.ModuleType, nuevo: types.ModuleType):
        super().__init__(viejo.__name__)
        self._viejo, self._nuevo = viejo, nuevo

    def __getattr__(self, nombre):
        if not hasattr(self._viejo, nombre):
            return getattr(self._nuevo, nombre)
        v = getattr(self._viejo, nombre)
        if inspect.isfunction(v):
            params = inspect.signature(v).parameters
            if not any(p.kind is p.VAR_KEYWORD for p in params.values()):
                return lambda *a, **k: v(*a, **{x: y for x, y in k.items() if x in params})
        return v


def _valuacion_anterior(commit: str, tmp: Path) -> types.ModuleType | None:
    from adapters import importar_vendor

    r = subprocess.run(["git", "-C", str(RAIZ / "vendor" / "valuation"), "show", f"{commit}:{MODULO}.py"],
                       capture_output=True, text=True, encoding="utf-8")
    if r.returncode:
        log.warning("atribución: no se pudo leer %s.py en %s", MODULO, commit[:7])
        return None
    ruta = tmp / f"{MODULO}_{commit[:7]}.py"
    ruta.write_text(r.stdout, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(ruta.stem, ruta)
    viejo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(viejo)
    return _Compat(viejo, importar_vendor("valuation", MODULO))


def _escenario(nuevos: frozenset, factores: dict, cfg: Config, run_dir: Path, prev_dir: Path, d: Path,
               vueltas: int, fa_viejo) -> pd.Series:
    """Pesos con los datos de hoy, los factores de `nuevos` en su versión actual y el resto en la anterior.

    Los topes son los de la config del escenario, endurecidos `vueltas` veces como en la etapa 6 de hoy.
    """
    import pipeline
    from portfolio import build

    raw, universo = copy.deepcopy(cfg.raw), cfg.universo
    for nombre, cambios in factores.items():
        if nombre in nuevos or nombre == CODIGO:
            continue
        for sec, k, viejo in cambios:
            if sec == "universo":
                universo = pd.read_csv(viejo)
            else:
                raw[sec][k] = copy.deepcopy(viejo)
    cfg_e = dataclasses.replace(cfg, raw=raw, universo=universo)
    d.mkdir(parents=True)
    for f in ("heat_scores.parquet", "fundamentals.parquet", "timing.parquet"):
        if (run_dir / f).exists():
            shutil.copy(run_dir / f, d / f)
    # pronóstico de hoy; los que hoy no se pronosticaron usan el de la corrida anterior.
    # Sin pronóstico hoy (--fast) no se copia ninguno: la cartera de hoy se armó sin 4a.
    if (run_dir / "forecast_20d.parquet").exists():
        fc = [pd.read_parquet(x / "forecast_20d.parquet") for x in (run_dir, prev_dir) if (x / "forecast_20d.parquet").exists()]
        pd.concat(fc).drop_duplicates("ticker").to_parquet(d / "forecast_20d.parquet")
    (d / "run.json").write_text(json.dumps({"excluidos": {}, "corrida_anterior": str(prev_dir)}), encoding="utf-8")

    actual = sys.modules.get(MODULO)
    if CODIGO in factores and CODIGO not in nuevos and fa_viejo is not None:
        sys.modules[MODULO] = fa_viejo
    try:
        pipeline.etapa_3(cfg_e, d)
    finally:
        if actual is not None:
            sys.modules[MODULO] = actual
    # ponytail: misma cantidad de vueltas de endurecimiento que hoy; con la config anterior la etapa 6 podría
    # haber cortado en otra vuelta (rearmar el loop con R por escenario si eso llega a pesar).
    k, c = cfg_e["riesgo"]["factor_endurecer"] ** vueltas, cfg_e["cartera"]
    pesos = build.construir(pipeline.candidatos(d, cfg_e), cfg_e, pipeline.sectores(d), c["tope_activo"] * k,
                            c["tope_sector"] * k, previos=pipeline.previos_cedear(d))
    return pesos.set_index("ticker").peso


def shapley(valor, factores: list[str]) -> dict[str, pd.Series]:
    """Contribución de cada factor a valor(todos) − valor(ninguno), promediando sobre los órdenes."""
    n, out = len(factores), {}
    for f in factores:
        otros = [g for g in factores if g != f]
        out[f] = sum(factorial(r) * factorial(n - r - 1) / factorial(n)
                     * (valor(frozenset(S) | {f}) - valor(frozenset(S)))
                     for r in range(n) for S in itertools.combinations(otros, r))
    return out


def calcular(run_dir: Path, cfg: Config) -> pd.DataFrame | None:
    """Escribe run_dir/cambios.csv y run.json:atribucion; None si no hay corrida anterior.

    cambios.csv: ticker, bloque, peso_anterior, peso, delta, tipo, mercado, <un aporte por factor>, causa.
    """
    import pipeline
    from portfolio import build

    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    if not run.get("corrida_anterior"):
        return None
    prev_dir = Path(run["corrida_anterior"])
    prev = json.loads((prev_dir / "run.json").read_text(encoding="utf-8"))
    leer = lambda x: pd.read_csv(x / "weights.csv", keep_default_na=False, na_values=[""])
    t = build.cambios(leer(prev_dir), leer(run_dir), cfg["cartera"]["banda_sin_operacion"])
    factores, no_sep = detectar(prev, run, prev_dir, run_dir)
    info = {"contra": prev_dir.name, "factores": list(factores), "no_separables": no_sep}

    aportes = {}
    if factores:
        vueltas = json.loads((run_dir / "risk.json").read_text(encoding="utf-8"))["iteraciones"][-1]["vuelta"]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            fa_viejo = _valuacion_anterior(factores[CODIGO], tmp) if CODIGO in factores else None
            memo: dict[frozenset, pd.Series] = {}

            def valor(S: frozenset) -> pd.Series:
                if S not in memo:
                    w = _escenario(S, factores, cfg, run_dir, prev_dir, tmp / f"e{len(memo)}", vueltas, fa_viejo)
                    memo[S] = w.reindex(t.ticker).fillna(0.0).set_axis(t.index)
                return memo[S]

            aportes = shapley(valor, list(factores))
            info["control"] = bool((valor(frozenset(factores)) - t.peso).abs().max() < 1e-6)
        if not info["control"]:
            log.warning("atribución: el escenario con todo nuevo no reproduce la cartera; la diferencia queda en mercado")
    for nombre, v in aportes.items():
        t[nombre] = v
    t["mercado"] = t.delta - sum(aportes.values()) if aportes else t.delta
    comps = ["mercado", *aportes]
    t["causa"] = t[comps].abs().idxmax(axis=1).where(t.tipo != "igual", "")
    t.to_csv(run_dir / "cambios.csv", index=False, float_format="%.10g")
    pipeline.actualizar_run(run_dir, atribucion=info)
    log.info("cambios vs %s: %s; rotación %.1f%%; factores: %s", prev_dir.name,
             t.tipo.value_counts().to_dict(), 100 * t.delta.abs().sum() / 2, ", ".join(factores) or "ninguno (mercado)")
    return t
