"""Carga y validación de la configuración del pipeline."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from core import schemas

RAIZ = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Config:
    """Configuración inmutable de una corrida.

    Atributos:
        raw: contenido de config.yaml como dict.
        universo: tabla validada de config/universe.csv.
        raiz: directorio base contra el que se resuelven las rutas relativas.
    """

    raw: dict[str, Any]
    universo: pd.DataFrame
    raiz: Path = RAIZ

    def __getitem__(self, clave: str) -> Any:
        return self.raw[clave]

    def ruta(self, clave: str) -> Path:
        """Devuelve la ruta absoluta configurada en `rutas.<clave>`."""
        return self.raiz / self.raw["rutas"][clave]

    @property
    def hash(self) -> str:
        """SHA-256 (12 caracteres) de la config y el universo, para run.json."""
        blob = json.dumps(self.raw, sort_keys=True, default=str) + self.universo.to_csv(index=False)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]

    def underlying(self, ticker: str) -> str:
        """Ticker de Yahoo del subyacente de un CEDEAR (o de la acción local)."""
        return self.universo.set_index("cedear").at[ticker, "underlying"]


def validar(raw: dict[str, Any]) -> None:
    """Chequea coherencia entre parámetros; levanta ValueError si algo no cierra."""
    s = raw["score"]
    if abs(s["peso_heat"] + s["peso_val"] + s["peso_pronostico"] - 1) > 1e-9:
        raise ValueError("score: los pesos deben sumar 1")
    c = raw["cartera"]
    local = c["bloque_local"]
    if abs(sum(local["pesos"].values()) - 1) > 1e-9:
        raise ValueError("cartera.bloque_local.pesos deben sumar 1")
    if not 0 <= local["peso_total"] < 1:
        raise ValueError("cartera.bloque_local.peso_total debe estar en [0, 1)")
    peor = local["peso_total"] * max(local["pesos"].values())
    if peor > c["tope_activo"] + 1e-9:
        raise ValueError(
            f"bloque local inviable: su mayor activo pesa {peor:.3f} > tope_activo {c['tope_activo']}"
        )
    if not (c["permanencia_upside_min"] <= c["entrada_upside_min"] and c["top_n_permanencia"] >= c["top_n_entrada"]):
        raise ValueError("cartera: la permanencia no puede ser más exigente que la entrada")
    if c["n_posiciones"] < 1 or not 0 <= c["banda_sin_operacion"] < c["tope_activo"]:
        raise ValueError("cartera: n_posiciones ≥ 1 y 0 ≤ banda_sin_operacion < tope_activo")
    if raw["riesgo"]["perfil"] not in raw["riesgo"]["perfiles"]:
        raise ValueError(f"riesgo.perfil desconocido: {raw['riesgo']['perfil']}")


def cargar(ruta: Path | str = RAIZ / "config" / "config.yaml", raiz: Path = RAIZ) -> Config:
    """Lee config.yaml + universe.csv, los valida y devuelve un Config."""
    raw = yaml.safe_load(Path(ruta).read_text(encoding="utf-8"))
    validar(raw)
    universo = pd.read_csv(raiz / raw["rutas"]["universo"])
    return Config(raw=raw, universo=schemas.UNIVERSO.validate(universo), raiz=raiz)
