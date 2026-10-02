"""Adaptadores: envuelven cada repo de vendor/ con el contrato run(tickers, cfg) -> DataFrame."""
from __future__ import annotations

import importlib
import sys
from types import ModuleType

from core.config import RAIZ


def importar_vendor(carpeta: str, modulo: str) -> ModuleType:
    """Importa `modulo` desde vendor/<carpeta> (agrega la carpeta a sys.path una vez)."""
    ruta = str(RAIZ / "vendor" / carpeta)
    if ruta not in sys.path:
        sys.path.insert(0, ruta)
    return importlib.import_module(modulo)
