"""Esquemas pandera de cada tabla que cruza una frontera entre etapas."""
from __future__ import annotations

import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema, Index

UNIVERSO = DataFrameSchema(
    {
        "cedear": Column(str, unique=True),
        "underlying": Column(str, unique=True),
        "ratio": Column(float, Check.gt(0), coerce=True),
        "region": Column(str, Check.isin(["LatAm", "Europa"]), nullable=True),  # informativa; el sector sale de Yahoo
        "tipo": Column(str, Check.isin(["cedear", "local"])),
        "pais": Column(str, Check.str_length(2, 2)),               # país donde opera (define la prima)
        "pais_constitucion": Column(str, Check.str_length(2, 2)),  # domicilio según Yahoo, trazabilidad
        "ratio_verificado": Column(bool, coerce=True),
        "prima_pendiente": Column(bool, coerce=True),  # prima país sin definir (opera en varios países)
        "sector_override": Column(str, nullable=True),  # si tiene valor, reemplaza al sector de Yahoo
        "motivo_override": Column(str, nullable=True),
    },
    strict=True,
)

_FECHAS = Index("datetime64[ns]", unique=True, coerce=True)

OHLCV = DataFrameSchema(
    {
        "Open": Column(float, nullable=True, coerce=True),
        "High": Column(float, nullable=True, coerce=True),
        "Low": Column(float, nullable=True, coerce=True),
        "Close": Column(float, Check.gt(0), coerce=True),
        "Volume": Column(float, Check.ge(0), nullable=True, coerce=True),
    },
    index=_FECHAS,
    checks=Check(lambda df: df.index.is_monotonic_increasing, error="fechas desordenadas"),
)

# Tabla ancha fecha × ticker con precios de cierre en USD.
PRECIOS_USD = DataFrameSchema(
    {".+": Column(float, Check.gt(0), nullable=True, regex=True, coerce=True)},
    index=_FECHAS,
    checks=Check(lambda df: df.index.is_monotonic_increasing, error="fechas desordenadas"),
)

CCL = pa.SeriesSchema(float, Check.gt(0), index=_FECHAS, name="ccl", coerce=True)

_BASE = {
    "ticker": Column(str, unique=True),
    "underlying": Column(str),
    "as_of": Column("datetime64[ns]", nullable=True, coerce=True),
}

HEAT = DataFrameSchema(
    {
        **_BASE,
        "heat": Column(float, Check.in_range(0, 100)),
        "valuacion": Column(float, Check.in_range(0, 30)),
        "analistas": Column(float, Check.in_range(0, 25)),
        "earnings": Column(float, Check.in_range(0, 20)),
        "momentum": Column(float, Check.in_range(0, 15)),
        "tecnico": Column(float, Check.in_range(0, 10)),
        "rank": Column(int, Check.ge(1)),
    },
    strict=True,
)

FUNDAMENTALS = DataFrameSchema(
    {
        "ticker": Column(str, unique=True),
        "underlying": Column(str),
        "sector": Column(str),                 # sector usado: override de universe.csv o, si no, el de Yahoo
        "sector_yahoo": Column(str, nullable=True),
        "industria": Column(str, nullable=True),   # info["industry"] de Yahoo: regla de financieras (etapa 3)
    },
    strict=True,
)

VALUACION = DataFrameSchema(
    {
        **_BASE,
        **{c: Column(float, Check.ge(0), nullable=True) for c in
           ["precio", "dcf", "graham", "ddm", "ev_ebitda", "composite_media", "composite_mediana", "mc_p10", "mc_p50", "mc_p90"]},
        "n_modelos": Column(int, Check.in_range(0, 4)),   # modelos con valor > 0 en el composite
        "wacc_auto": Column(float, nullable=True),
        "wacc_usado": Column(float, nullable=True),
        "g_usado": Column(float, nullable=True),
        "wacc_ajustado": Column(bool),
        "cierre_estados": Column("datetime64[ns]", nullable=True),
        "dcf_aplica": Column(bool),
        "upside": Column(float, Check.ge(-1), nullable=True),
        "p_subvaluada": Column(float, Check.in_range(0, 1), nullable=True),
        "p_imputada": Column(bool),            # sin Monte Carlo → P = 0,5 (neutro)
        "nota_modelos": Column(str, nullable=True),   # modelos que no aplican y por qué
        "elegible": Column(bool),              # pasa todos los filtros salvo el umbral de upside (permanencia)
        "pasa": Column(bool),                  # elegible y upside ≥ cartera.entrada_upside_min ("aprobado")
        "motivo": Column(str, nullable=True),
    },
    strict=True,
)
