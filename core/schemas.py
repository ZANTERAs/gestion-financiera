"""Esquemas pandera de cada tabla que cruza una frontera entre etapas."""
from __future__ import annotations

import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema, Index

UNIVERSO = DataFrameSchema(
    {
        "cedear": Column(str, unique=True),
        "underlying": Column(str, unique=True),
        "ratio": Column(float, Check.gt(0), coerce=True),
        "sector": Column(str),
        "tipo": Column(str, Check.isin(["cedear", "local"])),
        "ratio_verificado": Column(bool, coerce=True),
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
