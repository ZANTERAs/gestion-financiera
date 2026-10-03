# gestion-financiera

> README completo (instalación, uso, diagrama) pendiente para el paso 6.

## Prima de riesgo país en el WACC (etapa 3)

`wacc_usado = max(auto_wacc + prima_pais[pais], wacc_min)`

- **`pais` es el país donde la empresa opera, no donde está constituida.** Ejemplos:
  VIST y CAAP → `AR` (constituidas en MX/LU, operan en Argentina); GLOB → `US` (sin prima AR).
- Las primas se cargan en `config/config.yaml` con fecha y fuente:
  ```yaml
  prima_pais:
    AR: {valor: 0.0650, fecha: 2026-10-02, fuente: "JP Morgan EMBI"}   # EMBI en decimales
  ```
  La etapa 3 **falla** si `valor` está vacío y **avisa** si `fecha` tiene más de 30 días.
- `prima_pendiente = True` en `config/universe.csv` marca a quien va **sin prima porque todavía
  no está cargada**: todo subyacente con `pais` distinto de AR y US (BR, GB, CA, DE, CN, …) y las
  empresas que operan en varios países sin una prima única (MELI, ARCO). US no lleva prima.
  El reporte las señala si quedan con peso > 0. Un test verifica que la marca coincide con
  "país fuera de US y sin prima en config".

## Otras reglas de la etapa 3 (adaptador, no el repo de valuación)

- **Piso de WACC:** `wacc_min = 0.07`, para betas no confiables (negativas o casi nulas).
- **Tope de crecimiento:** `g_usado = min(crecimiento, wacc_usado − 0.02)`; con `g ≥ WACC` los
  flujos descontados del DCF crecerían año a año.
- **Mínimo de modelos:** si el composite tiene menos de 2 modelos válidos (valor > 0), el
  ticker no pasa (`motivo: composite con un solo modelo`); `n_modelos` queda en `valuation.parquet`.
- **Estados viejos:** si el último cierre contable tiene más de 16 meses respecto del último
  precio, el ticker no pasa (`motivo: estados de AAAA-MM (N meses)`).
