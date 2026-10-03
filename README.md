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
- Empresas que operan en varios países sin una prima única definida (hoy MELI y ARCO) van
  sin prima y con `prima_pendiente = True` en `config/universe.csv`; el reporte las señala
  si quedan con peso > 0 en la cartera.
