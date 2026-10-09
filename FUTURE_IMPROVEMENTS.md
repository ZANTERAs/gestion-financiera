# Mejoras futuras

## Predicción conformal para las bandas de 4a

Las bandas P10–P90 (o P05–P95) del pronóstico a 20 ruedas salen de la pérdida pinball y en el
walk-forward cubren bastante menos que lo nominal (ej. 56–60% contra 80% en ACN, ADBE, GLOB y
SUZB3). Hoy el reporte muestra siempre la cobertura histórica al lado de la banda. La mejora es
calibrarlas con predicción conformal (conformalized quantile regression): usar los residuos de
los folds del walk-forward para ensanchar la banda hasta la cobertura objetivo, por ticker.

## Walk-forward de punta a punta del pipeline

El backtest de la etapa 6 aplica la cartera de hoy hacia atrás: mide riesgo de las posiciones
actuales, no desempeño de la estrategia (y en un filtro de valor el sesgo de selección va en
contra). Para medir la estrategia hace falta re-correr el pipeline completo en fechas pasadas
usando sólo la información disponible en cada fecha:

- Para cada fecha de rebalanceo t (ej. mensual, últimos 5 años): ingesta truncada a t,
  heat score, valuación con estados contables publicados antes de t (cuidado con la fecha de
  publicación, no la de cierre), pronóstico entrenado sólo con datos ≤ t, cartera y topes.
- Medir el retorno de t a t+1 de esa cartera y encadenar; comparar contra el benchmark
  compuesto con el mismo rebalanceo.
- Requisitos: snapshots históricos de `info` (Yahoo sólo da el actual: analistas, beta,
  dividendos y sector cambian) y de las primas país; costo de cómputo de 4a/4b por fecha.

## Múltiplos sectoriales por peers

EV/EBITDA usa un múltiplo fijo por sector (constantes del repo de valuación, ej. Energía 7x
cuando las petroleras grandes cotizan a 4–5x). Mejor: la mediana del múltiplo de los peers de
la misma industria (el repo ya sabe buscarlos con `--peers`), calculada en la etapa 1 y
guardada en caché.

## Prima país separada en ke y kd

Hoy la prima se suma al WACC ya mezclado; al despejar `Ke` para el DDM toda la prima cae en
`Ke` amplificada por `1/0,70`. Lo correcto es sumarla a `Ke` y a `Kd` por separado (el WACC
subiría `prima × (0,70 + 0,30 × (1 − 0,21))`), lo que requiere que el repo de valuación acepte
`ke` y `kd` en vez de un WACC único.

## Cambios respecto de la corrida anterior

Cuando haya corridas semanales, el reporte debería abrir con una sección de diferencias contra la
última corrida completa (`runs/<fecha anterior>/`): tickers que entran y salen de la cartera (con
el motivo de la salida, tomado de `run.json → excluidos`), cambios de peso por encima de un umbral
(ej. ±1 pp), cambios de sector o de alerta, y si cambió el estado del perfil de riesgo. Requiere
elegir la corrida de referencia (la completa más reciente, nunca una `-fast`).

## Dividendo del DDM por cantidad de pagos

Hoy el DDM suma lo pagado en una ventana fija de 365 días antes del último precio. Mejor: los
últimos N pagos según la frecuencia detectada en el historial (4 si es trimestral, 2 si es
semestral, 1 si es anual). Resuelve MU (una fecha ex corrida deja 3 pagos trimestrales en la
ventana) y MBG (anclar la ventana en la última fecha ex duplica el pago anual).
