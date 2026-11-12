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
- **Pruebas múltiples:** cada variante de config que se pruebe (cada `hash_decisiones` distinto)
  es una estrategia con su propia serie mensual de retornos fuera de muestra. Con todas las series,
  `pm.haircut_sharpe_conjunto(sharpes, n_obs, "bhy", periodos_anio=12)` da el Sharpe ajustado de
  cada una usando los p-valores de todas (BHY, el que recomiendan Harvey y Liu), en vez del Šidák
  con sólo N que usa hoy la etapa 6. Registrar las variantes en `runs/pruebas.csv` para que N
  incluya también las que se descartaron.
- **Cuánta historia hace falta:** `pm.umbral_retorno` despejado para los años, `(z · σ / μ)²`.
  Con la volatilidad de hoy (18,7%) y una prueba, un exceso de 21% por año se distingue de la suerte
  con 3 años, uno de 12% con ~9, uno de 10% con ~13 y uno de 5% con ~54; contando 6 variantes
  (Bonferroni, z = 2,64), casi el doble (5,5 / 17 / 24 / 97 años). Antes de construir el
  walk-forward, fijar qué exceso es plausible y si hay historia para detectarlo: con 15 años de
  datos diarios sólo se puede validar una estrategia que le gane a la tasa libre por ≥ 10% por año.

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

## DDM sólo con payout ratio ≥ 30%

Un dividendo chico respecto de las ganancias no es la forma en que la empresa devuelve valor, y
el DDM sale muy por debajo del precio y baja la mediana de los modelos (KGC: DDM 1,41 contra un
precio de 23,74). Regla propuesta: el DDM aplica sólo si el payout ratio (dividendos / ganancias,
`info["payoutRatio"]` de Yahoo o dividendo trailing / EPS) es ≥ 30%; si no, N/A con motivo
"payout bajo". Complementa la regla de recurrencia (pagos en 2 de los últimos 3 años).

## Costos de transacción y costo de la rotación

Agregar a `config.yaml` el costo por operación (comisión del broker + derechos de mercado + spread
bid/ask estimado, en % del monto operado, con un spread distinto para CEDEARs líquidos e
ilíquidos) y mostrar en la sección de cambios del reporte el costo estimado de la rotación de la
semana (`rotación × 2 × costo por operación`, porque cada punto de rotación es una compra y una
venta). Sirve para calibrar la banda sin operación: un cambio de peso sólo vale la pena si la
mejora esperada supera su costo.
