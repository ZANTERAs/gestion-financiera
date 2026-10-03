# Mejoras futuras

## Walk-forward de punta a punta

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
