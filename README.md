# gestion-financiera

Pipeline de gestión de cartera de CEDEARs (BYMA) que orquesta cinco repos propios como
módulos: screening por heat score, valuación fundamental, pronóstico de retorno a 20 ruedas,
timing a una semana, construcción de cartera con topes y riesgo/backtest en R. Todo en USD.

> Proyecto educativo. **No es una recomendación de inversión.**

## Diagrama

```
0 Config ─ config/config.yaml + config/universe.csv  (hash y commits de submodules → run.json)
   │
1 Ingesta ─ única etapa con red (yfinance) · caché parquet con TTL · CCL implícito · sector
   │          → prices_usd.parquet, ccl.parquet, fundamentals.parquet
2 Screening ─ Heat Finder sobre todo el universo                 → heat_scores.parquet
   │
3 Valuación ─ DCF / Graham / EV-EBITDA / DDM, mediana, upside ≥ 10%  → valuation.parquet
   │          selección con histéresis vs la corrida anterior → ≤ 10 (run.json: top_pronostico)
   ├─ 4a Pronóstico 20 ruedas (BiLSTM, reusa modelos < 4 semanas)  → forecast_20d.parquet
   ├─ 4b Timing ~1 semana (LSTM horario, sólo EE.UU.)             → timing.parquet
   │
5 Cartera ─ S = 0,35·heat + 0,35·val + 0,30·pronóstico · topes 10% / 30% · bloque Panel Líder
   │          banda sin operación de 1 pp → weights.csv (incluye LIQUIDEZ)
6 Riesgo (R) ─ vol, Sharpe, drawdown, VaR, correlaciones vs benchmark 20/80
   │          si excede el perfil → vuelve a 5 con topes × 0,8 (máx. 3)   → risk.json
   │          ¿el Sharpe se distingue de la suerte? (Harvey y Liu)        → runs/pruebas.csv
7 Reporte ─ cambios vs corrida anterior con atribución (cambios.csv) · report.pdf
```

Cada etapa lee las salidas de las anteriores en `runs/<fecha>/` y es re-ejecutable por separado.

## Instalación

**Python 3.10+** (probado con 3.13):

```bash
git clone --recurse-submodules https://github.com/ZANTERAs/gestion-financiera.git
cd gestion-financiera
pip install -r requirements.txt
```

Los cinco repos están como submodules en `vendor/`, en su rama `pipeline-api`
(`git submodule update --init --recursive` si se clonó sin `--recurse-submodules`).

**R 4.x** con `PerformanceAnalytics`, `xts`, `zoo` y `jsonlite` (más los paquetes del repo de
riesgo; `Rscript vendor/risk_r/R/install_packages.R` los instala). Si `Rscript` no está en el
PATH, poner la ruta completa en `config/config.yaml → riesgo.rscript`
(ej. `C:/Program Files/R/R-4.6.1/bin/Rscript.exe`).

## Uso

```bash
python pipeline.py                  # todas las etapas (la primera vez entrena 4a/4b: ~2 h en CPU)
python pipeline.py --fast           # saltea 4a y 4b (S con heat y valuación); segundos con caché
python pipeline.py --only 3         # una sola etapa, leyendo las salidas previas de runs/<fecha>/
python pipeline.py --from 5         # desde una etapa hasta el final
python pipeline.py --fecha 2026-10-03 --from 7   # rehacer el reporte de una corrida
python pipeline.py -v               # logging DEBUG (incluye la salida de los repos y de R)
python -m pytest -q                 # tests (sin red)
```

La corrida completa escribe en `runs/<fecha>/` y `--fast` en `runs/<fecha>-fast/`: un `--fast`
nunca pisa una corrida completa. `run.json → modo` y el encabezado del reporte lo repiten.

**Salidas** (`runs/<fecha>/` o `runs/<fecha>-fast/`, git-ignored): `run.json` (config, hash, commits de submodules
y del monorepo, corrida anterior, selección con histéresis, atribución, modo, exclusiones con etapa y motivo,
liquidez, riesgo), `universe.csv` (copia del universo de la corrida), `prices_usd.parquet`, `ccl.parquet`,
`fundamentals.parquet`, `heat_scores.parquet`, `valuation.parquet`, `forecast_20d.parquet`,
`timing.parquet`, `weights.csv`, `risk.json`, `cambios.csv`, `report.pdf`. Además, `runs/pruebas.csv`:
una fila por corrida, para contar cuántas configuraciones se probaron (ver [¿Es suerte?](#es-suerte-pruebas-múltiples-harvey-y-liu-2015)).

### Corrida semanal programada (Programador de tareas de Windows)

`scripts\corrida_semanal.bat` corre la semanal completa (`python pipeline.py --fecha <hoy>`), deja el
log en `runs\<fecha>\pipeline.log` (con líneas de inicio y fin y el código de salida) y devuelve el
código del pipeline, que el Programador muestra como "Resultado de la última ejecución" (0 = OK).
Antes de cada corrida hay que cargar el EMBI del día en `config.yaml` (`prima_pais.AR`).

Registrarla (PowerShell, una vez; ajustar la ruta del repo y el horario):

```powershell
$accion = New-ScheduledTaskAction -Execute "C:\ruta\al\repo\scripts\corrida_semanal.bat"
$cuando = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Saturday -At 10:00
$ajustes = New-ScheduledTaskSettingsSet -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Hours 4)
Register-ScheduledTask -TaskName "gestion-financiera semanal" -Action $accion -Trigger $cuando -Settings $ajustes
```

- **Sábado 10:00** usa el cierre del viernes; `-StartWhenAvailable` la corre al prender la PC si a
  esa hora estaba apagada. El límite de 4 h cubre una semana con 3 reentrenamientos de 4a (~1,5 h).
- La tarea corre con tu usuario y sólo con la sesión iniciada (lo que crea `Register-ScheduledTask`
  por defecto), que es lo que necesita el `python` de la Microsoft Store. Si la tarea no encuentra
  Python, definí la variable de entorno de usuario `GF_PYTHON` con la ruta completa (`where python`).
- Probarla sin esperar: `Start-ScheduledTask -TaskName "gestion-financiera semanal"`; ver el
  resultado con `Get-ScheduledTaskInfo -TaskName "gestion-financiera semanal"` y en el log.

## Reporte (etapa 7)

`report.pdf` (A4 apaisado): resumen (CCL y fuente, primas país con fecha, embudo de tickers),
cartera (pesos con S, motivo, alerta y entrada escalonada; gráficos por sector y bloque),
detalle por ticker (modelos de valuación, mediana, upside, P(subvaluada) marcando si es
imputada, heat, IC, conf, P50 a 20 ruedas y banda **con su cobertura histórica**), riesgo
(cartera vs benchmark 20/80 vs MERVAL, curva de valor, drawdown y correlaciones, con la
advertencia sobre el backtest), exclusiones, limitaciones, mejoras futuras y disclaimer.
Las limitaciones se leen de la sección **Limitaciones conocidas** de este README y las mejoras
futuras de los títulos de `FUTURE_IMPROVEMENTS.md`: editar ahí, no en el código del reporte.
**Entrada escalonada** = 50% del peso ahora y 50% a la semana siguiente.

## Prima de riesgo país en el WACC (etapa 3)

`wacc_usado = max(auto_wacc + prima_pais[pais], wacc_min)`

- **`pais` es el país donde la empresa opera, no donde está constituida.** Ejemplos:
  VIST y CAAP → `AR` (constituidas en MX/LU, operan en Argentina); GLOB → `US` (sin prima AR).
- Las primas se cargan en `config/config.yaml` con valor (decimales), fecha, fuente y vencimiento,
  salvo AR, que baja sola:
  ```yaml
  prima_pais:
    AR: {rava: "RIESGO PAIS", fuente: "JP Morgan EMBI vía Rava Bursátil, último valor disponible", vence_dias: 7}
    BR: {valor: 0.0213, fecha: 2026-01-05, fuente: "Damodaran, Country Default Spreads (NYU Stern)", vence_dias: 365}
  ```
  La etapa 3 **falla** si `valor` está vacío y **avisa** si `fecha` supera `vence_dias`.
- **Fuentes, una por país y siempre la misma**, para que la serie sea comparable semana a semana:
  - **AR:** EMBI de JP Morgan vía Rava Bursátil. La etapa 1 baja el CSV del riesgo país
    (`rava.com/perfil/descarga-historicos/RIESGO PAIS`) y la prima es el **último valor disponible**,
    aunque sea intradiario, en pb / 10.000, con su fecha; queda en la config que registra `run.json`.
    Las llamadas sin etapa 1 (`--from 3`, `--only 7`) usan la que registró la corrida. Si el dato
    tiene más de `vence_dias` (7), la prima queda vacía y la etapa 3 corta. Para fijarla a mano,
    cargar `valor` y `fecha`: el valor manual gana.
  - **BR, ZA, CN, TW, UY:** tabla de Damodaran (NYU Stern), columna "Adj. Default Spread",
    actualización 2026-01-05; vence a los 365 días (se publica una o dos veces por año).
  - **Mercados desarrollados** (US, CA, GB, IE, DE, FR, NL, CH, AU, JP, SE, NO): prima 0
    explícita, sin fecha (no vence).
- **Ojo: AR y el resto son medidas parecidas pero no idénticas.** El EMBI es un spread de
  mercado diario sobre bonos soberanos en USD; el "Adj. Default Spread" de Damodaran es un spread
  de default derivado del rating soberano (ajustado), que se mueve sólo cuando se actualiza la tabla.
- `prima_pendiente = True` en `config/universe.csv` marca a quien va **sin prima porque su país
  no tiene prima cargada** (hoy ninguno). **Regla dura de la etapa 5:** un ticker con
  `prima_pendiente` no recibe peso (`motivo: prima país pendiente` en `weights.csv`). Un test
  verifica que la marca coincide con "país sin prima en config".

## Embudo

1. **Etapa 2** calcula el heat score de todo el universo CEDEAR.
2. **Etapa 3** valúa todo el universo. Es **elegible** quien pasa todos los filtros salvo el de
   upside (moneda de estados, antigüedad, ≥ 2 modelos) y **aprobado** (`pasa`) si además
   `upside ≥ cartera.entrada_upside_min` (10%), con el upside medido contra la mediana de los
   modelos válidos. P(subvaluada) no es una vía para pasar.
3. Los aprobados se ordenan por **prioridad = 0,5 · heat/100 + 0,5 · componente de valuación**,
   con `componente de valuación = clip(upside, 0, 1) × P(subvaluada)` (escala absoluta; sin
   Monte Carlo, P = 0,5 neutra y `p_imputada = True` en `valuation.parquet`).
   **Selección con histéresis** (`cartera.*` en `config.yaml`) contra la última corrida completa
   anterior (`runs/AAAA-MM-DD/weights.csv`, nunca una `-fast`; queda en `run.json: corrida_anterior`):
   - primero **se quedan** las posiciones actuales con `upside ≥ permanencia_upside_min` (5%) y
     puesto ≤ `top_n_permanencia` (15) por prioridad entre los elegibles con ese upside (o que
     cumplen la regla de entrada);
   - los lugares libres hasta `n_posiciones` (10) se llenan, por prioridad, con **nuevos** de
     `upside ≥ entrada_upside_min` (10%) y puesto ≤ `top_n_entrada` (10) entre los que tienen ese upside.
   La selección pasa a las etapas 4a/4b y a la cartera (`run.json: top_pronostico`); quién se queda,
   entra y sale (con motivo) queda en `run.json: seleccion`. Sin corrida anterior es el top 10 de siempre.
4. **Etapa 4a (pronóstico 20 ruedas, BiLSTM):** sobre el top 10, con el subyacente en USD.
   `IC` = promedio del walk-forward de 5 folds; `conf = min(1, IC / 0,30)` y `conf = 0` si el IC
   no es significativo al 5% en una prueba simple (`pronostico.ic_min_alfa`): el IC mínimo depende de
   las observaciones independientes de cada ticker (~0,23 con 15 años, ~0,35 con 6 años; hasta el
   2026-11-11 era 0,10 fijo). Componente del score: `comp_pron = clip(P50_20d / 0,10, −1, 1) × conf`.
   - **Moneda:** el modelo corre sobre el subyacente **en USD**, porque es el retorno que gana
     quien tiene el CEDEAR. Para subyacentes que cotizan en otra moneda (hoy MBG en EUR, BBAS3 y
     SUZB3 en BRL) se multiplican Open/High/Low/Close por el tipo de cambio diario
     (`<MON>USD=X`, rellenado con el último dato); **el volumen queda en su unidad original**
     (cantidad de acciones). El ETF sectorial y SPY de contexto son de EE.UU.
   - **Reentrenamiento escalonado:** cada ensemble (`cache/modelos/forecast_daily/`) vence a las
     4 semanas de **su** entrenamiento. Cada corrida reentrena como máximo
     `max_reentrenos_por_corrida` (3, unos 40 min cada uno en paralelo): primero los tickers sin
     modelo, después los vencidos más viejos. Los vencidos que no entran usan el modelo anterior
     y quedan marcados (`fuente: vencido (modelo anterior)`, `vencido = True` en
     `forecast_20d.parquet`). Así ninguna corrida pasa de ~1,5 h.
   **Etapa 4b (timing ~1 semana, LSTM horario):** sólo subyacentes que cotizan en EE.UU. (el
   modelo asume la sesión US de 7 barras); el resto queda en `timing.parquet` con motivo. Reusa
   `best_config.json` si tiene menos de 4 semanas (sólo reentrena la ventana ganadora); si no,
   corre el barrido de 4 ventanas. **No cambia S**: si `score_4b ≥ 0,5` y `P50_1sem < 0`,
   `weights.csv` marca `entrada_escalonada = True`. 4a y 4b entrenan tickers en paralelo
   (`pronostico.procesos`).
5. **Etapa 5:** **S = 0,35 · heat/100 + 0,35 · comp_val + 0,30 · comp_pron** (con `--fast`, sin 4a,
   heat y val se renormalizan a 0,5/0,5); si `S ≤ 0`, peso 0 con motivo. Pesos proporcionales a S,
   con topes duros de 10% por activo y 30% por sector (incluido el bloque Panel Líder). Lo que los
   topes no dejan asignar queda en la fila `LIQUIDEZ` de `weights.csv`, sin redistribuir.
   Los CEDEARs con upside > 100% y peso > 0 llevan `alerta: revisar manualmente` (no se excluyen).
   **Banda sin operación:** si `|peso nuevo − peso anterior| < cartera.banda_sin_operacion` (1 pp)
   queda el peso anterior (`motivo: sin operación (banda)`) y la diferencia va a liquidez; los topes
   de activo y sector siguen siendo duros sobre el resultado.
6. **Etapa 6 (R):** métricas de riesgo de 3 años en USD contra un **benchmark compuesto**
   `peso_total_local · MERVAL + (1 − peso_total_local) · SPY` (hoy 20/80), rebalanceado mensual
   igual que la cartera; el MERVAL solo queda como serie informativa. La liquidez rinde la tasa
   libre de riesgo (`riesgo.rf_anual`, 4,5%), la misma que usa el Sharpe, y queda fuera de la
   matriz de correlación. Si la cartera excede el perfil de riesgo, se rearma con topes × 0,8
   (sólo el bloque CEDEAR) hasta 3 veces.

7. **Etapa 7:** `cambios.csv` y la sección **Cambios respecto de la corrida anterior** del reporte
   (después del resumen): entradas, salidas con motivo, cambios de peso ≥ banda y **rotación** de
   la semana (`Σ |Δ peso| / 2`, con liquidez y Panel Líder). **Atribución por causa** sólo si cambió
   el hash de config o el commit de algún submodule: se rearman las etapas 3 y 5 con los datos de
   hoy y cada factor en su versión anterior o nueva, y el Δ de cada peso se reparte con Shapley;
   **mercado** es el resto. Separables: valores de config de `valuacion`, `cartera` y `score`
   presentes en ambas corridas, el universo (desde que la etapa 0 guarda `universe.csv` en la
   corrida) y el submodule de valuación. Claves nuevas o borradas, otros submodules y código del
   monorepo se listan como no separables y su efecto queda en mercado. Sin cambios: todo es mercado.

## Cómo leer el backtest (etapa 6)

**Mide el riesgo histórico de las posiciones actuales, no el desempeño de la estrategia.**
Volatilidad, drawdown, VaR y correlaciones dicen cuánto se movieron juntas, en los últimos 3
años, las posiciones que la cartera tiene hoy; sirven para chequear el perfil de riesgo.

El retorno contra el benchmark **no es una medida de desempeño**: la cartera se elige con datos
de hoy y se aplica hacia atrás. En un filtro de valor el sesgo de selección va **en contra**:
elegimos lo que bajó (eso es lo que abre el upside), así que el retorno histórico de la cartera
tiende a verse peor que el del benchmark sin decir nada sobre lo que viene. El reporte muestra
esa comparación siempre con esta advertencia. Medir la estrategia requiere un walk-forward de
punta a punta (ver `FUTURE_IMPROVEMENTS.md`).

## ¿Es suerte? Pruebas múltiples (Harvey y Liu, 2015)

**La idea.** Si cien personas tiran una moneda diez veces, alguna va a sacar nueve caras, y no
por saber tirar monedas. Con las inversiones pasa lo mismo: cuando se prueban muchas alternativas
(tickers, ventanas, configuraciones) y uno se queda con la que mejor dio, ese resultado está
inflado por la suerte de haber elegido al ganador. Campbell Harvey y Yan Liu proponen una cuenta
simple para descontarlo: en vez de preguntar "¿este resultado es bueno?", preguntar "¿qué tan
probable es ver algo así por azar, sabiendo cuántas cosas probé?".

**Las palabras del reporte.**
- **p-valor:** la probabilidad de ver un resultado tan bueno si en realidad no hubiera nada.
  Debajo de 5% se suele decir que "no es suerte".
- **p ajustado:** el mismo número, corregido por la cantidad de pruebas. Probar diez tickers y
  quedarse con el mejor es como tirar diez veces: el ajustado siempre es más alto.
- **Observaciones independientes:** cuántos datos distintos de verdad hay. Un retorno a 20 ruedas
  medido todos los días comparte 19 días con el del día siguiente, así que 15 años de historia
  dan unas 70 observaciones, no 3.500.
- **Haircut:** cuánto se recorta el Sharpe una vez contadas las pruebas.
- **Umbral de retorno:** cuánto habría que ganarle a la tasa libre de riesgo, por año, para que
  el resultado no se pueda atribuir a la suerte.

**Dónde se usa.**
- **Pronóstico a 20 ruedas (4a):** el IC de cada ticker tiene que ser significativo al 5% en una
  prueba simple para que la señal pese en el score. El IC mínimo depende de la historia: ~0,23
  con 15 años, ~0,35 con 6 años. Además, y sólo a modo informativo, el reporte muestra el p ajustado
  entre todos los tickers pronosticados (método BHY, el que recomiendan los autores). El 11/11 de
  2026 ninguno pasó ese ajuste: el mejor quedó en 0,47.
- **Timing a una semana (4b):** la ventana elegida es la mejor de cuatro y tiene unas 12
  observaciones independientes; su p se ajusta por esas cuatro (Šidák). Es informativo y no cambia
  la entrada escalonada.
- **Backtest (etapa 6):** el Sharpe de la cartera, del benchmark y del MERVAL, con su p-valor, el
  haircut y el umbral. Por ejemplo, el 11/11: con una volatilidad de 18,7% y 3 años de historia,
  la cartera tendría que ganarle a la tasa libre de riesgo por ~21% por año para descartar la
  suerte (con 10 años alcanzaría ~12%); le ganó por 7,6% (Sharpe 0,41, p = 0,47). Con tres años
  de historia, sólo una cartera excepcional se distingue de una con suerte.
- **Cuántas pruebas se hicieron:** `runs/pruebas.csv` guarda una fila por corrida, y la cantidad de
  configuraciones distintas (`hash_decisiones`) es el N del ajuste. Cuenta como configuración
  distinta todo lo que se podría ajustar mirando resultados (umbrales, pesos, topes, universo), no
  los datos de mercado como la prima país ni las opciones operativas.

**Qué no hace.** No vuelve buena una estrategia: sólo dice cuánta evidencia hay. Supone que los
retornos de un día no dependen de los del anterior (el Sharpe de Lo, que corrige eso, se guarda
aparte), y sólo cuenta lo que pasó por el pipeline: lo que se probó a mano afuera no entra, así
que el ajuste es un piso.

**Dónde está cada número:** `forecast_20d.parquet` (`ic_n_eff`, `ic_t`, `ic_p`, `ic_p_ajustado`,
`ic_significativo`), `timing.parquet` (`ic`, `ic_n_eff`, `ic_p`, `ic_p_ajustado`),
`risk.json → significancia` y `runs/pruebas.csv`. Las fórmulas están en `core/pruebas_multiples.py`.

Referencia: Harvey, C. R. y Liu, Y. (2015). "Backtesting". *The Journal of Portfolio Management*,
42(1). SSRN: <https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2345489>.

## Universo (`config/universe.csv`)

`cedear` es el código en BYMA y `underlying` el ticker de Yahoo del subyacente; pueden diferir
cuando el subyacente cambia de ticker y BYMA mantiene el código del CEDEAR (Barrick: CEDEAR `B`;
BNY Mellon: CEDEAR `BK`, subyacente `BNY` desde el 21/05/2026). **Un 404 de Yahoo se revisa primero
como posible cambio de ticker (casos: GOLD → B, BK → BNY).**

## Sector y región

- **Sector:** `info["sector"]` de Yahoo, leído en la etapa 1 y guardado en
  `runs/<fecha>/fundamentals.parquet`. Si `sector_override` de `universe.csv` tiene valor, se usa
  ese (con `motivo_override`); hoy PAMP → Utilities (Yahoo la pone en Industrials).
  `fundamentals.parquet` guarda ambos (`sector` usado y `sector_yahoo`). Es la clasificación de Yahoo (11 sectores con nombres
  propios: "Financial Services", "Consumer Cyclical", "Basic Materials"…), parecida a GICS
  pero no idéntica. El tope de 30% por sector se aplica sobre este campo, contando el bloque local.
- **Región:** columna `region` de `universe.csv` (LatAm / Europa), informativa; no tiene tope.

## Otras reglas de la etapa 3 (adaptador, no el repo de valuación)

- **Piso de WACC:** `wacc_min = 0.07`, para betas no confiables (negativas o casi nulas).
- **Tope de crecimiento:** `g_usado = min(crecimiento, wacc_usado − 0.02)`; con `g ≥ WACC` los
  flujos descontados del DCF crecerían año a año.
- **Financieras:** en bancos, aseguradoras y Capital Markets (industria de Yahoo `Banks - *`,
  `Insurance - *`, `Capital Markets`) el DCF y EV/EBITDA no aplican (`dcf_aplica = False`,
  `nota_modelos: no aplica a financieras`): el flujo operativo de un banco incluye depósitos y
  préstamos y su "deuda" es materia prima, así que ambos modelos dan valores sin sentido (ej. BBAS3:
  DCF 25 veces el precio). Quedan Graham y DDM; sin DCF no hay Monte Carlo y P(subvaluada) se imputa
  0,5. Medios de pago (V, MA, PYPL), COIN y BX conservan los cuatro modelos. Excepciones por ticker
  en `valuacion.financieras_extra` de `config.yaml`, con su motivo (AXP: holding bancario financiado
  con depósitos).
- **Mínimo de modelos:** si el composite tiene menos de 2 modelos válidos (valor > 0), el
  ticker no pasa (`motivo: composite con un solo modelo`); `n_modelos` queda en `valuation.parquet`.
- **Estados viejos:** si el último cierre contable tiene más de 16 meses respecto del último
  precio, el ticker no pasa (`motivo: estados de AAAA-MM (N meses)`).
- **Composite:** la etapa 3 usa la **mediana** de los modelos válidos (`composite_mediana`) para
  el upside (único criterio del filtro); `composite_media` queda en `valuation.parquet` como referencia. El CLI del repo de
  valuación sigue usando el promedio.

## Limitaciones conocidas

<!-- El reporte (etapa 7) lee esta sección tal cual: es la única fuente de las limitaciones. -->

- **Backtest:** mide el riesgo de las posiciones actuales, no el desempeño de la estrategia; en un
  filtro de valor el sesgo de selección va en contra.
- **Pruebas múltiples (Harvey y Liu, 2015):** los p-valores suponen retornos independientes (el Sharpe
  de Lo, que corrige la autocorrelación, es informativo) y N cuenta sólo las configuraciones distintas
  que quedaron registradas en `runs/` (`hash_decisiones`), no lo que se probó fuera del pipeline: el
  ajuste es un piso. Para el IC, las observaciones independientes salen de dividir las del
  walk-forward por el horizonte, porque los retornos a 20 ruedas se superponen.
- **Bandas del pronóstico 20d:** en el walk-forward cubren menos que lo nominal; se muestran siempre
  con su cobertura histórica.
- **P(subvaluada):** sale del Monte Carlo del DCF solo (no de los demás modelos); sin DCF se imputa 0,5.
- **Financieras:** DCF y EV/EBITDA no aplican a bancos, aseguradoras y Capital Markets (industria de
  Yahoo `Banks - *`, `Insurance - *`, `Capital Markets`) ni a los tickers de
  `valuacion.financieras_extra` (hoy AXP: holding bancario financiado con depósitos), porque su flujo
  operativo incluye depósitos y préstamos; quedan Graham y DDM, con el mínimo de 2 modelos. Credit
  Services (V, MA, PYPL), COIN y Asset Management (BX) no están alcanzados y conservan los cuatro modelos.
- **Dividendo del DDM:** es la suma de lo pagado en los 365 días previos al último precio. Los
  dividendos extraordinarios de esa ventana entran en la suma y el DDM los trata como recurrentes;
  una fecha ex corrida puede dejar 3 pagos trimestrales adentro (MU), y a algunos tickers les faltan
  pagos en el historial de Yahoo (ACN, TTE, KGC, PAAS, AZN): en ambos casos el DDM sale bajo.
- **Kd sin spread de crédito:** el repo de valuación toma `Kd = tasa libre de riesgo (4,5%)` para
  todas las empresas; una empresa endeudada o de peor calificación queda con un WACC subestimado.
- **Prima país en el WACC:** se suma al WACC ya mezclado. Al despejar `Ke` del WACC para el DDM,
  toda la prima cae en `Ke` amplificada por `1/0,70` (AR 5,88% → `Ke` +8,4 pp). Lo correcto es
  sumarla a `Ke` y a `Kd` por separado, con lo que el WACC subiría
  `prima × (0,70 + 0,30 × (1 − 0,21)) = prima × 0,937`. AR (EMBI, spread de mercado diario) y el
  resto (Damodaran, default spread por rating) son medidas parecidas, no idénticas.
- **MERVAL:** S&P lo calculó hasta el 16/10/2026 y desde el 19/10 es el MSCI MERVAL (sin CEDEARs,
  tope de 15% por acción). Yahoo no lo sigue: desde 2021-11 sale del CSV público de Rava Bursátil
  (sin API ni contrato) y antes, de la historia de Yahoo llevada a la escala de Rava (÷ 28,4895). En
  33 ruedas Rava y Yahoo difieren más de 0,5% (manda Rava) y a Rava le faltan 20 ruedas en las que
  BYMA operó (se completan con Yahoo).
- **Sector:** clasificación de Yahoo (parecida a GICS, no idéntica), con overrides documentados en
  `universe.csv`.
- **Múltiplos EV/EBITDA:** fijos por sector en el repo de valuación, no por peers.
- **Estados contables:** se aceptan hasta 16 meses de antigüedad; los ratios CEDEAR están cargados
  de memoria (`ratio_verificado = False`).
- **Timing 1 semana:** sólo para subyacentes que cotizan en EE.UU.; es informativo y no cambia el score.
- **Pronóstico en USD:** el OHLC de subyacentes no-USD se convierte con el tipo de cambio diario; el
  volumen queda en su unidad.
