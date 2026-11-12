# gestion-financiera — contexto para Claude Code

> Claude Code carga este archivo al abrir el repo. Leelo completo antes de hacer nada: §0 es dónde
> quedamos y qué sigue; al final está el prompt original (rol, objetivo, contratos, reglas, criterios
> de aceptación). Los pasos 1-6 del "Orden de trabajo" están cerrados.
>
> **Cómo trabaja el usuario:** paso a paso; al cerrar cada paso, mostrar `python -m pytest -q`.
> Preguntar antes de cambiar la lógica de los modelos. Los PRs de los repos de vendor/ no se
> mergean hasta que el usuario los revise. Cuenta de GitHub: ZANTERAs.

Última actualización: 2026-11-11.

---

## 0. Próxima sesión: dónde quedamos (2026-11-11, corrida semanal)

**2026-11-11 — pruebas múltiples (Harvey & Liu 2015), PR #1 del monorepo mergeado (42f4d44):**
pasos 1-6 cerrados, tests 150 passed. `core/pruebas_multiples.py` (del usuario); `Config.hash_decisiones` cuenta N
(sin `prima_pais` ni claves operativas); 4a: columnas `ic_n_eff/ic_t/ic_p/ic_p_ajustado/ic_significativo` y **opción B
elegida**: `conf = 0` si el IC < IC crítico al 5% de una prueba simple según n_eff (`pronostico.ic_min_alfa`, antes
`ic_min: 0.10`); sobre el 11/11 sólo MBG, SUZB3 y CAAP tienen señal (CAAP justo: 0,320 vs 0,317). 4b: IC/n_eff/p de la
ventana elegida con Šidák por 4 ventanas (informativo). Etapa 6: `risk.json → significancia` y `runs/pruebas.csv`
(fuente de N; lo crea la próxima etapa 6 real, todavía no existe). Reporte: p ajust./Signif. en 4a y párrafo
"¿Es suerte?" en riesgo. README: sección "¿Es suerte?" + limitación. Diagnóstico del 11/11 reproducido (Sharpe 0,41,
t 0,72, p 0,47); el umbral a 3 años da 21%/año (el diagnóstico decía ~23%). vendor/forecast_daily: PR #1
(`wf_ic_folds`, `wf_n_test_folds` en `wf_metrics`, sólo metadata) mergeado a `pipeline-api` 02118b4; puntero
actualizado; los modelos los van a tener a medida que se reentrenen (4a sigue usando `secuencias_test_wf`, que el
test de humo verifica contra el vendor real). **Siguiente:** primera corrida semanal con la regla B (crea `runs/pruebas.csv`).

**2026-11-11 — corrida semanal completa** (`runs/2026-11-11/`, 16:18 → 18:34, 2 h 16 min, rc=0, lanzada por
`corrida_semanal.bat`). Prima AR 0,0853 (EMBI 10/11, commit 81d363a). PR #3 mergeado ese día (16:16) → vendor/valuation
`pipeline-api` c80d49a → monorepo 0f95298 (merge `ddm-recurrente`); la corrida ya lo usa. Referencia: `runs/2026-10-09/`
ahora es la corrida **con histéresis** (la oficial sin histéresis pasó a `runs/2026-10-09-oficial/`) → pregunta resuelta.
- Tiempos: 4a 54 min (reentrenó GLOB, MBG, ADBE; los otros 7 con modelo `vencido`); 4b 80 min (los 8 best_config.json
  del 09/10 vencidos → autotune de todos, 25-45 min por ticker vs 7-9 en octubre). Misma carga que en octubre (mismas
  ventanas y barras en `*_best_config.log`, que se van sumando); los workers usaron ~0,4 núcleos c/u en 4b vs ~2,7 en
  4a, sin eventos de energía ni térmicos. Hipótesis sin confirmar: power throttling de Windows (Core Ultra 7 155U,
  2 núcleos P) o temperatura.
- Cartera: ADBE/GLOB/MBG 10% (tope; alerta upside > 100%), BP 9,57%, SHEL 7,31%, VIST 6,94%, SUZB3 6,27%, TTE 6,18%,
  KGC 5,46%, CAAP 4,66%; Panel Líder 20%; liquidez 3,6%; Energy en el tope de 30%. Entrada escalonada: BP, SHEL, TTE,
  CAAP. La primera pasada dio vol 14,7%, dd −9,5% sobre **84 ruedas, no 3 años**: Yahoo devuelve `^MERV` sólo del
  2026-07-17 al 2026-10-16 (la descarga pisó la caché completa) y `risk_r.preparar_precios` hace `dropna()`.
  **Arreglado (3caad03):** la ingesta no pisa la caché con una descarga de menos de la mitad de filas; la etapa 6 corta
  con error si una serie recorta la ventana y avisa si alguna no tiene datos en la última semana. Tests: 113 passed.
  `^MERV` reconstruido en la caché desde `runs/2026-10-09/` (MERVAL USD × CCL; coincide con Yahoo en 60 ruedas, dif. máx
  9e-8) + las 64 de Yahoo → 2011-10-11 a 2026-10-16 (desde el 16/10, plano). Re-corridas etapa 1 (desde caché) y 6-7:
  weights.csv y cambios.csv idénticos; ventana 774 ruedas; cartera +10,8%/año, vol 18,7%, dd −23,4%, Sharpe 0,41;
  benchmark +25,9%/año, dd −21,5%; MERVAL +33,8%/año, vol 47,3%, dd −54,1%.
- **MERVAL desde Rava (ad747ec):** S&P dejó de calcular el MERVAL el 16/10/2026; desde el 19/10 es el MSCI MERVAL
  y Yahoo no lo sigue (no va a volver). `data.descargar_rava`: CSV público `rava.com/perfil/descarga-historicos/MERVAL`
  (~5 años, sin login); decisión del usuario: Rava manda en 2021-2026 aunque en 33 ruedas difiera > 0,5% de Yahoo;
  la historia previa y las 20 ruedas que le faltan a Rava salen de la caché a su escala (÷ 28,4895); filas de feriado
  descartadas. Etiqueta del reporte: "MERVAL (S&P hasta 16/10/2026, MSCI desde 19/10)". Re-corridas etapa 1 y 6-7:
  weights.csv idéntico; MERVAL +24,9%/año (antes +33,8%, plano desde el 16/10), benchmark +24,2%/año. Tests: 114.
  Descartados: indices-api (usuario) y PyOBD/BYMA Open Data (sin S&P MERVAL, ~2 años). Pendiente menor: en el
  gráfico de riesgo los rótulos de final de línea se pisan cuando dos series terminan cerca (MERVAL 1,98 / benchmark 1,94).
- **Prima AR automática desde Rava:** `config.yaml` AR = `{rava: "RIESGO PAIS", vence_dias: 7}`, sin `valor`. La etapa 1
  baja el CSV del riesgo país y `pipeline.completar_prima_ar` pone el **último valor disponible, aunque sea
  intradiario** (decisión del usuario) en la config **antes** de que la etapa 0 la registre (por eso, con etapa 1 en la
  llamada, la 0 corre después de la 1). Sin etapa 1 (`--from 3`, `--only 7`) usa la que registró la corrida. Valor
  manual en config gana; dato > 7 días → prima vacía → la etapa 3 corta. Ya no hay que cargar el EMBI a mano.
  El 11/11 quedó valuado con 0,0853 (registrado). Tests: 115.
- 4a: GLOB reentrenado IC 0,117 → 0,059 (< 0,10 → conf 0); VIST y SHEL también < 0,10. 7/10 con conf > 0.
- vs 09/10: entra VIST (prima AR + código de valuación, mitad y mitad), sale ACN (código de valuación = PR #3), BP +1,0 pp
  y SUZB3 −1,2 pp (mercado); rotación 8,9%. Los 2 WARNING de prima AR 0,0588 del log salen de la atribución (reproduce la
  config del 09/10): esperados.

**2026-11-11 — auditoría (ponytail-audit) y arreglos 1-4:** (a) run.json conserva config, hash, commits,
universo y corrida anterior salvo que la llamada corra la etapa 5 o 6 (las que arman weights.csv); otra
(ej. `--only 7`) avisa y la suma a `reejecuciones`; la etapa 7 usa la config registrada (`config_de_corrida`).
(b) Atribución: en `--fast` no copia el pronóstico de la corrida anterior; los topes de cada escenario son los
de su config × factor^vueltas (antes eran los de hoy para todos y un cambio de `tope_activo`/`tope_sector`
caía entero en "mercado"). (c) Descargas: un reintento de lo que falla (`data.PAUSA_REINTENTO` = 10 s).
Verificado: `--only 7` sobre una copia de `2026-10-09-sin-histeresis` reproduce su cambios.csv exacto.
Después, 5-7: `registro()` → dict `FUNCIONES` sin la rama muerta "etapa no implementada"; `_en_usd` (4a) usa
`fx.a_usd` (no rellena hacia atrás; con la caché real MBG.DE y SUZB3.SA quedan idénticos); `call "%GF_PYTHON%"`
con comillas en `corrida_semanal.bat`. Tests: 110 passed.

1. **Hecho y pusheado (main):** BK → subyacente BNY (cambio de ticker en NYSE 21/05/2026; CEDEAR sigue `BK`
   según la última tabla disponible, no confirmado en el listado oficial de BYMA); limitaciones del reporte leídas
   de `## Limitaciones conocidas` del README (única fuente; `build_report.limitaciones`); **histéresis**
   (`cartera.n_posiciones/entrada_*/permanencia_*/top_n_*/banda_sin_operacion`, `seleccionar` en etapa 3,
   banda en `construir`), **sección "Cambios respecto de la corrida anterior"** (etapa 7: `cambios.csv`,
   rotación, atribución Shapley en `report/atribucion.py` sólo si cambió config o un submodule);
   `scripts/corrida_semanal.bat` + instrucciones en el README (lo registra el usuario); FUTURE_IMPROVEMENTS
   (payout ≥ 30%, costos de transacción). `screening.top_n_pronostico` y `valuacion.upside_min` ya no existen
   (→ `cartera.top_n_entrada`, `cartera.entrada_upside_min`). Tests: 106 passed.
2. **PR #3 (DDM sólo con dividendo recurrente: pagos en ≥ 2 de los últimos 3 años) — mergeado el 2026-11-11**
   https://github.com/ZANTERAs/cedear-fundamental-analysis/pull/3; integrado en vendor/valuation `pipeline-api`
   c80d49a y monorepo main 0f95298. Efecto sobre el 09/10: sólo CAAP (+21,6% → +55,8%, puesto 12 → 5) y PYPL
   (+11,9% → +29,7%, 17 → 10).
3. **Re-corrida del 09/10 contra el 03/10:** `runs/2026-10-09-sin-histeresis/` (reproduce la oficial: entran VIST y
   EQNR, salen CAAP y SHEL, rotación 13,65%) y la con histéresis, que **ahora está en `runs/2026-10-09/`** y es la
   referencia (se quedan las 10 del 03/10, 0 entradas/salidas, 2 cambios ≥ banda: CAAP 6,08 → 4,66, SUZB3
   6,45 → 7,46; BP, KGC, ACN, TTE y SHEL quedan por la banda; rotación 1,42%; vol 17,7%, dd −22,8%). La oficial
   sin histéresis está en `runs/2026-10-09-oficial/`.
4. **Siguiente:** confirmar si la tarea semanal está registrada en el Programador de tareas (el 11/11 no encontré
   ninguna con nombre corrida/gestion/semanal/pipeline); 4b: probar `powercfg /powerthrottling disable` para python y comparar; próxima corrida semanal (el EMBI ya baja solo). Mejoras pendientes en FUTURE_IMPROVEMENTS.
5. **Más adelante, en este orden:** PRs `pipeline-api` → main en los 5 repos; revisión del monorepo para hacerlo
   público (rutas personales, datos privados en config); walk-forward de punta a punta.

Última corrida completa: `runs/2026-11-11/` (con histéresis y PR #3). Anterior (referencia): `runs/2026-10-09/`
(con histéresis).

### Corrida 2026-10-09 (primera semanal completa, antes de la histéresis)

- `runs/2026-10-09-oficial/` (antes en `runs/2026-10-09/`), 32 min 27 s (4a 25 min entrenando VIST y EQNR, 4b 6 min). Prima AR 0,0588 (EMBI
  2026-10-08 vía Rava Bursátil). Cartera: ADBE/GLOB/MBG 10%, BP 8,35%, SUZB3 7,28%, ACN 6,80%, VIST 6,11%,
  TTE 5,94%, EQNR 5,72%, KGC 5,63%; Panel Líder 20%; liquidez 4,18%; vol 18,2%, dd −23,4%.
- vs 03/10: salen SHEL (mercado: heat 74→62) y CAAP (DDM nuevo: un único pago de USD 0,908 el 2026-08-31 da
  DDM 7,47 y baja la mediana 35,65 → 29,84); entran VIST (mercado, lugar de SHEL) y EQNR (DDM, lugar de CAAP).
  La atribución integrada (`report/atribucion.py`) reproduce el análisis ad hoc de esa sesión.
- PR #2 (DDM trailing 12m) mergeado (b5cf631); `valuate()` con argumentos nombrados + test del CLI de punta a
  punta; AXP en `valuacion.financieras_extra`; test de DDM independiente del día de corrida.

---

## 1. Estado

| Paso | Estado |
|---|---|
| 1. Leer repos + plan | ✅ plan aprobado (ver §4 y §5) |
| 2. core/ + etapa 1 + tests | ✅ |
| 3. Adaptadores etapas 2 y 3 | ✅ (incluye piso de WACC, §3.4) |
| 4. Etapas 5 y 6 (cartera + riesgo en R) | ✅ |
| 5. Etapas 4a y 4b con caché de modelos | ✅ (corrida real 2026-10-03) |
| 6. Reporte, CLI completa, README | ✅ report.pdf + README completo |

Tests: `python -m pytest -q` → **95 passed** (main) (sin red: el socket está bloqueado en `tests/conftest.py`).

Corrida real: `python pipeline.py --from 1 --fast` hace etapas 1-3 (las demás se saltean con warning
"todavía no implementada"). Etapa 1: ~34 s sin caché, ~2 s con caché. Etapas 2+3: ~3 s.

Último resultado real (2026-10-03, prima AR 0,0650): top 20 encabezado por MU, NVDA, AVGO, ADI, NBIS;
pasan la valuación **ABBV, BP, CRM, CVX, TTE** (VIST salió del top 20 de heat).

---

## 2. Repos, ramas y entorno

- Monorepo: `C:\Users\santi\GitHub\gestion-financiera` → `github.com/ZANTERAs/gestion-financiera` (**privado**), rama `main`.
  Commits: `ae69916` paso 2 · `819812a` ratio YPF · `0d33e77` regla CCL 2+ pares · `346c1c9` paso 3 · `2923aae` piso WACC.
- Submodules en `vendor/`, todos en la rama **`pipeline-api`** (pusheada a GitHub):

| vendor/ | repo | HEAD | cambios hechos |
|---|---|---|---|
| heat | ZANTERAs/cedear-portfolio-ai | e8c6ed3 | stdout rewrap movido a `main()` |
| valuation | ZANTERAs/cedear-fundamental-analysis | 05a8e0d | `valuate()` y `auto_wacc()` expuestas |
| forecast_daily | ZANTERAs/daily-return-forecaster | 02118b4 | funciones puras (60baffa); IC y secuencias de test por fold en `wf_metrics` (PR #1) |
| timing_hourly | ZANTERAs/hourly-tendency-autotune | 42077d1 | ninguno todavía |
| risk_r | ZANTERAs/portfolio-panel-lider-r | 28f6e2b | ninguno todavía |

- **Los cambios a los repos se hacen dentro de `vendor/<x>/`** (son clones completos), se commitean
  y pushean a `pipeline-api` desde ahí, y después se commitea el puntero en el monorepo.
- Los clones originales en `C:\Users\santi\GitHub\<repo>` quedaron en `pipeline-api` sin cambios; no se usan.
- `portfolio-panel-lider-r` no era repo git: se hizo `git init` y se creó en GitHub **privado** (rama `main` + `pipeline-api`).
- `cedear_portfolio_ai`: el usuario eligió el **main local** como verdad. `pipeline-api` sale del main local;
  `origin/main` sigue divergido (4/4) y **no se tocó** (no hubo force-push).
- Cuenta GitHub: ZANTERAs (activa en `gh`).
- Python 3.13; se instalaron `pandera 0.33`, `pyarrow 25`, `pytest 9`. Ya estaban torch 2.11, pandas 2.3, yfinance 1.3, ta, plotly, reportlab, sklearn.
- R 4.6.1 **fuera del PATH**: `C:/Program Files/R/R-4.6.1/bin/Rscript.exe` (también en `config.yaml: riesgo.rscript`).
  `jsonlite` y `PerformanceAnalytics` instalados. Ver `vendor/risk_r/CLAUDE.md`: multi-line `Rscript -e` segfaultea
  vía Bash → escribir un `.R` temporal; leer `resultados.rds` requiere `cargar_paquetes()` antes.

---

## 3. Qué hay construido

```
config/config.yaml     umbrales, pesos, topes, perfiles, ttl de caché, pares CCL, piso WACC
config/universe.csv    cedear, underlying, ratio, sector, tipo, pais, ratio_verificado (142 filas: 138 CEDEAR + 4 locales)
core/config.py         Config (frozen): raw, universo, ruta(), hash, hash_decisiones (sin prima_pais ni claves operativas, NO_DECISIONES: cuenta N), underlying(); validar()
core/pruebas_multiples.py  Harvey & Liu (2015): t/p de Sharpe e IC, ajuste sidak/bonferroni/holm/bhy, haircut, umbral de retorno, Sharpe de Lo. Puro, sin I/O
core/schemas.py        pandera: UNIVERSO, OHLCV, PRECIOS_USD, CCL, HEAT, VALUACION
core/data.py           ÚNICO módulo con yfinance. descargar_* (red, caché con TTL) / cargar_* (sólo caché)
core/fx.py             ccl_implicito() y a_usd()
adapters/__init__.py   importar_vendor(carpeta, modulo)
adapters/heat.py       etapa 2
adapters/valuation.py  etapa 3
pipeline.py            CLI (--only/--from/--fast/--fecha/-v), etapas 0-3, run.json
tests/                 conftest (FakeYF, red bloqueada), test_core, test_pipeline, test_adapters
```

### 3.1 Caché y salidas
- Caché (`cache/`, git-ignored): `diario/<T>.parquet`, `horario/<T>.parquet`, `info/<T>.json`,
  `estados/<T>_cashflow.parquet` y `_financials.parquet`, `earnings/<T>.parquet`.
  `info` va en JSON porque es un dict anidado.
- Etapa 1 baja: info de todo el universo, diario 15 años (universo + pares CCL + ^MERV + SPY + ^TNX + 11 ETFs
  sectoriales + `EURUSD=X`/`BRLUSD=X`), estados de los CEDEARs; sin `--fast` también horario 2y y earnings.
- `runs/<fecha>/`: `run.json`, `prices_usd.parquet` (fecha × símbolo BYMA, USD, incluye `MERVAL`),
  `ccl.parquet`, `heat_scores.parquet`, `valuation.parquet`.
- `run.json`: fecha, config, config_hash, hash_decisiones (corridas viejas: calcularlo desde `config`), commits de submodules, `excluidos {ticker: {etapa, motivo}}`.
- `runs/pruebas.csv` (etapa 6, `pipeline.registrar_prueba`): una fila por carpeta (idempotente), relleno inicial con
  las corridas existentes; N = `hash_decisiones` distintos. Es el de la carpeta que contiene la corrida (copia fuera de runs/ → su propio registro).
  **Cada etapa reemplaza sólo sus propias entradas** (`actualizar_run(run_dir, etapa=..., excluidos=...)`),
  y la etapa 2 lee sólo los excluidos de la etapa 1 → re-ejecución idempotente.

### 3.2 Moneda / CCL
- CEDEAR → precio del subyacente; si cotiza en EUR/BRL (`info["currency"]`) se convierte con `<MON>USD=X`.
- Locales y ^MERV → ARS / CCL.
- CCL = mediana de `local × ratio / ADR` de GGAL.BA/GGAL (10), YPFD.BA/YPF (**10**), PAMP.BA/PAM (25).
- Filtro: se descarta el par a más de 20% de la mediana del día; **el día sólo vale con ≥2 pares coincidentes**
  (con 1 par, o 2 que no coinciden, no se puede saber cuál está roto) → si no, NaN y `a_usd` arrastra el último CCL (nunca hacia atrás).
- CCL al 2026-09-30: 1616,95; cubre 3566 fechas desde 2011-10-03.

### 3.3 Etapas 2 y 3
- Etapa 2: Heat Finder sobre **el universo completo** (el momentum es percentil dentro del universo) con
  1 año de cierres; ranking; top N lo toma la etapa 3. Test verifica que coincide con llamar al repo directo.
- Etapa 3: `valuate()` sobre el top 20; `upside = composite/precio − 1`, `p_subvaluada = mean(mc.iv > precio)`;
  pasa si `upside ≥ 0.10` **o** `p_subvaluada ≥ 0.5`. Valores monetarios a USD. Error en un ticker no corta la etapa.
- Si `financialCurrency ≠ currency` → **no pasa** (11 casos: ASML, TSM, SAP, SPOT, JD, PDD, BABA, PBR, VALE, CCJ, GSK):
  el modelo dividiría valores en TWD/EUR/… por un precio USD, y en ADRs por acciones ordinarias.

### 3.4 Piso de WACC (decisión del usuario, opción B con sus reglas)
1. `wacc_usado = max(auto_wacc + prima_pais[pais], wacc_min)`, `wacc_min = 0.07`. **No ajustarlo mirando qué tickers pasan.**
2. Guarda: si `wacc_usado − crecimiento terminal (0.025) < dcf_margen_min (0.03)` el DCF no aplica → se llama
   `valuate()` con cashflow `None` (mismo camino que FCF no disponible: sin DCF ni MC; composite con el resto).
   Con piso 0.07 hoy no puede dispararse (distancia mínima 4,5 pp).
3. `pais` = **país donde opera** (decisión 2026-10-03): VIST y CAAP → AR, GLOB → US; MELI y ARCO sin prima
   con `prima_pendiente = True` (columna nueva en `universe.csv`; el reporte debe mostrarlas si peso > 0).
   `prima_pais: {AR: {valor, fecha, fuente}}`; `primas_vigentes()` levanta ValueError si valor vacío (corta la etapa)
   y avisa si fecha > 30 días. AR = 0,0650 (EMBI cierre 2026-10-02; fuentes entre 650 y 655 pb).
4. `valuation.parquet`: `wacc_auto`, `wacc_usado`, `wacc_ajustado`, `dcf_aplica`.
5. Tests de beta negativa → piso y de guarda del DCF, más prima antes del piso y prima vacía = 0.
- Motivo: el README del repo de valuación ya dice usar `--wacc` cuando la beta no es confiable (negativa).
- Efecto: BP upside +612% → +88%, ABBV +43% → +13%; siguen pasando CRM, VIST, BP, ABBV.

---

## 4. Decisiones tomadas

**Respondidas por el usuario:**
- IC para la regla de 4a: **promedio de los 5 folds del walk-forward** (`wf_ic_mean`).
- Ratios CEDEAR: completados de memoria y **marcados `ratio_verificado = False`** (locales = True, ratio 1).
- 4b: **excluir subyacentes no-US** (BARS_PER_DAY=7 asume sesión US) y registrar el motivo.
- WACC: opción B con las reglas de §3.4.
- 4a (2026-11-11, opción B entre A/B/C): `conf = 0` si el IC < `pm.ic_desde_p(0.05, n_eff)` (IC crítico de una
  prueba simple, n_eff = secuencias de test del WF / 20); reemplaza `ic_min: 0.10`. Sobre el 11/11 quedan con
  señal MBG, SUZB3 y CAAP; las significancias ajustadas (BHY) son informativas (`forecast_20d.ic_p_ajustado`).
- YPF: ratio 10 por split 10:1 de YPFD.BA el 2026-08-03 (verificado con `yf.Ticker("YPFD.BA").splits`; pasa el filtro en 3566/3566 fechas).

**Propuestas en el plan, el usuario no las objetó pero tampoco las confirmó una por una** (confirmar si surge duda):
- Normalización de S: `heat/100`; `val` y `P50·conf` min-max entre candidatos de la corrida (un solo candidato → 0,5).
- `--fast`: sin 4a, renormalizar pesos de S a 0,5/0,5.
- 4b es **informativa** ("entrar ahora / esperar") y no entra en S; corre sobre el top N (sólo subyacentes en EE.UU.).
- Topes 10% activo / 30% sector aplican a todo, incluido el bloque local; config valida
  `bloque_local × 0,35 ≤ tope_activo` (ya implementado en `core/config.validar`).
- Si los topes no dejan asignar todo (pocos CEDEARs) → línea `CASH_USD` sin tope para que sume 1.
- Etapa 6: si vol o drawdown exceden el perfil, topes × `factor_endurecer` (0,8), máx. 3 iteraciones.
- Perfiles (config): conservador 18%/−20%, **moderado 25%/−30%** (default), agresivo 35%/−45%, en USD.
- Prints de los repos vendorizados: capturar con `redirect_stdout` → logger DEBUG, no reescribirlos.
- Peers e histórico P/E-P/S de valuación: fuera del pipeline (el histórico se puede inyectar con un stub con `.history()` e `.income_stmt`).

---

## 5. Plan pendiente por repo (rama `pipeline-api`, sin cambiar lógica de modelos)

**risk_r (paso 4):**
- `R/config.R`: permitir override por variables de entorno `PPL_PRECIOS_CSV`, `PPL_PESOS_CSV`, `PPL_SALIDA_JSON`
  (sin ellas, comportamiento idéntico al actual). Ojo: `02` re-`source`a `config.R`, por eso el override va ahí.
- Nuevo `R/run_pipeline.R`: lee CSVs → arma la misma lista que `precios.rds` → corre `02_portfolio_metrics.R` sin cambios →
  escribe `risk.json` (métricas por activo, cartera y MERVAL + equity). No llama a `01` ni `03` (sin red, sin gráficos).
- Python escribe `weights.csv` y precios **en USD**; ejecuta Rscript; lee `risk.json`. Rf = 0 en el repo (Sharpe crudo).

**forecast_daily (paso 5):**
- Mover `_get_sector_etf(TICKER)` (red al importar, línea 95) adentro de `main()`.
- `build_features(ohlcv, spy, sect, tnx, earn_dates) -> DataFrame` (cuerpo de `load_and_prepare_data` sin descargas).
- `train_and_forecast(df, ticker, sector, sector_etf, model_dir) -> dict` (cuerpo de `main()` sin plot; agrega `wf_ic_mean`).
- `forecast_from_saved(df, ticker, model_dir, max_age_days=28) -> dict | None`; guardar params del MinMaxScaler en la
  metadata (los modelos viejos no los tienen → se reentrenan una vez).
- `import plotly` adentro de `plot()`; `.pt` a `model_dir`. Globals `QUANTILES`/`N_Q` se setean como hoy.
- Costo: 15 años × 100 épocas × (5 WF + 5 seeds) por ticker → 10-40 min/ticker en CPU la primera vez.
- Nota: el CLAUDE.md de hourly dice "no tocar daily-return-forecaster"; este pedido lo supera.

**timing_hourly (paso 5):**
- `compare.py`: `sys.argv` y lookup de sector adentro de `main()`; `build_hourly_features(ohlcv_1h, spy_1h, sect_1h)`;
  `autotune(df_full, ticker, sector, sector_etf, out_dir) -> dict`; `save_best_config(..., out_path)`.
- `predict.py`: carga del JSON al importar (+ `sys.exit`) → `predict_from_config(df_full, cfg) -> dict` que setea los globals.
- Respetar la duplicación deliberada compare/predict (ver su CLAUDE.md). Plotly lazy.
- Adaptador: `best_config.json` < 28 días → predict (1-2 min), si no autotune (7-9 min).

**Etapa 4a:** señal pesa 0 si `wf_ic_mean` < IC crítico al 5% de una prueba simple según su n_eff
(`pronostico.ic_min_alfa`, opción B elegida el 2026-11-11; antes 0.10 fijo); `conf = min(1, IC/0.30)`.

---

## 6. Hallazgos que NO se tocaron (lógica de modelos) — mencionar en el reporte/README

- `compare.py` (hourly): imprime `[skip]` pero no hace `continue` → la ventana 2y se entrena igual con las barras disponibles.
- `auto_wacc`: `float(info.get("beta") or 1.0)` → beta exactamente 0 se toma como 1.
- Heat Finder hace `warnings.filterwarnings("ignore")` global al importarse (silencia warnings del proceso).
- Universo dentro del repo Heat Finder mapea Barrick a `GOLD` (hoy Gold.com Inc.); corregido sólo en nuestro `universe.csv` (`B,B`).
- BK (Bank of NY Mellon): Yahoo devuelve 404 en info y precios → excluido en etapa 1 con motivo; país cargado a mano (US).

## 7. Pendientes / preguntas abiertas

- Paso 4: el usuario pidió esperar su OK después de ver la tabla de la etapa 3 con prima AR (2026-10-03).
- **PR #1 en cedear-fundamental-analysis** (`fix/ddm-wacc-composite` → main): DDM con Ke despejado del WACC + guarda
  Ke−g<3pp; composite sin None/0/negativos/NaN. Al aprobarse: merge a main, merge main → `pipeline-api`
  (conflicto conocido en `analyze()`: quedarse con la llamada a `valuate()` y aplicar el fix dentro de `valuate()`),
  push, actualizar puntero del submodule, re-correr etapa 3.
- Etapa 3 (adaptador): `g_usado = min(crecimiento, wacc_usado − crecimiento_margen 0.02)`; `estados_max_meses: 16`.
  BIOX (estados jun-2025, 15 meses) NO queda excluido; el usuario confirmó dejar 16.
- `n_modelos < 2` → no pasa ("composite con un solo modelo"). `prima_pendiente = True` para todo pais ∉ {AR, US}.
- Composite del adaptador = **mediana** de modelos válidos (`composite_mediana`, usada para upside) + `composite_media`.
- `pais_constitucion` agregada (domicilio Yahoo; VIST MX, CAAP LU, GLOB LU). Propuesta de `pais` operativo para todo el
  universo enviada al usuario, **sin aplicar** hasta su revisión; al aplicar, recalcular `prima_pendiente`.
- PR #1: el usuario no puede auto-aprobar desde ZANTERAs (es el autor); se le sugirió aprobar desde ZANTERA o comentar.
- PR #1 aprobado y mergeado (main c110203 → pipeline-api b986b96); submodule actualizado.
- pais operativo aplicado (ACN/MDT/TEAM/SHOP→US, PDD→CN, RIO→AU); prima 0 explícita para desarrollados
  (US CA GB IE DE FR NL CH AU JP SE NO); prima_pendiente = 15 tickers (BR 8, CN 3, TW, ZA, UY 2).
- Etapa 5: S = heat/100 y minmax(upside) renormalizados 0,5/0,5 (sin 4a). Topes duros 10%/30% (sector incluye
  bloque local). Lo recortado → fila LIQUIDEZ con motivo, **sin redistribuir**. run.json: `liquidez {peso, motivo}`.
  Corrida 2026-10-03: BP/CVX/TTE 8% c/u (Energía al 30% con PAMP), CRM 10%, local 20%, LIQUIDEZ 46%.
- 2026-10-03 (decisión): filtro etapa 3 = sólo `upside_mediana ≥ 0.10` (P ya no es vía). Etapas 2-3 sobre todo el
  universo; prioridad = 0,5·heat/100 + 0,5·clip(upside,0,1)·P (P NaN → 0); top 10 (`screening.top_n_pronostico`; desde el 2026-10-09, histéresis con `cartera.*`)
  → run.json `top_pronostico`, que es lo que entra a 4a/4b **y a la cartera** (supuesto mío, confirmar).
  Corrida: 23/137 aprueban; LIQUIDEZ 2%.
- Etapa 6: `adapters/risk_r.py` escribe runs/<f>/riesgo/{precios,pesos}.csv (USD, ventana anios_backtest, LIQUIDEZ = precio
  constante 1), corre `R/run_pipeline.R` con `PPL_DIR` (submodule risk_r pipeline-api 605a30a; una sola variable en vez de
  las 3 del plan). Loop: si vol > vol_max o dd < drawdown_max → topes × 0,8, hasta max_iteraciones vueltas (1 + 3).
  **El endurecimiento sólo afecta al bloque CEDEAR** (el local queda fijo; si no, GGAL 7% rompe el tope 6,4% en la 2ª vuelta).
  Corrida 2026-10-03: vuelta 0 dentro del perfil moderado (vol 18,1%, dd −23,3%); MERVAL USD +35%/año.
- 2026-10-03 (decisiones): top 10 en cartera confirmado. Sector = Yahoo `info["sector"]` en `fundamentals.parquet`
  (etapa 1); `universe.csv` ahora tiene `region` (LatAm/Europa) en vez de `sector`. Primas Damodaran (BR ZA CN TW UY,
  vence 365 d) + AR (30 d) → prima_pendiente = 0 tickers; regla dura etapa 5: pendiente → peso 0. P sin MC = 0,5 +
  `p_imputada`. Etapa 6: rf 4,5% (`PPL_RF_ANUAL`), benchmark 20% MERVAL + 80% SPY (`BENCHMARK`, rebalanceo diario),
  MERVAL informativo, correlación sin series constantes. weights.csv con columna `alerta` (upside > 100% y peso > 0).
  Corrida: top 10 ADBE GLOB MBG BP BBAS3 CAAP ACN SUZB3 SHEL TTE; liquidez 0,9%; cartera +4,0%/año vs benchmark +26,9%.
  **Siguiente: paso 5 (4a/4b), esperar OK.** Yahoo pone PAMP en Industrials (avisado al usuario).
- Paso 5 (2026-10-03): sector_override (PAMP → Utilities); LIQUIDEZ rinde rf; benchmark mensual en R; README "Cómo leer
  el backtest" + FUTURE_IMPROVEMENTS.md (walk-forward). forecast_daily 60baffa (build_features / train_and_forecast /
  forecast_from_saved, scaler en metadata) y timing_hourly aa3a8ba (build_hourly_features / autotune / predict_from_config).
  Adaptadores con ProcessPool (`pronostico.procesos`), modelos en cache/modelos/. 4a usa subyacente en USD (FX).
  S = 0,35 heat + 0,35 val + 0,30 clip(P50/0,10)·conf; S ≤ 0 → peso 0; entrada_escalonada si score_4b ≥ 0,5 y P50_1sem < 0.
  El reporte (paso 6) debe: mostrar liquidez y motivo, alertas upside > 100%, entrada_escalonada, prima_pendiente con
  peso, y la advertencia del backtest (riesgo de posiciones actuales, sesgo de selección en contra).
- Corrida real paso 5 (2026-10-03, 14 núcleos, sin GPU): 4a desde cero 1h49m (10 tickers, 4 procesos × 3 hilos, ~40 min
  c/u); el proceso de fondo murió por el límite de 2 h en 4b; reanudado con `--from 4a`: 4a reusada 11 s, 4b 13,5 min,
  5+6 5 s. Total de pared ~2h14m. Con modelos < 4 semanas, una corrida completa debería tardar minutos.
  Resultado: liquidez 2,6%; entrada_escalonada en GLOB, BP, CAAP; SHEL IC < 0 → conf 0. Coverage WF de P10–P90 bajo
  (ADBE 59%, ACN 56%, GLOB 59% vs 80% ideal): bandas angostas — mencionado al usuario.
- Paso 6 (2026-10-03): GLOB/MBG IC 0.117 = casualidad (0.116996 vs 0.117292, folds distintos). 4a escalonada:
  `planificar()` + `max_reentrenos_por_corrida: 3` (sin modelo primero, después vencidos más viejos; el resto usa el
  anterior con `vencido=True`). report/build_report.py (reportlab + matplotlib, paleta de la skill dataviz validada):
  10 páginas; etapa 7 registrada; run.json guarda `modo` y `reporte`. `--fast` completo: 9 s con caché.
  OJO: --fast y una corrida completa del mismo día comparten runs/<fecha>/ (se restauró con --from 5).
- Ajustes post-reporte (2026-10-03): runs/<fecha>-fast/ para --fast. Financieras (sector Financial Services): sin DCF ni
  EV/EBITDA (nota_modelos) → BBAS3 y PYPL dejan de aprobar (avisado: la regla alcanza a V/MA/PYPL/COIN; opción de
  restringir por industry). BBAS3: todo en BRL (sin mezcla de monedas); DCF absurdo por flujo operativo bancario;
  DDM bajo porque Yahoo dividendRate 0,14 vs trailing 0,645 BRL. KGC entra al top 10 (4a 24 min, 4b 5,5 min).
  Reporte v2: resumen ejecutivo, cartera por peso, grupos corr > 0,7, P(sub) >99%, exclusiones resumidas + anexo.
- 2026-10-07 (pendiente del usuario): (1) regla de financieras por industria de Yahoo — propuesta: Banks - Diversified,
  Banks - Regional, Capital Markets, Insurance - *; NO Credit Services (V, MA, PYPL, AXP?) ni COIN; BX (Asset Mgmt)
  fuera; esperar confirmación de AXP/BX. (2) PR #2 valuación `fix/ddm-dividendo-trailing` (trailing 12m; ADR con
  moneda de estados distinta → sin DDM): NO mergear hasta revisión; avisado que el trailing de Yahoo tiene errores
  (BP/SHEL/BHP por acción ordinaria, HD/NVDA medio año, HON/CAAP extraordinarios). Después: corrida semanal (el
  usuario carga el EMBI antes), sección de cambios vs corrida anterior, .bat/.ps1 para el Programador de tareas,
  CONTEXTO → CLAUDE.md; más adelante PRs pipeline-api → main (5 repos), revisión para hacerlo público, walk-forward.
  (Detalle completo en §0.)
- Trampa del entorno: en heredocs de Bash `\\` llega como `\` a Python → usar Write/Edit para código con backslashes.
- Reporte (paso 6): listar tickers con `prima_pendiente` y peso > 0.
- Al cerrar cada paso: correr `pytest` y mostrar el resultado; commitear y pushear submodules + monorepo (con `Co-Authored-By`).

---

## 8. Prompt original (textual)

```
# Rol
Sos un ingeniero de datos senior con experiencia en finanzas cuantitativas, Python y R. Trabajás de forma incremental, con tests, y preguntás antes de cambiar la lógica de un modelo.

# Contexto
Tengo 5 repos propios que hoy funcionan como scripts sueltos:

1. CEDEAR Heat Finder (github.com/ZANTERAs/<repo-heat-finder>): heat score 0–100 de ~140 CEDEARs con 5 factores (valuación 30, analistas 25, earnings 20, momentum 15, técnico 10). Hoy termina en un PDF y un JSON.
2. cedear-fundamental-analysis (github.com/ZANTERAs/cedear-fundamental-analysis): valor intrínseco por DCF, Graham, EV/EBITDA, DDM, composite, Monte Carlo DCF, peers e histórico P/E-P/S. CLI con flags.
3. daily-return-forecaster (github.com/ZANTERAs/daily-return-forecaster): BiLSTM + atención, retorno a 20 ruedas con banda P10/P50/P90, walk-forward de 5 folds, ensemble de 5 seeds. El ticker está hardcodeado en main.py.
4. hourly-tendency-autotune (github.com/ZANTERAs/hourly-tendency-autotune): LSTM horario, retorno a ~1 semana, sweep de 4 ventanas que guarda outputs/<TICKER>_best_config.json; predict.py lo reusa.
5. portfolio-panel-lider-r (github.com/ZANTERAs/portfolio-panel-lider-r): en R, métricas de riesgo (vol, Sharpe, max drawdown, VaR 95%) y backtest vs Merval de una cartera fija GGAL/PAMP/TXAR/LOMA 35/30/20/15.

Todos usan yfinance.

# Objetivo
Crear un monorepo `gestion-financiera` que orqueste los 5 repos como módulos de un pipeline de gestión de cartera:

0 Config → 1 Ingesta (única etapa con red, caché parquet, CCL) → 2 Screening (Heat Finder, top 20) → 3 Valuación (filtro upside ≥ 10% o P(subvaluada) ≥ 0,5) → 4a Pronóstico 20d (señal pesa 0 si IC < 0,10) → 4b Timing 1 semana (solo activos con peso > 0) → 5 Construcción de cartera → 6 Riesgo y backtest en R (si vol o drawdown exceden el perfil, volver a 5 con topes más duros, máx. 3 iteraciones) → 7 Reporte.

# Estructura
gestion-financiera/
  config/config.yaml        # umbrales, pesos, topes, perfil de riesgo, frecuencia
  config/universe.csv       # cedear, underlying, ratio, sector, tipo (cedear|local)
  core/data.py              # descarga y caché; único módulo que llama a yfinance
  core/fx.py                # CCL implícito = precio local × ratio / ADR, mediana GGAL-YPF-PAMP
  core/schemas.py           # validación de cada tabla (pandera)
  adapters/heat.py, valuation.py, forecast_daily.py, timing_hourly.py, risk_r.py
  portfolio/build.py
  report/build_report.py
  pipeline.py               # CLI
  vendor/                   # los 5 repos como git submodules
  tests/
  runs/<fecha>/             # salidas de cada corrida (git-ignored)

# Contratos
- Cada adaptador: run(tickers: list[str], cfg: Config) -> pd.DataFrame, con columnas ticker y as_of.
- Modelos de valuación y pronóstico usan el `underlying`; todo valor monetario en USD.
- Salidas: heat_scores.parquet, valuation.parquet, forecast_20d.parquet, timing.parquet, weights.csv, risk.json, report.pdf, run.json.
- Score combinado: S = 0,35·heat + 0,35·val + 0,30·(P50 · conf), cada componente normalizado a 0–1, conf = min(1, IC/0,30). Pesos proporcionales a S, tope 10% por activo y 30% por sector, más un bloque local Panel Líder 35/30/20/15 cuyo peso total sale de config.
- Python ↔ R por archivos: Python escribe weights.csv y precios, ejecuta Rscript y lee risk.json. R no accede a la red.

# Cambios en los repos
Mínimos y en una rama `pipeline-api` de cada submodule: separar cálculo de PDF/gráficos, exponer funciones puras, parametrizar el ticker, leer datos inyectados en vez de llamar a yfinance, apagar Plotly en modo batch, reusar modelos y best_config.json con menos de 4 semanas. No cambies la lógica de ningún modelo; si algo no se puede envolver sin tocarla, frená y preguntame.

# Reglas
- Cada etapa es idempotente y re-ejecutable: `pipeline.py --only 3`, `--from 5`, `--fast` (saltea 4a/4b).
- run.json guarda config, hash de config, commit de cada submodule y tickers excluidos con motivo.
- Logging con niveles; nada de prints sueltos.
- Type hints y docstrings en español.
- Tests con pytest y datos sintéticos (fixtures), sin red.
- El informe rotula el backtest como ilustrativo (la cartera se elige con datos de hoy) e incluye el disclaimer de que no es asesoramiento.

# Orden de trabajo
1. Leé los 5 repos y devolveme un plan: qué función vas a exponer de cada uno, con su firma, y qué archivos tocás. Esperá mi OK.
2. core/ + etapa 1 + tests.
3. Adaptadores de etapas 2 y 3.
4. Etapas 5 y 6 (incluye el puente con R).
5. Etapas 4a y 4b con caché de modelos.
6. Reporte, CLI completa y README.
Al cerrar cada paso, corré los tests y mostrame el resultado.

# Criterios de aceptación
- `python pipeline.py --fast` corre de punta a punta en menos de 10 minutos.
- weights.csv suma 1 (±1e-6) y ningún activo supera su tope.
- risk.json trae métricas por activo, de la cartera y del Merval.
- `pytest` pasa sin conexión a internet.
- README con instalación (Python y R), uso y diagrama del pipeline.
```
