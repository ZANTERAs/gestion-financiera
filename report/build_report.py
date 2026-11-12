"""Etapa 7: reporte PDF de la corrida (resumen, cartera, detalle por ticker, riesgo, exclusiones)."""
from __future__ import annotations

import io
import json
import logging
import re
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_LEFT  # noqa: E402
from reportlab.lib.pagesizes import A4, landscape  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, LongTable, PageBreak, Paragraph,  # noqa: E402
                                SimpleDocTemplate, Spacer, Table, TableStyle)

from adapters.forecast_daily import SIGNIFICANCIA  # noqa: E402
from core import schemas  # noqa: E402
from core.config import Config  # noqa: E402

log = logging.getLogger(__name__)

# Paleta de referencia (skill dataviz), modo claro: es un documento impreso.
SERIE = {"Cartera": "#2a78d6", "Benchmark": "#eb6834", "MERVAL": "#1baf7a"}   # slots 1–3, validados all-pairs
ETIQUETA_MERVAL = "MERVAL (S&P hasta 16/10/2026, MSCI desde 19/10)"
SECUENCIAL = "#2a78d6"
DIVERGENTE = ["#184f95", "#f0efec", "#e34948"]                               # azul ↔ gris ↔ rojo
TINTA, TINTA_2, GRILLA, SUPERFICIE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

ENTRADA_ESCALONADA = "50% del peso objetivo ahora y el 50% restante a la semana siguiente"
ADVERTENCIA_BACKTEST = (
    "El backtest mide el <b>riesgo histórico de las posiciones actuales</b> (volatilidad, drawdown, VaR, "
    "correlaciones), <b>no el desempeño de la estrategia</b>: la cartera se eligió con datos de hoy y se aplica "
    "hacia atrás. En un filtro de valor el sesgo de selección va en contra (se elige lo que bajó), así que la "
    "comparación de retornos contra el benchmark no anticipa nada sobre lo que viene.")
DISCLAIMER = (
    "Proyecto educativo. <b>No es una recomendación de inversión</b> ni asesoramiento financiero. Los datos "
    "provienen de Yahoo Finance y pueden estar demorados, incompletos o ser incorrectos; los modelos pueden "
    "equivocarse. Hacé tu propio análisis antes de invertir.")
def limitaciones(raiz: Path) -> list[str]:
    """Bullets de "## Limitaciones conocidas" del README en markup de reportlab: el README es la única fuente."""
    readme = raiz / "README.md"
    texto = readme.read_text(encoding="utf-8") if readme.exists() else ""
    if "## Limitaciones conocidas" not in texto:
        return []
    seccion = texto.split("## Limitaciones conocidas", 1)[1].split("\n## ", 1)[0]
    items = re.split(r"^- ", re.sub(r"<!--.*?-->", "", seccion, flags=re.S), flags=re.M)[1:]
    return [re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escape(" ".join(i.split()))).replace("`", "") for i in items]


# ── formato ───────────────────────────────────────────────────────────────────

def pct(x, dec: int = 1, signo: bool = False) -> str:
    if x is None or pd.isna(x):
        return "—"
    s = f"{x * 100:{'+' if signo else ''}.{dec}f}%"
    return s.replace(".", ",").replace("-", "−")


def prob(x) -> str:
    """Probabilidad sin redondear a 100%: ≥ 0,995 se muestra como >99%."""
    if x is None or pd.isna(x):
        return "—"
    return ">99%" if x >= 0.995 else pct(x, 0)


def num(x, dec: int = 2) -> str:
    if x is None or pd.isna(x):
        return "—"
    return f"{x:,.{dec}f}".replace(",", "X").replace(".", ",").replace("X", ".").replace("-", "−")


def es(texto) -> str:
    """Números dentro de un texto libre (motivos) en formato local: coma decimal y signo menos tipográfico."""
    if not isinstance(texto, str):
        return ""
    return re.sub(r"(?<![\w.])-(?=\d)", "−", re.sub(r"(\d)\.(\d)", r"\1,\2", texto))


def _fuentes() -> str:
    """Registra DejaVu Sans (viene con matplotlib) para tener −, ≤, → y tildes."""
    d = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    pdfmetrics.registerFont(TTFont("DejaVu", str(d / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(d / "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold")
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TINTA, "axes.labelcolor": TINTA_2,
                         "xtick.color": TINTA_2, "ytick.color": TINTA_2, "axes.edgecolor": GRILLA,
                         "figure.facecolor": SUPERFICIE, "axes.facecolor": SUPERFICIE})
    return "DejaVu"


# ── gráficos ──────────────────────────────────────────────────────────────────

def _png(fig) -> io.BytesIO:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def _ejes_limpios(ax, eje_valor: str = "x") -> None:
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    ax.grid(axis=eje_valor, color=GRILLA, linewidth=0.6)
    ax.set_axisbelow(True)


def grafico_pesos(w: pd.DataFrame) -> io.BytesIO:
    """Pesos por sector y por bloque: barras horizontales de un solo tono, valor al final de cada barra."""
    activos = w[w.bloque != "liquidez"]
    sector = activos.groupby("sector").peso.sum().sort_values()
    bloque = w.groupby("bloque").peso.sum().rename({"local": "Panel Líder", "cedear": "CEDEARs",
                                                     "liquidez": "Liquidez"}).sort_values()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 2.9), gridspec_kw={"width_ratios": [1.6, 1]})
    for ax, serie, titulo in [(a1, sector, "Peso por sector"), (a2, bloque, "Peso por bloque")]:
        ax.barh(serie.index, serie.values, height=0.6, color=SECUENCIAL, edgecolor=SUPERFICIE, linewidth=2)
        for i, v in enumerate(serie.values):
            ax.text(v + 0.005, i, pct(v), va="center", fontsize=8, color=TINTA)
        ax.set_xlim(0, max(serie.max() * 1.25, 0.05))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: pct(x, 0)))
        ax.set_title(titulo, loc="left", fontsize=10, color=TINTA)
        ax.tick_params(labelsize=8)
        _ejes_limpios(ax)
    a1.axvline(0.30, color=TINTA_2, linewidth=1, linestyle=(0, (3, 3)))
    a1.text(0.30, len(sector) - 0.4, " tope 30%", fontsize=7, color=TINTA_2, va="bottom")
    fig.tight_layout()
    return _png(fig)


def grafico_valor_y_drawdown(eq: pd.DataFrame) -> io.BytesIO:
    """Curva de valor (base 1) y drawdown de cartera, benchmark 20/80 y MERVAL; leyenda + etiqueta al final."""
    dd = eq / eq.cummax() - 1
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    for col, nombre in [("Cartera", "Cartera"), ("Benchmark", "Benchmark 20/80"), ("MERVAL", ETIQUETA_MERVAL)]:
        a1.plot(eq.index, eq[col], color=SERIE[col], linewidth=2, label=nombre)
        a1.annotate(f"{nombre.split(' (')[0]} {num(eq[col].iloc[-1])}", (eq.index[-1], eq[col].iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8, color=TINTA, annotation_clip=False)
        a2.plot(dd.index, dd[col], color=SERIE[col], linewidth=2, label=nombre)
    a1.set_title("Valor histórico de las posiciones actuales (no es desempeño de la estrategia) — base 1, USD",
                 loc="left", fontsize=10, pad=24)
    a2.set_title("Drawdown", loc="left", fontsize=10)
    a2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: pct(x, 0)))
    a1.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, borderaxespad=0.2)
    for ax in (a1, a2):
        ax.tick_params(labelsize=8)
        _ejes_limpios(ax, "y")
    a1.set_xlim(eq.index[0], eq.index[-1])                 # etiquetas finales fuera del área (sin fechas ficticias)
    fig.tight_layout()
    return _png(fig)


def grafico_correlaciones(corr: pd.DataFrame) -> io.BytesIO:
    """Matriz de correlación de retornos diarios: divergente azul–gris–rojo centrada en 0, valor en cada celda."""
    cmap = LinearSegmentedColormap.from_list("div", DIVERGENTE)
    fig, ax = plt.subplots(figsize=(8.2, 6.6))
    im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=7.5)
    ax.set_yticks(range(len(corr)), corr.index, fontsize=7.5)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.values[i, j]
            ax.text(j, i, num(v), ha="center", va="center", fontsize=6,
                    color="white" if abs(v) > 0.6 else TINTA)
    ax.set_xticks(np.arange(len(corr)) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(corr)) - 0.5, minor=True)
    ax.grid(which="minor", color=SUPERFICIE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.ax.tick_params(labelsize=7)
    cb.outline.set_visible(False)
    ax.set_title("Correlación de retornos diarios (3 años, USD)", loc="left", fontsize=10)
    fig.tight_layout()
    return _png(fig)


# ── tablas ────────────────────────────────────────────────────────────────────

class Estilos:
    def __init__(self, fuente: str):
        self.h1 = ParagraphStyle("h1", fontName=f"{fuente}-Bold", fontSize=16, leading=20, spaceAfter=6, textColor=TINTA)
        self.h2 = ParagraphStyle("h2", fontName=f"{fuente}-Bold", fontSize=12, leading=15, spaceBefore=10,
                                 spaceAfter=5, textColor=TINTA)
        self.p = ParagraphStyle("p", fontName=fuente, fontSize=9, leading=12, textColor=TINTA, alignment=TA_LEFT)
        self.chico = ParagraphStyle("chico", parent=self.p, fontSize=7.5, leading=9.5)
        self.celda = ParagraphStyle("celda", parent=self.p, fontSize=7.5, leading=9)
        self.aviso = ParagraphStyle("aviso", parent=self.p, backColor="#f0efec", borderPadding=6,
                                    borderColor=GRILLA, borderWidth=0.5, spaceBefore=4, spaceAfter=8)
        self.fuente = fuente


def tabla(filas: list[list], est: Estilos, anchos=None, larga: bool = False, alinear_der: int = 1):
    """Tabla con encabezado repetido; columnas desde `alinear_der` alineadas a la derecha."""
    datos = [[c if isinstance(c, Paragraph) else Paragraph(str(c), est.celda) for c in f] for f in filas]
    t = (LongTable if larga else Table)(datos, colWidths=anchos, repeatRows=1)
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), est.fuente),
        ("BACKGROUND", (0, 0), (-1, 0), "#f0efec"),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, TINTA_2),
        ("LINEBELOW", (0, 1), (-1, -1), 0.3, GRILLA),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    return t


def _b(texto: str, est: Estilos) -> Paragraph:
    return Paragraph(f"<b>{texto}</b>", est.celda)


# ── secciones ─────────────────────────────────────────────────────────────────

def _cargar(run_dir: Path) -> dict:
    leer = lambda n: pd.read_parquet(run_dir / n) if (run_dir / n).exists() else None
    return {
        "run": json.loads((run_dir / "run.json").read_text(encoding="utf-8")),
        "pesos": pd.read_csv(run_dir / "weights.csv", keep_default_na=False, na_values=[""]),
        "val": schemas.VALUACION.validate(pd.read_parquet(run_dir / "valuation.parquet")),
        "heat": pd.read_parquet(run_dir / "heat_scores.parquet"),
        "fc": leer("forecast_20d.parquet"), "tm": leer("timing.parquet"),
        "ccl": pd.read_parquet(run_dir / "ccl.parquet")["ccl"].dropna(),
        "riesgo": json.loads((run_dir / "risk.json").read_text(encoding="utf-8")),
        "cambios": pd.read_csv(run_dir / "cambios.csv", keep_default_na=False, na_values=[""])
                   if (run_dir / "cambios.csv").exists() else None,
    }


def resumen_ejecutivo(d: dict, est: Estilos) -> list:
    """Cifras clave arriba de todo: posiciones, bloques, perfil de riesgo, alertas y entradas escalonadas."""
    w, r = d["pesos"], d["riesgo"]
    bloque = w.groupby("bloque").peso.sum()
    con_peso = w[(w.bloque != "liquidez") & (w.peso > 0)]
    alertas = int((w.alerta.fillna("").str.contains("revisar") & (w.peso > 0)).sum())
    escalonadas = int((w.entrada_escalonada.astype(str) == "True").sum())
    perfil, m = r["perfil"], r["cartera"]
    dentro = "DENTRO del perfil" if r["dentro_del_perfil"] else "FUERA del perfil"
    celdas = [
        ("Posiciones", f"{len(con_peso)}", f"{int((con_peso.bloque == 'cedear').sum())} CEDEARs + "
                                           f"{int((con_peso.bloque == 'local').sum())} Panel Líder"),
        ("CEDEARs / Panel Líder / liquidez", f"{pct(bloque.get('cedear', 0), 0)} / {pct(bloque.get('local', 0), 0)} / "
                                             f"{pct(bloque.get('liquidez', 0), 1)}", "del total de la cartera"),
        (f"Perfil {perfil['nombre']}", dentro,
         f"vol {pct(m['Volatilidad_anualizada'])} (máx {pct(perfil['vol_max'], 0)}) · "
         f"drawdown {pct(m['Max_drawdown'])} (máx {pct(perfil['drawdown_max'], 0)})"),
        ("Revisar manualmente", f"{alertas}", "upside > 100% con peso"),
        ("Entradas escalonadas", f"{escalonadas}", "50% ahora, 50% en una semana"),
    ]
    grande = ParagraphStyle("grande", parent=est.p, fontName=f"{est.fuente}-Bold", fontSize=14, leading=17)
    fila = [[Paragraph(t, est.chico), Paragraph(v, grande), Paragraph(s, est.chico)] for t, v, s in celdas]
    caja = Table([[Table([[c] for c in f], style=[("LEFTPADDING", (0, 0), (-1, -1), 0)]) for f in fila]],
                 colWidths=[4 * cm, 6.2 * cm, 6.6 * cm, 4 * cm, 4.4 * cm])
    caja.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), "#f0efec"), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                              ("LINEAFTER", (0, 0), (-2, -1), 0.5, SUPERFICIE),
                              ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return [caja, Spacer(1, 6)]


def seccion_resumen(d: dict, cfg: Config, est: Estilos) -> list:
    run, w, val, heat = d["run"], d["pesos"], d["val"], d["heat"]
    universo = int((cfg.universo.tipo == "cedear").sum())
    ced = w[w.bloque == "cedear"]
    embudo = [["Etapa", "Tickers"],
              ["Universo CEDEAR (universe.csv)", universo],
              ["Con datos tras la ingesta → screening (heat)", len(heat)],
              [f"Aprobados en valuación (upside mediana ≥ {pct(cfg['cartera']['entrada_upside_min'], 0)})", int(val.pasa.sum())],
              [f"Cartera con histéresis (máx. {cfg['cartera']['n_posiciones']}) → pronóstico", len(run.get("top_pronostico", []))],
              ["Con peso > 0 en la cartera", int((ced.peso > 0).sum())]]
    primas = [["País", "Prima", "Fecha", "Fuente"]]
    for pais, p in cfg["valuacion"]["prima_pais"].items():
        if p.get("valor"):
            primas.append([pais, pct(p["valor"], 2), str(p.get("fecha", "—")), p.get("fuente", "")])
    desarrollados = [k for k, p in cfg["valuacion"]["prima_pais"].items() if not p.get("valor")]
    ccl = d["ccl"]
    pares = ", ".join(f"{a}/{b}" for a, b, _ in cfg["ingesta"]["ccl_pares"])
    return [
        Paragraph(f"Reporte de cartera — {run['fecha']}", est.h1),
        *resumen_ejecutivo(d, est),
        Paragraph(f"Hash de config <font name='{est.fuente}'>{run['config_hash'][:12]}</font> · perfil de riesgo "
                  f"<b>{cfg['riesgo']['perfil']}</b> · modo <b>{run.get('modo', 'completo')}</b> · valores en USD.", est.p),
        Paragraph("Resumen", est.h2),
        Paragraph(f"<b>CCL implícito:</b> {num(ccl.iloc[-1])} ARS/USD al {ccl.index[-1]:%d/%m/%Y}. Fuente: mediana de "
                  f"precio local × ratio / ADR de {pares} (Yahoo Finance); el día vale sólo con ≥ 2 pares que coinciden "
                  f"dentro de ±20%.", est.p),
        Spacer(1, 6),
        Table([[tabla(embudo, est, [8.5 * cm, 2 * cm]),
                tabla(primas, est, [1.3 * cm, 1.6 * cm, 2.2 * cm, 7.6 * cm])]], colWidths=[11.5 * cm, 13.5 * cm],
              style=[("VALIGN", (0, 0), (-1, -1), "TOP")]),
        Paragraph(f"Prima 0 explícita (mercados desarrollados): {', '.join(desarrollados)}.", est.chico),
    ]


def seccion_cambios(d: dict, cfg: Config, est: Estilos) -> list:
    """Entradas, salidas (con motivo), cambios de peso ≥ banda y rotación contra la corrida anterior."""
    t, run, c = d["cambios"], d["run"], cfg["cartera"]
    titulo = [PageBreak(), Paragraph("Cambios respecto de la corrida anterior", est.h2)]
    if t is None:
        return titulo + [Paragraph("Primera corrida completa: no hay corrida anterior con la que comparar.", est.p)]
    at = run.get("atribucion", {})
    comps = ["mercado", *at.get("factores", [])]
    salen = run.get("seleccion", {}).get("salen", {})
    orden = {"entra": 0, "sale": 1, "cambia": 2}
    mov = t[t.tipo.isin(list(orden))].assign(_o=lambda x: x.tipo.map(orden)).sort_values(["_o", "delta"])
    filas = [["Ticker", "Cambio", "Anterior", "Nuevo", "Δ", "Causa", *[f"{x} (pp)" for x in comps], "Motivo"]]
    for _, r in mov.iterrows():   # los factores se llaman como la config ("valuacion.prima_pais"): r[x], no r.x
        filas.append([_b(r.ticker, est), r.tipo, pct(r.peso_anterior, 2), pct(r.peso, 2), pct(r.delta, 2, signo=True),
                      r.causa, *[num(100 * r[x]) if x in t else "—" for x in comps], es(salen.get(r.ticker, ""))])
    n = mov.tipo.value_counts()
    rotacion = t.delta.abs().sum() / 2
    if at.get("factores"):
        nota = (f"Cambiaron {', '.join(at['factores'])}: el cambio de cada peso se reparte con Shapley rearmando las "
                f"etapas 3 y 5 con los datos de hoy y cada factor en su versión anterior o nueva; "
                f"<b>mercado</b> es el resto (precios y datos de Yahoo de la semana).")
        if not at.get("control", True):
            nota += " El escenario con todo nuevo no reprodujo la cartera exacta: la diferencia quedó en mercado."
    else:
        nota = "Sin cambios de config ni de submodules respecto de la corrida anterior: todo el cambio es <b>mercado</b>."
    if at.get("no_separables"):
        nota += f" Cambios no separables (su efecto queda en mercado): {es('; '.join(at['no_separables']))}."
    anchos = [2 * cm, 1.6 * cm, 1.8 * cm, 1.8 * cm, 1.8 * cm, 3 * cm, *[1.9 * cm] * len(comps)]
    anchos.append(max(26.5 * cm - sum(anchos), 4 * cm))
    return titulo + [
        Paragraph(f"Contra la corrida completa del <b>{at.get('contra', Path(run['corrida_anterior']).name)}</b>: "
                  f"{n.get('entra', 0)} entradas, {n.get('sale', 0)} salidas y {n.get('cambia', 0)} cambios de peso "
                  f"≥ {pct(c['banda_sin_operacion'], 0)} (banda sin operación). <b>Rotación de la semana: "
                  f"{pct(rotacion, 1)}</b> (suma de |Δ peso| / 2, con liquidez y Panel Líder).", est.p),
        Spacer(1, 4),
        tabla(filas, est, anchos) if len(filas) > 1 else Paragraph("Sin movimientos.", est.p),
        Spacer(1, 4),
        Paragraph(f"<b>Histéresis:</b> entra un CEDEAR nuevo con upside ≥ {pct(c['entrada_upside_min'], 0)} y puesto ≤ "
                  f"{c['top_n_entrada']} por prioridad; uno en cartera se queda con upside ≥ "
                  f"{pct(c['permanencia_upside_min'], 0)} y puesto ≤ {c['top_n_permanencia']}; máximo "
                  f"{c['n_posiciones']} posiciones. Si |Δ peso| < {pct(c['banda_sin_operacion'], 0)} queda el peso anterior "
                  f"y la diferencia va a liquidez.", est.chico),
        Paragraph(nota, est.chico),
    ]


def seccion_cartera(d: dict, cfg: Config, est: Estilos) -> list:
    w = d["pesos"]
    liq = w[w.bloque == "liquidez"].iloc[0]
    filas = [["Ticker", "Bloque", "Sector", "S", "Peso", "Motivo", "Alerta", "Entrada escalonada"]]
    orden = {"cedear": 0, "local": 1, "liquidez": 2}
    w = w.assign(_o=w.bloque.map(orden)).sort_values(["_o", "peso"], ascending=[True, False])
    for r in w.itertuples():
        filas.append([_b(r.ticker, est), r.bloque, r.sector if isinstance(r.sector, str) else "",
                      num(r.score, 3), pct(r.peso, 2), es(r.motivo), es(r.alerta),
                      "Sí" if str(r.entrada_escalonada) == "True" else ""])
    pend = cfg.universo.set_index("cedear").prima_pendiente
    con_pend = [t for t in w[(w.bloque == "cedear") & (w.peso > 0)].ticker if pend.get(t, False)]
    escalonados = w[w.entrada_escalonada.astype(str) == "True"].ticker.tolist()
    return [
        PageBreak(), Paragraph("Cartera", est.h2),
        tabla(filas, est, [2.3 * cm, 1.6 * cm, 3.6 * cm, 1.4 * cm, 1.6 * cm, 4.4 * cm, 6.4 * cm, 2.9 * cm]),
        Paragraph("Ordenada por peso: CEDEARs, después el bloque Panel Líder y al final la liquidez.", est.chico),
        Spacer(1, 4),
        Paragraph(f"<b>Liquidez:</b> {pct(liq.peso, 1)} — {es(liq.motivo) or 'sin recortes'} (lo que los topes de "
                  f"{pct(cfg['cartera']['tope_activo'], 0)} por activo y {pct(cfg['cartera']['tope_sector'], 0)} por "
                  f"sector no dejan asignar queda en liquidez, sin redistribuir). Rinde la tasa libre de riesgo en el backtest.", est.p),
        Paragraph(f"<b>Entrada escalonada</b> ({', '.join(escalonados) or 'ninguno'}): {ENTRADA_ESCALONADA}. Se marca "
                  f"cuando el timing a 1 semana tiene score ≥ {num(cfg['pronostico']['timing_score_min'], 1)} y P50 negativo; "
                  f"no cambia el peso objetivo.", est.p),
        Paragraph(f"<b>Revisar manualmente:</b> upside > 100% con peso > 0 (no se excluyen). "
                  f"<b>Prima país pendiente con peso:</b> {', '.join(con_pend) or 'ninguno'}.", est.p),
        Image(grafico_pesos(w), width=23 * cm, height=6.3 * cm),
    ]


def regla_conf(cfg: Config) -> str:
    """La regla de conf de 4a con la que se armó la corrida (las viejas usaban un IC mínimo fijo)."""
    p = cfg["pronostico"]
    corte = (f"0 si el IC no es significativo al {p['ic_min_alfa']:.0%} en una prueba simple (el IC mínimo "
             "depende de cuántas observaciones independientes tiene cada ticker)" if "ic_min_alfa" in p
             else f"0 si IC < {num(p['ic_min'])}")
    return f"conf = min(1, IC / {num(p['ic_completo'])}), y {corte}."


def _si_no(x) -> str:
    return "—" if x is None or pd.isna(x) else ("Sí" if x else "No")


def nota_significancia(fc: pd.DataFrame, cfg: Config) -> str:
    """Cómo leer p ajust. y Signif. de 4a; vacío en corridas anteriores a esas columnas."""
    if "ic_p_ajustado" not in fc.columns:
        return ""
    s = {**SIGNIFICANCIA, **cfg["pronostico"].get("significancia", {})}
    return (f"<b>p ajust.</b>: probabilidad de ver un IC así por azar, corregida porque se pronosticaron "
            f"{int(fc.ic_p.notna().sum())} tickers a la vez ({s['metodo'].upper()}); <b>Signif.</b>: p ajust. ≤ "
            f"{pct(s['alfa'], 0)} e IC positivo (informativo, no cambia conf). ")


def seccion_tickers(d: dict, cfg: Config, est: Estilos) -> list:
    w, val, heat, fc, tm = d["pesos"], d["val"].set_index("ticker"), d["heat"].set_index("ticker"), d["fc"], d["tm"]
    tickers = w[w.bloque == "cedear"].ticker.tolist()
    fc = fc.set_index("ticker") if fc is not None else pd.DataFrame(index=tickers)
    tm = tm.set_index("ticker") if tm is not None else pd.DataFrame(index=tickers)
    v_filas = [["Ticker", "Precio", "DCF", "Graham", "EV/EBITDA", "DDM", "Mediana", "N.º mod.", "Upside",
                "P(subvaluada)", "WACC", "g", "Heat"]]
    p_filas = [["Ticker", "IC (WF)", "p ajust.", "Signif.", "conf", "P50 20d", "Banda 20d y cobertura histórica",
                "Modelo 4a", "Timing 1 sem: score / P50", "Entrada esc."]]
    for t in tickers:
        v = val.loc[t]
        p_sub = prob(v.p_subvaluada) + (" (imputada)" if v.p_imputada else "")
        fin = "financieras" in es(v.get("nota_modelos"))
        na = lambda x: "no aplica" if fin else num(x)
        v_filas.append([_b(t, est), num(v.precio), na(v.dcf), num(v.graham), na(v.ev_ebitda), num(v.ddm),
                        num(v.composite_mediana), v.n_modelos, pct(v.upside, 0, True), p_sub, pct(v.wacc_usado, 1),
                        pct(v.g_usado, 1), num(heat.loc[t, "heat"], 1)])
        if t in fc.index and pd.notna(fc.loc[t].get("p50")):
            f = fc.loc[t]
            q = f"P{int(round(f.q_lo * 100)):02d}–P{int(round(f.q_hi * 100)):02d}"
            banda = f"{q}: {pct(f.p_lo, 1, True)} / {pct(f.p_hi, 1, True)} (cobertura histórica {pct(f.coverage, 0)})"
            modelo = f.get("fuente", "")
            if bool(f.get("vencido", False)):
                modelo = f"<b>{modelo}</b>"
            p_filas.append([_b(t, est), num(f.ic, 3), num(f.get("ic_p_ajustado"), 2), _si_no(f.get("ic_significativo")),
                            num(f.conf, 2),
                            pct(f.p50, 1, True), banda, modelo, _timing(tm, t),
                            "Sí" if str(w.set_index("ticker").at[t, "entrada_escalonada"]) == "True" else ""])
        else:
            motivo = fc.loc[t].get("motivo", "sin pronóstico") if t in fc.index else "sin pronóstico (--fast)"
            p_filas.append([_b(t, est), "—", "—", "—", "0", "—", motivo, "", _timing(tm, t), ""])
    return [
        PageBreak(), Paragraph("Detalle por ticker — valuación (USD por acción)", est.h2),
        tabla(v_filas, est, [1.6 * cm, 1.7 * cm, 1.7 * cm, 1.7 * cm, 1.9 * cm, 1.7 * cm, 1.8 * cm, 1.4 * cm,
                             1.6 * cm, 3 * cm, 1.5 * cm, 1.3 * cm, 1.4 * cm]),
        Paragraph("Upside = mediana de los modelos válidos (valor > 0) / precio − 1; filtro: upside ≥ 10%. "
                  "P(subvaluada) sale del Monte Carlo del DCF; sin Monte Carlo se imputa 0,5 (neutro).", est.chico),
        Paragraph("Detalle por ticker — pronóstico", est.h2),
        tabla(p_filas, est, [1.6 * cm, 1.5 * cm, 1.5 * cm, 1.3 * cm, 1.2 * cm, 1.6 * cm, 8.0 * cm, 3.2 * cm,
                             4.2 * cm, 1.6 * cm]),
        Paragraph("La banda se muestra con su <b>cobertura histórica</b> en el walk-forward (qué fracción de los "
                  "retornos reales cayó adentro), no como la cobertura nominal de sus cuantiles. "
                  f"{regla_conf(cfg)} {nota_significancia(fc, cfg)}"
                  "Timing a 1 semana sólo para subyacentes en EE.UU.", est.chico),
    ]


def _timing(tm: pd.DataFrame, t: str) -> str:
    if t not in tm.index:
        return "—"
    r = tm.loc[t]
    if not r.get("aplica", False):
        return "no aplica (fuera de EE.UU.)"
    return f"{num(r.score_4b, 2)} / {pct(r.p50, 2, True)}"


def texto_significancia(sig: dict) -> str:
    """El umbral de Harvey & Liu en lenguaje simple: cuánto habría que ganar para descartar la suerte."""
    c, alfa = sig["series"]["Cartera"], sig["alfa"]
    if c["p_ajustado"] <= alfa:
        veredicto = f"se distingue de la suerte aun contando las {sig['n_pruebas']} configuraciones probadas"
    elif c["p_simple"] <= alfa:
        veredicto = (f"se distingue de la suerte en una prueba simple, pero no contando las {sig['n_pruebas']} "
                     "configuraciones probadas")
    else:
        veredicto = "con esta historia no se distingue de la suerte"
    otros = "; ".join(f"{escape(nombre)}: Sharpe {num(sig['series'][k]['sharpe_iid'])}, p = {num(sig['series'][k]['p_simple'])}"
                      for k, nombre in [("Benchmark", "benchmark"), ("MERVAL", ETIQUETA_MERVAL)])
    return (f"<b>¿Es suerte?</b> Con la volatilidad de la cartera ({pct(c['vol_anual'])} por año) y "
            f"{sig['anios_umbral']} años de historia, para descartar la suerte con {pct(1 - alfa, 0)} de confianza "
            f"habría que ganarle a la tasa libre de riesgo por <b>{pct(c['umbral_anual'], 0)} por año</b> en "
            f"promedio, y por {pct(c['umbral_anual_n'], 0)} contando que se probaron {sig['n_pruebas']} "
            f"configuraciones del pipeline. La cartera le ganó por {pct(c['exceso_anual'])} (Sharpe "
            f"{num(c['sharpe_iid'])}, p = {num(c['p_simple'])}): {veredicto}. Para comparar, {otros}. "
            "Método: Harvey y Liu (2015), \"Backtesting\".")


def seccion_riesgo(d: dict, est: Estilos) -> list:
    r = d["riesgo"]
    filas = [["", "Retorno anual", "Volatilidad", "Sharpe (rf " + pct(r["rf_anual"], 1) + ")", "Máx. drawdown", "VaR 95% diario"]]
    for nombre, m in [("Cartera", r["cartera"]), ("Benchmark 20% MERVAL + 80% SPY", r["benchmark"]),
                      (ETIQUETA_MERVAL, r["merval"])]:
        filas.append([_b(escape(nombre), est), pct(m["Retorno_anualizado"]), pct(m["Volatilidad_anualizada"]),
                      num(m["Sharpe_anualizado"]), pct(m["Max_drawdown"]), pct(m["VaR_hist_95"], 2)])
    perfil = r["perfil"]
    eq = pd.DataFrame(r["equity"]).assign(fecha=lambda x: pd.to_datetime(x.fecha)).set_index("fecha")
    corr = pd.DataFrame(r["correlaciones"]).set_index("activo")
    its = r.get("iteraciones", [])
    return [
        PageBreak(), Paragraph("Riesgo", est.h2),
        Paragraph(ADVERTENCIA_BACKTEST, est.aviso),
        *([Paragraph(texto_significancia(r["significancia"]), est.p)] if "significancia" in r else []),
        Paragraph(f"Ventana {r['periodo']['desde']} a {r['periodo']['hasta']} ({r['periodo']['ruedas']} ruedas), en USD, "
                  f"rebalanceo mensual de cartera y benchmark. Perfil <b>{perfil['nombre']}</b>: volatilidad ≤ "
                  f"{pct(perfil['vol_max'], 0)}, drawdown ≥ {pct(perfil['drawdown_max'], 0)} → "
                  f"<b>{'dentro del perfil' if r['dentro_del_perfil'] else 'FUERA del perfil'}</b>"
                  f"{f' tras {len(its) - 1} endurecimiento(s) de topes' if len(its) > 1 else ''}.", est.p),
        Spacer(1, 4),
        tabla(filas, est, [6.5 * cm, 3 * cm, 3 * cm, 3 * cm, 3 * cm, 3 * cm]),
        Image(grafico_valor_y_drawdown(eq), width=19.5 * cm, height=10.6 * cm),
        PageBreak(),
        KeepTogether([Image(grafico_correlaciones(corr), width=17 * cm, height=13.7 * cm),
                      Paragraph("<b>Pares con correlación > 0,7:</b> " + ("; ".join(grupos_correlacionados(corr))
                                or "ninguno") + ".", est.p),
                      Paragraph("La liquidez (retorno constante) queda fuera de la matriz: su correlación no está definida.", est.chico)]),
    ]


def grupos_correlacionados(corr: pd.DataFrame, umbral: float = 0.7) -> list[str]:
    """Componentes conexas de los pares con correlación > umbral, con el rango de esos pares.

    Ej.: ["BP–SHEL–TTE: 0,75–0,79"]. Ordenados por la correlación máxima del grupo.
    """
    nombres = list(corr.index)
    pares = [(a, b, corr.at[a, b]) for i, a in enumerate(nombres) for b in nombres[i + 1:] if corr.at[a, b] > umbral]
    grupo = {n: {n} for n in nombres}
    for a, b, _ in pares:
        union = grupo[a] | grupo[b]
        for n in union:
            grupo[n] = union
    salida = []
    for g in {frozenset(x) for x in grupo.values() if len(x) > 1}:
        vals = [v for a, b, v in pares if a in g and b in g]
        miembros = "–".join(n for n in nombres if n in g)
        rango = num(min(vals)) if min(vals) == max(vals) else f"{num(min(vals))}–{num(max(vals))}"
        salida.append((max(vals), f"{miembros}: {rango}"))
    return [t for _, t in sorted(salida, reverse=True)]


ETAPAS = {"1": "1 · ingesta", "2": "2 · screening", "3": "3 · valuación", "4a": "4a · pronóstico", "5": "5 · cartera"}


def motivo_legible(m: str) -> str:
    """Traduce mensajes técnicos (excepciones) a texto legible."""
    if m.startswith("ValueError: sin datos") or m.startswith("sin info"):
        return "sin datos en Yahoo"
    if m.startswith("error: "):
        return "error al calcular (" + m.split(": ", 2)[-1] + ")"
    return es(m)


def categoria(m: str) -> str:
    """Agrupa motivos con números distintos en una categoría (para el resumen)."""
    m = motivo_legible(m)
    for clave, cat in [("upside mediana", "upside (mediana) por debajo del 10%"),
                       ("estados en ", "estados contables en otra moneda que la cotización"),
                       ("estados de ", "estados contables de más de 16 meses"),
                       ("sale de la cartera", "sale de la cartera (no cumple permanencia)"),
                       ("de entrada", "aprobado, fuera del top de entrada por prioridad"),
                       ("sin lugar", "aprobado, sin lugar (posiciones completas)"),
                       ("un solo modelo", "menos de 2 modelos de valuación válidos")]:
        if clave in m:
            return cat
    return m


def seccion_exclusiones(d: dict, est: Estilos) -> list:
    exc = d["run"]["excluidos"]
    resumen = pd.Series({t: (ETAPAS.get(e["etapa"], e["etapa"]), categoria(e["motivo"])) for t, e in exc.items()})
    conteo = resumen.value_counts().sort_index()
    filas = [["Etapa", "Motivo", "Tickers"]] + [[et, mot, n] for (et, mot), n in conteo.items()]
    return [PageBreak(), Paragraph(f"Exclusiones ({len(exc)})", est.h2),
            Paragraph("Tickers que no llegaron a la cartera, agrupados por etapa y motivo. El listado completo, "
                      "ticker por ticker, está en el anexo al final.", est.p),
            Spacer(1, 4), tabla(filas, est, [3.5 * cm, 12 * cm, 2 * cm])]


def seccion_anexo(d: dict, est: Estilos) -> list:
    exc = d["run"]["excluidos"]
    filas = [["Ticker", "Etapa", "Motivo"]]
    for t, e in sorted(exc.items(), key=lambda x: (x[1]["etapa"], x[0])):
        filas.append([_b(t, est), ETAPAS.get(e["etapa"], e["etapa"]), motivo_legible(e["motivo"])])
    return [PageBreak(), Paragraph("Anexo — exclusiones ticker por ticker", est.h2),
            tabla(filas, est, [3 * cm, 3.2 * cm, 18.5 * cm], larga=True)]


def seccion_cierre(raiz: Path, est: Estilos) -> list:
    mejoras = []
    fi = raiz / "FUTURE_IMPROVEMENTS.md"
    if fi.exists():
        mejoras = [l[3:].strip() for l in fi.read_text(encoding="utf-8").splitlines() if l.startswith("## ")]
    return [
        PageBreak(), Paragraph("Limitaciones", est.h2),
        *[Paragraph(f"• {l}", est.p) for l in limitaciones(raiz)],
        Paragraph("Mejoras futuras (FUTURE_IMPROVEMENTS.md)", est.h2),
        *[Paragraph(f"• {m}", est.p) for m in mejoras],
        Paragraph("Aviso", est.h2), Paragraph(DISCLAIMER, est.aviso),
    ]


def construir(run_dir: Path, cfg: Config) -> Path:
    """Arma runs/<fecha>/report.pdf con las salidas de la corrida."""
    est = Estilos(_fuentes())
    d = _cargar(run_dir)
    salida = run_dir / "report.pdf"
    doc = SimpleDocTemplate(str(salida), pagesize=landscape(A4), leftMargin=1.6 * cm, rightMargin=1.6 * cm,
                            topMargin=1.4 * cm, bottomMargin=1.4 * cm,
                            title=f"Reporte de cartera {d['run']['fecha']}", author="gestion-financiera")

    def pie(canvas, doc_):
        canvas.saveState()
        canvas.setFont(est.fuente, 7)
        canvas.setFillColor(colors.HexColor(TINTA_2))
        canvas.drawString(1.6 * cm, 0.8 * cm, f"gestion-financiera · {d['run']['fecha']} · proyecto educativo, "
                                               "no es recomendación de inversión")
        canvas.drawRightString(landscape(A4)[0] - 1.6 * cm, 0.8 * cm, f"página {doc_.page}")
        canvas.restoreState()

    historia = (seccion_resumen(d, cfg, est) + seccion_cambios(d, cfg, est) + seccion_cartera(d, cfg, est)
                + seccion_tickers(d, cfg, est)
                + seccion_riesgo(d, est) + seccion_exclusiones(d, est) + seccion_cierre(cfg.raiz, est)
                + seccion_anexo(d, est))
    doc.build(historia, onFirstPage=pie, onLaterPages=pie)
    log.info("reporte: %s", salida)
    return salida
