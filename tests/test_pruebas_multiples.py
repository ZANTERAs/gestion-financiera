"""Tests de core/pruebas_multiples: reproducen los números del paper (Harvey & Liu, 2015)."""
import math

import numpy as np
import pytest

from core import pruebas_multiples as pm

P_PAPER = [0.005, 0.009, 0.0128, 0.0135, 0.045, 0.06]   # ejemplo de la sección 3


def test_bonferroni_ejemplo_paper():
    np.testing.assert_allclose(pm.ajustar_p(P_PAPER, "bonferroni"), [0.03, 0.054, 0.0768, 0.081, 0.27, 0.36])
    assert (pm.ajustar_p(P_PAPER, "bonferroni") <= 0.05).sum() == 1


def test_holm_ejemplo_paper():
    np.testing.assert_allclose(pm.ajustar_p(P_PAPER, "holm"), [0.03, 0.045, 0.0512, 0.0512, 0.09, 0.09])
    assert (pm.ajustar_p(P_PAPER, "holm") <= 0.05).sum() == 2


def test_bhy_ejemplo_paper():
    """Los cuatro significativos coinciden con el paper (0,0496); los dos últimos salen más altos porque
    se usa Benjamini-Yekutieli estándar (el paper deja p_(M) sin ajustar) y siguen sin ser significativos."""
    adj = pm.ajustar_p(P_PAPER, "bhy")
    np.testing.assert_allclose(adj[:4], [0.0496] * 4, atol=2e-4)
    assert (adj <= 0.05).sum() == 4 and (adj[4:] > 0.05).all()


def test_ajuste_respeta_orden_y_nan():
    p = [0.06, np.nan, 0.005, 0.045]
    adj = pm.ajustar_p(p, "holm")
    assert np.isnan(adj[1])
    np.testing.assert_allclose(adj[[2, 3, 0]], pm.ajustar_p([0.005, 0.045, 0.06], "holm"))


def test_ejemplo_ecuacion_5():
    """T = 240 meses, Sharpe 0,75, N = 200 → p simple 0,0008, p_M 0,15, Sharpe ajustado 0,32."""
    r = pm.haircut_sharpe(0.75, 240, 200, dist="normal")    # este ejemplo del paper usa la normal
    assert r["p_simple"] == pytest.approx(0.0008, abs=1e-4)
    assert r["p_ajustado"] == pytest.approx(0.15, abs=0.01)
    assert r["sharpe_ajustado"] == pytest.approx(0.32, abs=0.01)
    assert r["haircut"] == pytest.approx(0.58, abs=0.02)      # "aproximadamente 60%"


# Tabla 1: (media mensual %, desvío mensual %, t-stat) → T sale de t = SR·√(T/12)
TABLA_1 = {"E/P": (0.43, 3.47, 2.99), "MOM": (1.36, 7.03, 4.70), "BAB": (0.70, 3.09, 7.29)}


def _sr_t(nombre):
    media, desvio, t = TABLA_1[nombre]
    sr = media / desvio * math.sqrt(12)
    return sr, round(12 * (t / sr) ** 2)


@pytest.mark.parametrize("nombre, n, p_m, hsr, hc", [
    ("E/P", 10, 2.85e-2, 0.31, 0.266),
    ("E/P", 50, 1.35e-1, 0.21, 0.500),
    ("E/P", 100, 2.51e-1, 0.16, 0.616),
    ("MOM", 10, 3.20e-5, 0.60, 0.109),
    ("BAB", 50, 3.14e-11, 0.72, 0.079),
])
def test_tabla_1(nombre, n, p_m, hsr, hc):
    sr, T = _sr_t(nombre)
    r = pm.haircut_sharpe(sr, T, n)
    assert r["p_ajustado"] == pytest.approx(p_m, rel=0.05)
    assert r["sharpe_ajustado"] == pytest.approx(hsr, abs=0.01)
    assert r["haircut"] == pytest.approx(hc, abs=0.015)


@pytest.mark.parametrize("obs, vol, simple, bonf", [(120, 0.15, 0.775, 1.488), (240, 0.10, 0.365, 0.702),
                                                     (480, 0.05, 0.129, 0.248)])
def test_tabla_2_umbral(obs, vol, simple, bonf):
    assert 100 * pm.umbral_retorno(vol, obs) == pytest.approx(simple, abs=0.002)
    assert 100 * pm.umbral_retorno(vol, obs, n_pruebas=300) == pytest.approx(bonf, abs=0.003)


def test_sharpe_negativo_sin_haircut():
    r = pm.haircut_sharpe(-0.3, 36, 10)
    assert r["sharpe_ajustado"] == -0.3 and math.isnan(r["haircut"])


def test_una_sola_prueba_no_recorta():
    r = pm.haircut_sharpe(0.8, 120, 1)
    assert r["sharpe_ajustado"] == pytest.approx(0.8) and r["haircut"] == pytest.approx(0.0, abs=1e-9)


def test_haircut_crece_con_n_y_es_no_lineal():
    """Más pruebas → más recorte; y un Sharpe bajo pierde más que uno alto (figura 2 del paper)."""
    hc = [pm.haircut_sharpe(0.5, 240, n)["haircut"] for n in (1, 10, 50, 100)]
    assert hc == sorted(hc)
    assert pm.haircut_sharpe(0.4, 240, 50)["haircut"] > pm.haircut_sharpe(1.0, 240, 50)["haircut"]


def test_conjunto_coincide_con_ajustar_p():
    sharpes = [0.9, 0.7, 0.5, 0.3]
    res = pm.haircut_sharpe_conjunto(sharpes, 120, "holm")
    np.testing.assert_allclose([r["p_ajustado"] for r in res], pm.ajustar_p([r["p_simple"] for r in res], "holm"))
    assert all(r["sharpe_ajustado"] <= r["sharpe"] for r in res)


def test_sharpe_lo_iid_y_autocorrelado():
    rng = np.random.default_rng(0)
    iid = rng.normal(0.0005, 0.01, 5000)
    r = pm.sharpe_lo(iid)
    assert r["sharpe_lo"] == pytest.approx(r["sharpe_iid"], rel=0.1)
    ar = np.empty(5000)                                   # AR(1) con ρ = 0,3: el √252 sobreestima
    ar[0] = 0.0
    e = rng.normal(0.0005, 0.01, 5000)
    for i in range(1, 5000):
        ar[i] = 0.3 * ar[i - 1] + e[i]
    r = pm.sharpe_lo(ar)
    assert r["sharpe_lo"] < 0.85 * r["sharpe_iid"]


def test_ic_significancia_y_vuelta():
    s = pm.significancia_ic(0.25, pm.n_efectivo(1400, 20))       # 70 observaciones independientes
    assert s["t"] == pytest.approx(0.25 * math.sqrt(68 / (1 - 0.0625)))
    assert pm.ic_desde_p(s["p"], s["n_eff"]) == pytest.approx(0.25)


def test_ic_sin_grados_de_libertad():
    assert math.isnan(pm.significancia_ic(0.4, 2)["p"])
