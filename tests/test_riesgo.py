import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import entrenar
import riesgo as r


@pytest.fixture
def crudo():
    """Datos SIMULADOS con el esquema de UCI; solo sirven para probar el código."""
    g, n = np.random.default_rng(0), 2000
    d = {"ID": np.arange(n), "LIMIT_BAL": g.integers(1, 80, n) * 10000,
         "SEX": g.integers(1, 3, n), "EDUCATION": g.integers(1, 5, n),
         "MARRIAGE": g.integers(1, 4, n), "AGE": g.integers(21, 75, n)}
    for c in ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]:
        d[c] = g.integers(-2, 5, n)
    for c in r.FACTURAS:
        d[c] = g.integers(-5000, 200000, n)
    for c in r.PAGOS:
        d[c] = g.integers(0, 50000, n)
    p = 1 / (1 + np.exp(2 - 0.7 * d["PAY_0"]))
    d["default payment next month"] = (g.random(n) < p).astype(int)
    return pd.DataFrame(d)


def test_limpiar_quita_repetidos_y_renombra(crudo):
    doble = pd.concat([crudo, crudo.head(3).assign(ID=[9001, 9002, 9003])])
    df = r.limpiar(doble)
    assert len(df) == len(crudo)
    assert "PAY_1" in df and "ID" not in df


def test_atributos_sensibles_no_son_predictoras():
    assert not set(r.SENSIBLES) & set(r.PREDICTORAS)


def test_ece_distingue_calibracion():
    g = np.random.default_rng(1)
    p = g.random(50000)
    y = (g.random(50000) < p).astype(int)
    assert r.ece(y, p) < 0.02
    assert r.ece(y, p / 2) > 0.2


def test_tasas_por_grupo():
    y, p = [0, 0, 1, 1, 0, 1], [.9, .1, .9, .1, .1, .9]
    t = r.tabla_grupos(y, p, ["a"] * 4 + ["b"] * 2, 0.5).set_index("Grupo")
    assert t.loc["a", "Buenos pagadores rechazados"] == .5
    assert t.loc["a", "Impagos no detectados"] == .5
    assert t.loc["b", "Impagos no detectados"] == 0


def test_flujo_completo(crudo, tmp_path):
    res = entrenar.ejecutar(r.limpiar(crudo), tmp_path)
    assert set(res["modelos"]) == {r.LOGISTICA, r.ARBOLES}
    assert res["modelos"][r.LOGISTICA]["AUC"]["valor"] > .6
    assert len(pd.read_csv(tmp_path / "predicciones.csv")) == res["prueba"]
