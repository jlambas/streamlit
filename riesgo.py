"""Datos, modelos y métricas del estudio de probabilidad de impago (académico)."""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
ZIP = Path(__file__).parent / "data" / "uci_350.zip"
SEMILLA = 42
OBJETIVO = "impago"
# Se reservan para auditar el modelo: nunca entran como variables predictoras.
SENSIBLES = ["SEX", "AGE", "EDUCATION", "MARRIAGE"]
ESTADOS = ["PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
FACTURAS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAGOS = [f"PAY_AMT{i}" for i in range(1, 7)]
PREDICTORAS = ["LIMIT_BAL", *ESTADOS, *FACTURAS, *PAGOS]
LOGISTICA, ARBOLES = "Regresión logística", "Árboles (boosting)"


def descargar(destino: Path = ZIP) -> Path:
    if not destino.exists():
        destino.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=90) as r:
            contenido = r.read()
        destino.write_bytes(contenido)
    return destino


def cargar(ruta: Path = ZIP) -> pd.DataFrame:
    with zipfile.ZipFile(ruta) as z:
        nombre = next(n for n in z.namelist() if n.lower().endswith(".xls"))
        crudo = pd.read_excel(io.BytesIO(z.read(nombre)), header=1, engine="calamine")
    return limpiar(crudo)


def limpiar(crudo: pd.DataFrame) -> pd.DataFrame:
    """Normaliza nombres y elimina filas repetidas (sin contar el identificador)."""
    df = crudo.rename(columns={"PAY_0": "PAY_1", "default payment next month": OBJETIVO})
    df = df.drop(columns="ID", errors="ignore").drop_duplicates().reset_index(drop=True)
    faltan = set([*PREDICTORAS, *SENSIBLES, OBJETIVO]) - set(df.columns)
    if faltan:
        raise ValueError(f"Faltan columnas: {sorted(faltan)}")
    if df.isna().any().any():
        raise ValueError("Hay valores vacíos no previstos")
    return df


def dividir(df: pd.DataFrame, semilla: int = SEMILLA):
    return train_test_split(df, test_size=0.3, stratify=df[OBJETIVO], random_state=semilla)


def _para_logistica(X: pd.DataFrame) -> pd.DataFrame:
    """Los estados <= 0 (al día) y los meses de retraso se separan; importes en log."""
    X = X.copy()
    for c in ESTADOS:
        X[f"{c}_retraso"] = (X[c] > 0).astype(float)
        X[c] = X[c].clip(lower=0).astype(float)
    for c in ["LIMIT_BAL", *FACTURAS, *PAGOS]:
        X[c] = np.sign(X[c]) * np.log1p(X[c].abs())
    return X


def modelos() -> dict:
    return {
        LOGISTICA: make_pipeline(
            FunctionTransformer(_para_logistica), StandardScaler(),
            LogisticRegression(max_iter=2000)),
        ARBOLES: HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=200, max_leaf_nodes=15,
            min_samples_leaf=50, random_state=SEMILLA),
    }


def tabla_calibracion(y, p, tramos: int = 10) -> pd.DataFrame:
    """Compara probabilidad media e impago observado en tramos de igual tamaño."""
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    d["tramo"] = pd.qcut(d["p"].rank(method="first"), tramos, labels=False)
    t = d.groupby("tramo").agg(previsto=("p", "mean"), observado=("y", "mean"), n=("y", "size"))
    return t.reset_index()


def ece(y, p, tramos: int = 10) -> float:
    """Error de calibración esperado: distancia media ponderada entre previsto y observado."""
    t = tabla_calibracion(y, p, tramos)
    return float(((t["previsto"] - t["observado"]).abs() * t["n"]).sum() / t["n"].sum())


def metricas(y, p) -> dict:
    return {"AUC": roc_auc_score(y, p), "Brier": brier_score_loss(y, p),
            "Log-loss": log_loss(y, p), "ECE": ece(y, p)}


def grupos(df: pd.DataFrame) -> dict[str, pd.Series]:
    return {
        "Sexo": df["SEX"].map({1: "Hombres", 2: "Mujeres"}),
        "Edad": pd.cut(df["AGE"], [0, 29, 39, 49, 200],
                       labels=["29 o menos", "30 a 39", "40 a 49", "50 o más"]).astype(str),
    }


def tabla_grupos(y, p, grupo, umbral: float) -> pd.DataFrame:
    """Errores y calibración por grupo. 'Rechazo' = probabilidad >= umbral."""
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p), "grupo": np.asarray(grupo)})
    d["rechazo"] = d["p"] >= umbral
    filas = []
    for g, s in d.groupby("grupo"):
        paga, impaga = s[s.y == 0], s[s.y == 1]
        error = np.sqrt(s.y.mean() * (1 - s.y.mean()) / len(s))
        filas.append({
            "Grupo": g, "Clientes": len(s),
            "Previsto": s.p.mean(), "Observado": s.y.mean(),
            "Observado mín.": s.y.mean() - 1.96 * error,
            "Observado máx.": s.y.mean() + 1.96 * error,
            "Tasa de rechazo": s.rechazo.mean(),
            "Buenos pagadores rechazados": paga.rechazo.mean(),
            "Impagos no detectados": 1 - impaga.rechazo.mean(),
            "AUC": roc_auc_score(s.y, s.p),
        })
    return pd.DataFrame(filas)
