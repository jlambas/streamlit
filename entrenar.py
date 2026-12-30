"""Descarga los datos, entrena y guarda en resultados/ lo que usan el informe y la app."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import riesgo as r

SALIDA = Path(__file__).parent / "resultados"


def ejecutar(df: pd.DataFrame, salida: Path = SALIDA) -> dict:
    salida.mkdir(parents=True, exist_ok=True)
    ent, pru = r.dividir(df)
    y = pru[r.OBJETIVO].to_numpy()
    pred = pd.DataFrame({r.OBJETIVO: y, **{k: v.to_numpy() for k, v in r.grupos(pru).items()}})
    resumen = {"clientes": len(df), "entrenamiento": len(ent), "prueba": len(pru),
               "tasa_impago": float(df[r.OBJETIVO].mean()), "modelos": {}}
    # Referencia: asignar a todos la tasa media del entrenamiento.
    base = np.full(len(y), ent[r.OBJETIVO].mean())
    resumen["brier_referencia"] = float(np.mean((base - y) ** 2))
    rng = np.random.default_rng(r.SEMILLA)
    remuestras = [rng.integers(0, len(y), len(y)) for _ in range(500)]
    for nombre, modelo in r.modelos().items():
        modelo.fit(ent[r.PREDICTORAS], ent[r.OBJETIVO])
        p = modelo.predict_proba(pru[r.PREDICTORAS])[:, 1]
        pred[nombre] = p
        m = r.metricas(y, p)
        boot = pd.DataFrame([r.metricas(y[i], p[i]) for i in remuestras])
        resumen["modelos"][nombre] = {
            k: {"valor": float(v), "ic95": [float(q) for q in boot[k].quantile([.025, .975])]}
            for k, v in m.items()}
    pred.round(5).to_csv(salida / "predicciones.csv", index=False)
    (salida / "resumen.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=2) + "\n")
    return resumen


if __name__ == "__main__":
    r.descargar()
    print(json.dumps(ejecutar(r.cargar()), ensure_ascii=False, indent=2))
