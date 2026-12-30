"""Repite la partición con 10 semillas para ver qué diferencias se mantienen."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

import riesgo as r

UMBRAL = 0.25


def una(semilla: int) -> list[dict]:
    ent, pru = r.dividir(r.cargar(), semilla)
    y, filas = pru[r.OBJETIVO], []
    for nombre, modelo in r.modelos().items():
        modelo.fit(ent[r.PREDICTORAS], ent[r.OBJETIVO])
        p = modelo.predict_proba(pru[r.PREDICTORAS])[:, 1]
        fila = {"semilla": semilla, "modelo": nombre, **r.metricas(y, p)}
        for g in r.grupos(pru).values():
            t = r.tabla_grupos(y, p, g, UMBRAL).set_index("Grupo")
            for k in t.index:
                fila[f"{k}: previsto - observado"] = t.loc[k, "Previsto"] - t.loc[k, "Observado"]
                fila[f"{k}: buenos rechazados"] = t.loc[k, "Buenos pagadores rechazados"]
        fila["Hombres - Mujeres: buenos rechazados"] = (
            fila["Hombres: buenos rechazados"] - fila["Mujeres: buenos rechazados"])
        filas.append(fila)
    return filas


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as ex:
        d = pd.DataFrame([f for fs in ex.map(una, range(10)) for f in fs])
    t = d.drop(columns="semilla").melt("modelo", var_name="medida")
    t = t.groupby(["modelo", "medida"])["value"].agg(["mean", "min", "max"]).round(4).reset_index()
    t.to_csv(Path(__file__).parent / "resultados" / "robustez.csv", index=False)
    print(t.to_string())
