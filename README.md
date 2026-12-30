# Probabilidad de impago: calibración, sesgos y limitaciones

Ejercicio académico. **No sirve para decidir créditos reales.**

Entrena una regresión logística y un modelo de árboles con datos públicos, y comprueba si sus
probabilidades se cumplen y si sus errores se reparten por igual según sexo y edad.

## Uso

```bash
pip install -r requirements.txt
streamlit run app.py      # usa los resultados ya guardados en resultados/
python entrenar.py        # descarga los datos y repite el entrenamiento
python robustez.py        # repite el estudio con 10 particiones (después de entrenar.py)
python -m pytest
```

## Datos

Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C55S3H

Son 30.000 clientes de tarjeta de Taiwán (abril a septiembre de 2005). Se eliminan 35 filas repetidas.
`resultados/predicciones.csv` contiene solo el conjunto de prueba, con sexo y tramo de edad.
