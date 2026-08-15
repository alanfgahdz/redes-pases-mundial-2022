# Análisis temporal de redes de pases — Mundial FIFA 2022

Proyecto final de la asignatura **Análisis de Redes Complejas** de la Maestría en Inteligencia Artificial.

## Autores

- Carlos Cosa del Valle
- Alan Fernando Gauna Hernández

## Descripción

Este repositorio implementa un pipeline reproducible para estudiar las redes de pases del Mundial FIFA 2022 mediante:

- grafos dirigidos y ponderados;
- métricas topológicas y centralidades;
- detección de comunidades;
- análisis de robustez y resiliencia;
- redes dinámicas segmentadas en ventanas de 15 minutos;
- crecimiento temporal y modelo nulo;
- propagación mediante posesiones;
- Machine Learning clásico;
- Graph Neural Networks: GCN y GraphSAGE;
- XAI mediante importancia por permutación.

## Resultados principales

- Se procesaron **64 partidos**.
- Se identificaron **68,515 eventos Pass**.
- Se obtuvieron **56,346 pases completados**.
- Se construyeron **128 redes completas** y **788 redes temporales**.
- En las seis ventanas reglamentarias se analizaron **768 redes**.
- Seis de siete métricas temporales mostraron diferencias significativas.
- La densidad tuvo el mayor efecto temporal entre las métricas evaluadas: **Kendall W ≈ 0.178**.
- La modularidad fue la única métrica global con diferencia significativa por resultado: **H ≈ 7.210, p ≈ 0.027**.
- La eliminación dirigida por betweenness fue la estrategia que más degradó la conectividad.
- Las GNN no superaron de forma clara a los baselines clásicos:
  - Random Forest Macro F1 ≈ **0.332**
  - Logistic Regression ≈ **0.331**
  - GCN ≈ **0.325**
  - GraphSAGE ≈ **0.313**

## Estructura

```text
.
├── data/
│   ├── raw/             # instrucciones para colocar datos originales
│   └── processed/       # datos procesados
├── src/                 # scripts ejecutables
├── results/
│   ├── tables/
│   ├── figures/
│   ├── networks/
│   └── models/
├── tests/               # smoke test
├── docs/                # reporte y artículo
├── MANUAL_REPRODUCCION.md
├── METADATA.md
├── DICCIONARIO_DATOS.csv
├── requirements.txt
└── ENVIRONMENT.txt
```

## Ejecución

Instala las dependencias:

```bash
pip install -r requirements.txt
```

Coloca los archivos originales en `data/raw/` y ejecuta:

```bash
python src/00_run_all.py
python tests/test_smoke.py
```

El smoke test debe confirmar:

```text
matches_64: OK
pass_events_68515: OK
completed_passes_56346: OK
full_networks_128: OK
temporal_networks_788: OK
regulation_temporal_768: OK
```

## Nota metodológica importante

La segmentación temporal utiliza simultáneamente `period` y `minute`.

- El tiempo añadido del primer tiempo permanece dentro de `30-45`.
- El añadido del segundo tiempo permanece dentro de `75-90`.
- Los periodos 3 y 4 se tratan como tiempo extra.
- La tanda de penales no forma parte de las seis ventanas reglamentarias.

## Datos

Los eventos provienen de **Hudl/StatsBomb Open Data**. Consulta `data/raw/README.md` para preparar los insumos originales.

## Reproducibilidad

Las versiones exactas, semillas y parámetros se documentan en:

- `ENVIRONMENT.txt`
- `MANUAL_REPRODUCCION.md`
- `METADATA.md`
- `VERIFICACION_EJECUCION.txt`

## Uso académico

Este repositorio corresponde a un proyecto académico de investigación aplicada. Los resultados de clasificación mediante GNN se consideran exploratorios y no deben interpretarse como un sistema predictivo robusto del resultado de un partido.
