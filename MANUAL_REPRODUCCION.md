# Manual de reproducción

## 1. Requisitos
Se recomienda crear un entorno virtual con Python 3.13.5.

Windows PowerShell:
```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

macOS/Linux:
```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Insumos
Los archivos originales ya se incluyen en `data/raw/`:
- `Mundial_2022_Events.zip`: 64 JSON de eventos.
- `106.json`: catálogo de 64 partidos del Mundial FIFA 2022.

## 3. Orden de ejecución
1. `01_ingesta.py` — extrae y normaliza eventos Pass.
2. `02_grafos_metricas.py` — grafos, métricas y centralidades.
3. `03_comunidades_robustez.py` — comunidades y simulación de robustez.
4. `04_estadistica.py` — pruebas de resultado, temporalidad, comunidades y robustez.
5. `05_dinamica_modelo_nulo.py` — crecimiento, modelo nulo y propagación.
6. `06_ia_grafos.py` — Logistic Regression, Random Forest, GCN y GraphSAGE.
7. `07_xai.py` — importancia por permutación del Random Forest.

Para ejecutar todo:
```bash
python src/00_run_all.py
```

## 4. Verificación
Al finalizar:
```bash
python tests/test_smoke.py
```

Todos los checks deben mostrar `OK`.

## 5. Resultados principales a contrastar
Temporalidad:
- 6 de 7 métricas significativas.
- densidad: Kendall W ≈ 0.178.

Resultado:
- modularidad: H ≈ 7.210, p ≈ 0.027.

Comunidades:
- Louvain vs Greedy Modularity: sin diferencia significativa.
- Label Propagation: modularidad claramente menor.

Robustez:
- ataque por betweenness: AUC menor.
- Friedman de estrategias: Kendall W ≈ 0.745.

Modelos:
- Random Forest Macro F1 ≈ 0.332.
- Logistic Regression ≈ 0.331.
- GCN ≈ 0.325.
- GraphSAGE ≈ 0.313.

## 6. Tiempos de ejecución
Las fases 1–5 suelen ser rápidas en un equipo moderno.
La fase 6 es la más costosa porque entrena GCN y GraphSAGE en 5 folds.
El tiempo total depende de CPU y almacenamiento.

## 7. Reproducibilidad y determinismo
Se fijan semillas para:
- Louvain.
- Label Propagation.
- ataques aleatorios.
- modelo nulo temporal.
- Random Forest.
- PyTorch/NumPy/random en GNN.
- permutation importance.

Aun con semillas, diferencias menores pueden aparecer entre versiones de librerías o plataformas.
