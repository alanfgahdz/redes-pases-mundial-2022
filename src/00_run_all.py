
from pathlib import Path
import subprocess, sys, time

ROOT=Path(__file__).resolve().parents[1]
scripts=[
    "01_ingesta.py",
    "02_grafos_metricas.py",
    "03_comunidades_robustez.py",
    "04_estadistica.py",
    "05_dinamica_modelo_nulo.py",
    "06_ia_grafos.py",
    "07_xai.py",
]
for s in scripts:
    t=time.time()
    print(f"\n=== {s} ===", flush=True)
    subprocess.run([sys.executable, str(ROOT/"src"/s)], check=True, cwd=str(ROOT/"src"))
    print(f"OK {s} ({time.time()-t:.1f}s)", flush=True)
print("\nPipeline completo.")
