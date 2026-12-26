"""Fracción de triángulos y tamaño de los complejos, por conjunto.
Uso: python3 03_triangulos.py RUTA_DATOS CONJUNTO ..."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from firmas import cargar, triangulos, aristas
print('| conjunto | grafos | n medio | aristas medias | triángulos medios | % grafos con triángulo | Stokes no trivial |')
print('|---|---|---|---|---|---|---|')
for d in sys.argv[2:]:
    gs, y = cargar(sys.argv[1], d)
    n = [len(g['A']) for g in gs]; m = [int(g['A'].sum() // 2) for g in gs]
    t = [len(triangulos(g['A'])) for g in gs]
    con = sum(x > 0 for x in t)
    print('| %s | %d | %.1f | %.1f | %.1f | %.1f %% | %d de %d |'
          % (d, len(gs), np.mean(n), np.mean(m), np.mean(t), 100 * con / len(gs), con, len(gs)), flush=True)
