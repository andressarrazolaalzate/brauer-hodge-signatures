"""Pares separados en los catalogos cubicos por cliques, graphlets de 5 vertices y L1-up (Tabla I).
Uso: python3 08_tabla1_cubicos.py 14|16   (catalogos en exacto/datos/ o en la variable CATALOGOS)"""
import sys, os
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
from collections import Counter
from multiprocessing import Pool
from nucleo import cl, cob, rd
from invariantes import evalp, graphlet5

def invariantes(A):
    cliques = tuple(len(cl(A, k)) for k in range(1, 5))
    t = cl(A, 3)
    l1up = evalp(cob(cl(A, 2), t).T @ cob(cl(A, 2), t)) if t else ()
    return cliques, graphlet5(A), l1up

if __name__ == '__main__':
    cat = os.environ.get('CATALOGOS', os.path.join(AQUI, 'datos'))
    G = rd(os.path.join(cat, f'cubic_graph{sys.argv[1]}.g6'))
    n = len(G); total = n * (n - 1) // 2
    with Pool() as p:
        R = p.map(invariantes, G, 20)
    for k, nombre in enumerate(('cliques', 'graphlets de 5', 'L1-up')):
        c = Counter(r[k] for r in R)
        print(sys.argv[1], nombre, 'distintos', len(c), 'pares separados', total - sum(x * (x - 1) // 2 for x in c.values()), 'de', total)
