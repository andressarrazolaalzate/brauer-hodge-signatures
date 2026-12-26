# Protocolo del experimento de clasificación (fijado el 26 dic 2026, antes de descargar los datos)

## Objetivo
Medir si las firmas de Brauer sirven para clasificar grafos reales y, sobre todo, si lo que aporta
el álgebra (multiplicidades -> pesos y diagonal de Cartan; acoplamiento fuera de la diagonal en las
masas) mejora frente a alternativas sin Brauer. Se informa de todos los resultados.

## Construcción (comprobada en 00_verificar_cartan_multiplicidades.py)
Polígonos P_v = {alpha_e : v in e} U {tau_v1, tau_v2}; mu(alpha_e) = multiplicidad de la arista.
Cartan por caminos = 2I + A_mu + D_mu - D; sumando |P_v| = deg v + 2 se obtiene
M_mu = D_mu + 4I + A_mu (193 grafos aleatorios, 0 fallos). El Teorema 1 vale con M_mu y la A sin pesos
(137 de 137); con A_mu no vale.

## Multiplicidades (fijadas antes de ver datos)
enlace simple 2, aromático 3, doble 4, triple 6. Los códigos de cada conjunto se toman de su README.
Aristas añadidas en la prueba de robustez: simple (2). IMDB-BINARY: mu = 1 en todas.

## Descriptores (todos con la misma tubería)
Para un problema generalizado K x = lambda Mq x, se toman sus valores propios lambda y se resume con
la traza de calor normalizada h(t) = (1/N) sum exp(-t lambda) en 20 valores de t log-espaciados
(10^-2 .. 10^2), más n, m y número de triángulos. Variantes:
1. B-mu: Brauer con multiplicidades, vértices (S_mu, M_mu).
2. B-1: Brauer con mu = 1 (el del artículo).
3. B-mu-diag: masas diagonales (C2(M) reemplazada por su diagonal).
4. B-mu-perm: multiplicidades permutadas al azar entre las aristas de cada grafo (semilla fija).
5. B-mu-s: desplazamientos s en {1,2,3,5,8,16} en lugar de 4 (M = D_mu + s I + A_mu).
6. Lw: Laplaciano ponderado D_mu - A_mu (sin Brauer, mismos pesos).
7. Adj: espectro de adyacencia sin pesos (traza de calor de -A, se resume igual).
8. NetLSD: traza de calor del Laplaciano normalizado (sin pesos).
9. WL: núcleo de subárboles de Weisfeiler-Lehman, h = 0..5, (a) con etiquetas de átomo y enlace,
   (b) solo estructura (sin etiquetas).
10. B-mu+Stokes: B-mu más la traza de calor del operador de Stokes (aristas). Solo es informativo
    donde hay triángulos; en IMDB-BINARY se comparan B-1 vértices, B-1+Stokes, B-diag+Stokes, Adj,
    NetLSD y WL.
Ninguna variante espectral usa etiquetas de átomo; WL(a) sí, y se indica como referencia.

## Evaluación
SVM RBF sobre rasgos estandarizados (WL: SVM con núcleo precalculado lineal normalizado).
Rejilla C in {0.1,1,10,100}, gamma in {0.01,0.1,1}/d (d = dimensión). Validación cruzada anidada:
externa estratificada de 10 particiones, interna de 5, repetida 10 veces con semillas 0..9; las
mismas particiones para todos los métodos. Se informa media y desviación típica de la exactitud
entre repeticiones. Si Mutagenicity supera el presupuesto de cómputo (~1 h por método), se reducen
sus repeticiones a 3 y se dice.
Prueba estadística: diferencia B-mu frente a cada alternativa por repetición (10 valores), signo de
Wilcoxon emparejado; con 10 repeticiones se informa sin corregir y con Holm.

## Robustez y coste
Entrenar con datos limpios y probar con grafos con 5 % y 10 % de aristas borradas o añadidas al azar
(semilla fija), mismas particiones. Tiempo total por descriptor (cálculo de rasgos) y por clasificación.

## Criterios de lectura (fijados antes)
- "Brauer aporta con multiplicidades" si B-mu > B-1 y B-mu > B-mu-perm de forma consistente.
- "El acoplamiento aporta" si B-mu > B-mu-diag.
- Frente a Lw, Adj, NetLSD y WL se informa tal cual, sea cual sea el signo.
