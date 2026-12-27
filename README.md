# Brauer-Induced Hodge Signatures for Structural Pattern Recognition

Code and results for the paper *Brauer-Induced Hodge Signatures for
Structural Pattern Recognition*, by Andrés Sarrazola-Alzate and Agustín Moreno
Cañadas (ICPRS-27).

The repository has two independent parts. `exacto/` reproduces the exact
separation results on adversarial graph catalogs, certified modulo a prime.
`reconocimiento/` reproduces the classification experiment on real graphs.

## Install

```
python3 -m venv venv && . venv/bin/activate
pip install -r requirements.txt
```

`ortools` is needed only by the optional SAT search in `exacto/02b_srg_busqueda.py`.

## Exact separation (`exacto/`)

Separation is certified without numerical tolerance: all masses are integer
matrices, so characteristic-polynomial evaluations are reduced modulo
`p = 1,000,003`. Different residues prove different spectra; equal residues
prove nothing.

| Script | Claim in the paper |
|---|---|
| `01_hadamard_cubicos_par14.py` | Hadamard identity (Thm. 1) on random graphs, and the residues 73039 / 892227 that separate the 14-vertex pair |
| `02a_srg_conmutacion.py` | Builds the 15 graphs SRG(25,12,5,6) from two Latin-square seeds by descendants, complement and Godsil–McKay switching, and checks their residues against the reference list in the script |
| `02b_srg_busqueda.py` | Optional: the same 15 graphs found by SAT search instead, as an independent construction |
| `03_srg_tabla1_desplazamientos.py` | Table I on the strongly regular class: clique vectors, 5-graphlets, 2-FWL, the formula S = 3924I − 252A − 36J, the unit-weight L1-up, and the Stokes traces for every shift |
| `04_cubicos_2fwl_desplazamientos_perturbacion.py` | Cubic catalogs: 2-FWL, the shifts s in {1,2,3,5,8,16}, and the edge-swap perturbation |
| `05_stokes_cubicos.py` | Stokes signature on the cubic catalogs, including the triangle-free regime |
| `06_tiempos.py` | Assembly and eigenvalue times on random geometric graphs |
| `07_stokes_exacto.py CATALOG.g6` | Stokes signature on the cubic catalogs in exact rational arithmetic, written independently of `nucleo.py`: 186 and 1,242 distinct nonzero spectra |
| `08_tabla1_cubicos.py 14\|16` | Table I on the cubic catalogs: clique counts, 5-graphlets and unit-weight L1-up |
| `09_tiempos_cubicos.py` | Sparse assembly times on random cubic graphs |

`03` reads the file that `02a` or `02b` writes to `exacto/salida/srg.pkl`, so run
one of them first. `02a` alone usually stops short of the full class, five or six
graphs in our runs; `02b` re-runs the switching of `02a` and completes the set of
15 with a SAT search, so it is the one to run to reproduce Table I.

`exacto/datos/srg25_12_5_6.g6` holds the 15 strongly regular graphs in the order
of the list `paper` in `02a_srg_conmutacion.py`. They were generated independently
of McKay's list, which is the same complete class of 15 graphs. The cubic catalogs are not redistributed here: download
`cubic_graph14.g6` and `cubic_graph16.g6` from
<https://github.com/wangweiAHPU/cospectral_cubic_graphs> into `exacto/datos/`, or
point the environment variable `CATALOGOS` at the directory that holds them.
Scripts `04` and `05` take the catalog order as their argument, for instance
`python3 05_stokes_cubicos.py 14`.

`exacto/resultados.txt` is the output of a full run of scripts `01` to `06`. Its
68 and 136 Stokes spectra come from `05`, which rounds eigenvalues to five
decimals and merges some of them; the exact counts are those of `07`, in
`exacto/resultados_exactos.txt`.

## Recognition experiment (`reconocimiento/`)

`PROTOCOLO.md` is the protocol, in Spanish, as it was fixed in writing before any
data were downloaded: multiplicities per bond type, the list of descriptors, the
evaluation procedure, and the reading criteria. It was not changed afterwards.

Download MUTAG, PTC_MR, Mutagenicity and IMDB-BINARY from
<https://www.chrsmrrs.com/graphkerneldatasets> and unzip each one into a
directory of your choice, keeping one folder per collection.

| Script | What it does |
|---|---|
| `00_verificar_cartan_multiplicidades.py` | Checks M_eta = D_eta + 4I + A_eta against the Cartan matrix computed from paths, and the Hadamard identity for M_eta with the unweighted adjacency matrix |
| `firmas.py` | Loads TUDataset and builds every descriptor: Brauer vertex and Stokes signatures, diagonal masses, shuffled multiplicities, shifts, weighted Laplacian, adjacency, NetLSD, Weisfeiler–Lehman |
| `01_clasificar.py DIR SET REPS` | Nested cross-validation over all descriptors, clean and perturbed |
| `02_pruebas.py DIR_RESULTS [SET ...]` | Paired Wilcoxon tests with Holm correction, and the summary tables |
| `03_triangulos.py DIR SET ...` | Triangle counts per collection |
| `04_wl_disperso.py DIR SET REPS` | The Weisfeiler–Lehman descriptors with sparse histograms; the dense form needs 159 GiB on Mutagenicity |
| `05_clave_10rep.py DIR` | The five decisive descriptors of Mutagenicity with ten repetitions |
| `06_auditoria_semillas.py` | Reruns the shuffled-multiplicity control with three different seeds |
| `08_lineas_base.py DIR SET REPS PROCS` | Baselines added after the protocol was fixed: only n, m and the triangle count (Table II), and the unit-weight L1-up on IMDB-BINARY |
| `07_auditoria_operadores.py` | Checks the compound masses, the Hadamard identity and the Stokes operator against their definitions |

For example:

```
python3 01_clasificar.py /path/to/datasets MUTAG 10
python3 02_pruebas.py resultados MUTAG
```

`reconocimiento/resultados/` holds the accuracies of every repetition as JSON,
the run logs, and `tablas.md` with the tables and tests. Mutagenicity was run
with three repetitions for the seventeen descriptors and ten for the five
decisive ones, which are in `Mutagenicity_10rep.json`.

The logged classification runs add up to 5.1 hours on four cores.

## License

MIT, see `LICENSE`.

## Citation

A. Sarrazola-Alzate and A. Moreno Cañadas, "Brauer-Induced Hodge Signatures for
Structural Pattern Recognition," in *Proc. 16th Int. Conf. Pattern Recognition
Systems (ICPRS-27)*, Bordeaux, France, Mar. 2027, to appear.
