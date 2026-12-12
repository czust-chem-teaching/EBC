# Effective betweenness for persistent mediation in directed networks

Code and reproducibility instructions for the manuscript by Yibo Mao and Shengnan Jin. This repository is **source-only**: no raw SNAP edge lists, precomputed scores, experimental CSVs, timing logs, figures, manuscript, or Supporting Information PDF are distributed. The programs generate the experimental outputs locally. The manuscript and Supporting Information are separate publication materials. The original research idea, initial manuscript and original implementation were developed independently of AI assistance; AI was subsequently used to assist with revisions and supplementary code development.

## 1. Installation

Use Python 3.13 (the pinned simulation environment was tested with Python 3.13.5). Install dependencies in a virtual environment:

```sh
python -m pip install -r requirements.txt
```

A C++17 compiler (`g++` on PATH) is needed only for the eight-network structural reduction experiment. The exact NotreDame computation uses Python/Numba and does not require `g++`. All commands below are run from the repository root. Use new or empty output directories to avoid overwriting results. Generated outputs and downloaded data should remain local; `.gitignore` excludes the recommended locations.

## 2. Mathematical and numerical checks

```sh
python simulations/ebc_experiments.py --verify --out runs/verification
python real_networks/notredame/test_numba.py
```

The first command exhaustively checks all 4,096 labelled loopless four-vertex digraphs: the local positive-BC criterion, the backbone against direct BC peeling, deletion-order agreement, preservation of shortest-path sets and the EBC upper bound. The second compares Numba and NetworkX on small graphs (85 graphs; the reported verification used 1 and 5 configured threads; the test adapts to available threads). These tests do not require downloaded data. They complement, not replace, the mathematical proofs.

## 3. Synthetic experiments (Tables 1–3, Figure 1 and Tables S1–S4)

```sh
python run_simulations.py --out runs/simulations --figure
```

This runs the complete synthetic suite, creates Figure 1 (`runs/simulations/Figure1_EBC.pdf` and `.tif`), and regenerates Tables 1–3 and S1–S4 (including S2a and S2b) plus the repeated timing audit under `runs/simulations/tables/`. Omit `--figure` to skip rendering. The runner copies scripts into its output directory so that the repository source remains separate from generated files. It also runs the exhaustive check and invokes the table verifier. No historical outputs are required.

| Source file in `simulations/` | Purpose |
|---|---|
| `ebc_experiments.py` | NetworkX implementation and exhaustive verification |
| `simulate.py` | 600 initial settings |
| `scale_study.py`, `scale_controls.py` | 450 scale and 330 sensitivity settings; 225 paired timings |
| `overlapping_cycle_experiment.py` | 120 overlapping-cycle settings |
| `directional_degree_audit.py` | 900 directional-degree records (300 graphs, three measures) |
| `scale_outputs.py`, `make_figure1.py` | Summary tables and Figure 1 |

### Design and statistics

The initial design uses seed indices 0–29, four communities of 12 vertices, a directed Hamiltonian cycle in each community, and additional arcs with probability 0.12. The four gateways are specified before centrality calculation and form a directed ring. Attachment budgets are 0, 48, 96 and 192. Code labels `concentrated` and `localized` denote four local hubs and a single local hub, respectively; other regimes are `diffuse`, `bypass` and `feedback`. Source/sink attachments are removable; feedback attachments form directed three-cycles. The single-hub design was an exploratory stress test.

The scale design uses baseline sizes 100, 200 and 400, 80% added vertices in the final graph, and local extra-edge probability d/(community size − 1), with d=3 before deduplication. The sensitivity designs use seed indices 1000–1029, varying d=1.5, 3, 6, bypass edges and added-vertex budgets across 11 cells (parameters are in the source). Overlapping cycles use a separate seed stream and six auxiliary existing vertices. BC and EBC are paired on each graph; the 1,500 settings are not 1,500 independent observations.

Profile shift is half the sum of absolute differences between normalized original-vertex score shares and their baseline shares (positive denominators in these experiments). Retrieval is top-four gateway recall; degree and PageRank (damping 0.85) are comparators. The main simulations share a seeded tie order across methods; overlapping cycles use descending score and ascending ID. The functional diagnostic measures directed reachability loss among surviving original non-gateway cross-community endpoint pairs after deleting selected vertices. For seed-level paired recall differences, MCSE is the sample standard deviation divided by sqrt(30); 95% intervals use the t(29) critical value. Figure 1 shows intervals of individual means, not paired differences. Zero-width intervals describe observed Monte Carlo variation, not general guarantees.

Initial timings use NetworkX, one timed run per graph, alternating order; EBC includes graph copying, pruning and scoring but excludes final score expansion, ranks and output. Scale timings use Numba, single-thread after JIT warm-up, including CSR construction for both methods and score expansion for EBC. The 225 paired timing settings comprise five seeds × three repetitions × three sizes × five regimes; report the median within seed, then across seeds. Timing depends on the machine and load; new timings need not match manuscript timings.

## 4. Real networks (Tables 4–5 and S5–S7)

Obtain the original edge lists from the [Stanford Large Network Dataset Collection (SNAP)](https://snap.stanford.edu/data/). Follow the source data's terms of use. Decompress into `data/` using these names (case-insensitive aliases are supported):

| Dataset | Filename |
|---|---|
| ego-Twitter | `twitter_combined.txt` |
| ego-Gplus | `gplus_combined.txt` |
| web-Stanford | `web-Stanford.txt` |
| web-NotreDame | `web-NotreDame.txt` |
| web-Google | `web-Google.txt` |
| soc-Pokec | `soc-pokec-relationships.txt` |
| wiki-Talk | `wiki-Talk.txt` |
| soc-LiveJournal1 | `soc-LiveJournal1.txt` |

See `INPUT_DATA.md` for byte-level input fingerprints. An alternative filename can be specified with `--file "DATASET=filename.txt"` in the structural runner. The loaders remove duplicate directed edges and self-loops, retaining observed vertex IDs; there is no largest-component restriction. The original ego-Twitter cleaned graph has 14 fewer edges than the SNAP catalogue count; the reason for that discrepancy remains unresolved. Historical input hashes for seven graphs other than NotreDame are unavailable.

### 4.1 Structural reduction (Tables 4 and S5)

```sh
python real_networks/structure/run_local.py --data data --sources -1 --out runs/structure
```

`--sources -1` computes exact structure only, including the directed (1,1)-core. It does not compute full BC/EBC scores. Use a C++17 compiler; the runner compiles `ebc_local.cpp` and records input hashes and graph counts. For one dataset, add `--datasets web-NotreDame` (Table 4 verification expects all eight).

### 4.2 Exact NotreDame scores and functional analysis (Tables 5, S6 and S7)

```sh
python real_networks/notredame/run_local.py --edges data/web-NotreDame.txt --threads 24 --out runs/notredame
python real_networks/notredame/analyze_notredame.py --edges data/web-NotreDame.txt --results runs/notredame --out runs/notredame_analysis
```

Adjust the thread count to the available CPU and memory. The first program computes exact all-source unnormalized BC and EBC (double-precision arithmetic, no source sampling), skipping zero-outdegree sources that contribute zero. It saves node scores, backbone flags, round counts and timing metadata locally. The second checks the raw input hash and graph counts against the first run, then computes rank overlap, contribution shares and SCC-based mutual reachability loss. Ranks use descending score and ascending numeric ID; near ties may be affected by floating-point roundoff. The loss denominator includes only initially mutually reachable ordered pairs with surviving endpoints, and paths are evaluated in the entire remaining graph. The backbone-only population is an additional diagnostic.

Historical NotreDame timings used Windows 11, Python 3.13.11, Numba 0.63.1, NumPy 2.3.5 and 24 configured threads. They exclude input loading, initial CSR construction, JIT warm-up, final score expansion, ranking and output; EBC includes pruning, backbone construction and source planning/scoring. The newer six-thread author replication used a different environment. A new run is not required to reproduce either historical timing.

## 5. Regenerate and check the manuscript and Supporting Information tables

After running the experiments, use:

```sh
python verify_results.py --simulations runs/simulations --structure runs/structure --notredame runs/notredame --analysis runs/notredame_analysis --out runs/tables
```

You may check the simulation group alone with `--simulations`, the structural group alone with `--structure`, or the NotreDame group with both `--notredame` and `--analysis`. Always give a new `--out` directory. The script reads the supplied generated CSVs, calculates statistics and compares displayed non-timing cells of Tables 1–5 and S1–S7 (S2a and S2b separately) with the corresponding manuscript and Supporting Information values. The source code contains only these reference assertions, not archived experimental outputs. Table S2a groups equal displayed cells across sizes without pooling seeds. It also checks counts, the score bound, and SCC loss arithmetic. It writes a verification report and returns a nonzero exit status if a comparison fails. The verifier does not rerun the graphs itself or compare individual scores against archived arrays. Timing columns are newly measured and are not equality-tested.

| Generated file | Manuscript content |
|---|---|
| `Table1.csv` | Initial gateway recall and MCSE |
| `Table2.csv` | Initial reachability loss and timing ratios |
| `Table3.csv` | Scale extension |
| `Table4.csv` | Eight-network structural reduction (seven columns: network, n, m, n*, m*, r, delta r) |
| `Table5.csv` | NotreDame top-K overlap and SCC loss |
| `Table_S1.csv` | Initial paired recall differences, MCSE and 95% intervals |
| `Table_S2a.csv`, `Table_S2b.csv` | Scale extension and sensitivity analyses |
| `Table_S3.csv` | Overlapping-cycle experiment |
| `Table_S4.csv` | Directional-degree comparisons |
| `Table_S5.csv` | Input rows, loops, duplicates, directed (1,1)-core counts, deletion rounds L and descriptive size ratio W |
| `Table_S6.csv` | Four illustrative NotreDame rank changes |
| `Table_S7.csv` | Mutual-reachability losses for backbone endpoints |
| `Timing_audit.csv`, `Figure1_data.csv`, `NotreDame_summary.json`, `Scale_intervals_unrounded.csv` | Additional numerical summaries |

With all three experiment groups supplied, the verifier performs 60 checks; partial runs check only the supplied groups. All these files are generated locally and are not distributed with this repository. Exact timing cells and floating-point near ties can vary with the environment. A mismatch in a graph's structure may indicate a different raw input version; inspect the input fingerprints before interpreting it.

## 6. Scope of replication

Before preparing this source-only edition, the synthetic suite was rerun and the author reran the eight-network structural experiments, NotreDame exact scores, and NotreDame SCC analysis from local raw data. The historical and author-run outputs were compared separately. The private full audit archive is not part of this repository. These checks are author-run replications, not independent third-party verification. This source-only edition permits users to generate their own results; it does not distribute prior result arrays or assert that a new user has already rerun the experiments.

The software license is not yet specified. The authors should choose a license before public release. Third-party datasets and dependencies retain their respective terms and licenses.
