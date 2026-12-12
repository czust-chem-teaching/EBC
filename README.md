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
python real_networks/notredame/test_three_levels.py
```

The first command exhaustively checks all 4,096 labelled loopless four-vertex digraphs: the local positive-BC criterion, the backbone against direct BC peeling, deletion-order agreement, preservation of shortest-path sets and the EBC upper bound. The second compares Numba and NetworkX on small graphs (85 graphs; the reported verification used 1 and 5 configured threads; the test adapts to available threads). The third command checks the standalone three-level implementation; for the recorded NotreDame environment, see Section 4.2. These tests do not require downloaded data. They complement, not replace, the mathematical proofs.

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

The initial design uses seed indices 0–29, four communities of 12 vertices, a directed Hamiltonian cycle in each community, and additional arcs with probability 0.12. The four gateways are specified before centrality calculation and form a directed ring. Attachment budgets are 0, 48, 96 and 192. Code labels `concentrated` and `localized` denote four local hubs and a single local hub, respectively; other regimes are `diffuse`, `bypass` and `feedback`. Source/sink attachments are removable; feedback attachments form directed three-cycles. The single-hub design was an exploratory stress test. In the four source–sink regimes the degree core also recovers the baseline graph, so core BC is invariant. The simulations test BC sensitivity, not superiority over core BC.

The scale design uses baseline sizes 100, 200 and 400, 80% added vertices in the final graph, and local extra-edge probability d/(community size − 1), with d=3 before deduplication. The sensitivity designs use seed indices 1000–1029, varying d=1.5, 3, 6, bypass edges and added-vertex budgets across 11 cells (parameters are in the source). Overlapping cycles use a separate seed stream and six auxiliary existing vertices. BC and EBC are paired on each graph; the 1,500 settings are not 1,500 independent observations.

Profile shift is half the sum of absolute differences between normalized original-vertex score shares and their baseline shares (positive denominators in these experiments). Retrieval is top-four gateway recall; degree and PageRank (damping 0.85) are comparators. The main simulations share a seeded tie order across methods; overlapping cycles use descending score and ascending ID. The functional diagnostic measures directed reachability loss among surviving original non-gateway cross-community endpoint pairs after deleting selected vertices. For seed-level paired recall differences, MCSE is the sample standard deviation divided by sqrt(30); 95% intervals use the t(29) critical value. Figure 1 shows intervals of individual means, not paired differences. Zero-width intervals describe observed Monte Carlo variation, not general guarantees.

Initial timings use NetworkX, one timed run per graph, alternating order; EBC includes graph copying, pruning and scoring but excludes final score expansion, ranks and output. Scale timings use Numba, single-thread after JIT warm-up, including CSR construction for both methods and score expansion for EBC. The 225 paired timing settings comprise five seeds × three repetitions × three sizes × five regimes; report the median within seed, then across seeds. Timing depends on the machine and load; new timings need not match manuscript timings.

## 4. Real networks (Tables 4–5 and S5–S10)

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

### 4.2 Three-level exact NotreDame analysis (Table 5 and S6–S10)

Use a separate Python 3.11 virtual environment for the recorded versions. After activating it, run the following from the repository root:

```bash
python -m pip install -r requirements-notredame.txt
python real_networks/notredame/test_three_levels.py
python real_networks/notredame/compare_three_levels.py --edges data/web-NotreDame.txt --threads 12 --out runs/notredame_three_levels
```

The standalone runner computes unnormalized all-source BC, directed (1,1)-core BC and EBC on the same cleaned graph. The EBC implementation is a synchronous full scan of original IDs (inactive vertices skipped), not the candidate queue used by the structural implementation. Both implement the same peeling criterion. The recorded run used Python 3.11.4, NumPy 2.3.5, Numba 0.63.1 and SciPy 1.15.3; `requirements-notredame.txt` provides a separate numerical environment including verification/test dependencies. The original simulation requirements are unchanged. The concise SI uses bare script names; the repository-root commands here and in Section 5 are their equivalents. To run from `real_networks/notredame/` instead, place the raw edge list there (or specify its path) and invoke the verifier as `python ../../verify_three_levels.py --results nd3 --out nd3_tables`. Change threads to match your hardware. No archived results are needed. The input SHA-256 is in INPUT_DATA.md and the SI; the recorded runner SHA-256 is `abea603a8227b4f76453a580189fefbc801c39c8dd8f073057c00ec3b8d2f8c6` (original file bytes). The earlier `run_local.py` and `analyze_notredame.py` remain available for historical two-level analysis, not the current Table 5.

## 5. Regenerate and check the current tables

```bash
python verify_results.py --simulations runs/simulations --structure runs/structure --three-level runs/notredame_three_levels --out runs/tables
```

Run the verifier in an environment with NumPy, pandas and SciPy installed. Each input group is optional; supply at least one. For NotreDame alone, use `python verify_three_levels.py --results runs/notredame_three_levels --out runs/nd3_tables`. The original verifier still supports Tables 1–4 and S1–S5; the new verifier regenerates Table 5 and S6–S10, checks rank/contribution arithmetic and displayed non-timing reference values, and records results in `verification_three_levels.json`. The retention-ratio threshold counts use the SI tolerance of 1e-12. SCC checks use counts saved by the runner; the verifier does not independently rerun the raw graph. Timing values are regenerated but not equality-tested. Use new or empty output directories. The generated files are local outputs, not part of the repository.

| Generated table | Content |
|---|---|
| `Table1.csv`–`Table4.csv` | Synthetic results and eight-network structural reduction |
| `Table_S1.csv`–`Table_S5.csv` | Simulation and structural supplementary tables (including S2a/S2b) |
| Table5.csv | Three-level exact comparison |
| Table_S6.csv | Illustrative node ranks and retained shares |
| Table_S7.csv | Mutual-reachability losses |
| Table_S8.csv | Pairwise Spearman correlations and top-K overlap |
| Table_S9.csv | Aggregate betweenness by membership |
| Table_S10.csv | Search counts and measured computation times |

The reference counts and rounded cells are verification assertions only. The original `--notredame`/`--analysis` flags remain for legacy two-level verification; use a separate output directory, since their old table numbering differs from the current manuscript.

## 6. Scope of replication

Before preparing this source-only edition, the synthetic suite was rerun and the author reran the eight-network structural experiments, NotreDame exact scores, and NotreDame SCC analysis from local raw data. The historical and author-run outputs were compared separately. The private full audit archive is not part of this repository. The final three-level run was performed by the author; its saved scores and summary counts were audited separately. These checks are author-run replications and output audits, not independent third-party verification. This source-only edition permits users to generate their own results; it does not distribute prior result arrays or assert that a new user has already rerun the experiments.

No separate software license is supplied for this repository. Third-party datasets and dependencies retain their respective terms and licenses.
