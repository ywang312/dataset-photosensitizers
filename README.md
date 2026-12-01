# Benzophenone PES Geometry Dataset (`N = 1,182`)

A curated, symmetry-aware 66-dimensional nuclear configuration dataset and **Minimum Spanning Tree (MST)** orbital-propagation schedule for **benzophenone** ($\text{C}_{13}\text{H}_{10}\text{O}$, 24 atoms, PubChem CID `3102`), designed to seed high-level multireference / coupled spin-vibronic electronic structure calculations (*ab initio* CASSCF, MRCI, MC-PDFT, CASPT2/NEVPT2, or SF-TDDFT) on HPC clusters.

The sampling strategy adapts the **skeletal-anchor + domain-of-definition** philosophy of the Zhu–Malbon–Wang–Yarkony quasi-diabatic Hamiltonian framework to polyatomic organic photosensitizers, using fast tight-binding surrogates (`GFN2-xTB` on both $S_0$ and variational $T_1$) to cover excited-state bond-length alternation (BLA) inversion, carbonyl pyramidalization, and intersystem-crossing ($S_1/T_2/T_1$) / internal-conversion ($S_1/S_0$) seam corridors prior to adaptive hole-filling.

![Benzophenone Sampling Diagnostics](figures/benzophenone_sampling_diagnostics.png)

---

## Dataset Highlights

| Metric | Value |
| :--- | :--- |
| **Molecule** | Benzophenone ($\text{C}_{13}\text{H}_{10}\text{O}$, 24 atoms, 66 internal DOFs) |
| **Final Curated Geometries** | **1,182** (selected from **6,465** clash-free candidates) |
| **Molecular Symmetry Group** | Exact **$G_8$** nuclear permutation invariance (2 phenyl $180^\circ$ flips $\times$ diaryl exchange) |
| **Carbonyl Stretch Span $r(\text{C=O})$** | **1.082 – 1.547 Å** ($S_0^{\min} = 1.215\text{ Å}$, $T_1^{\min} = 1.255\text{ Å}$) |
| **Pyramidalization Span $|\theta_{\text{pyr}}|$** | **0.0° – 43.1°** |
| **Diaryl Twist Span $(|\tau_1|, |\tau_2|)$** | **0° – 90°** (helical minima, planar & perpendicular TSs, TICT seam) |
| **MST Orbital-Seeding Graph** | Rooted at `geom_id = 0` (`S0_min_P`), **46 levels**, **median step = 0.156 Å RMSD** (95th pct = **0.205 Å**) |

### Breakdown of the 1,182 Geometries

| Category | Count | Share | Description |
| :--- | ---: | ---: | :--- |
| `wigner_T1` | 500 | 42.3% | Projected 0 K & broadened ($1.25\times$) harmonic Wigner cloud around variational $T_1^{\min}$ (`uhf=2`, 62 stiff modes $\ge 150\text{ cm}^{-1}$) |
| `wigner_S0` | 302 | 25.5% | Projected 0 K & broadened ($1.25\times$) harmonic Wigner cloud around $S_0^{\min}$ (Franck–Condon absorption wavepacket) |
| `md_T1` | 173 | 14.6% | Variational $T_1$ (`uhf=2`) Langevin MD at 550 K and 850 K |
| `md_S0` | 169 | 14.3% | Ground-state $S_0$ Langevin MD at 550 K and 850 K |
| `geodesic_tube` | 18 | 1.5% | Geodesic pathways (`geodesic-interpolate`) + stiff-mode ZPE reaction tubes across anchor pairs |
| `anchor` | 11 | 0.9% | Unconstrained $S_0$ (`P`/`M`) & $T_1$ minima + 8 restrained TS, $S_1/T_2/T_1$ ISC, TICT, and $S_1/S_0$ MECI prototypes |
| `seam_fan` | 9 | 0.8% | Extended $\text{C=O}$ stretch ($1.24\text{–}1.54\text{ Å}$) and pyramidalization seam grid |

---

## Repository Structure

```text
benzophenone-pes-geometries/
├── README.md
├── LICENSE
├── pyproject.toml
├── data/
│   ├── benzophenone_1182_mst_aligned.xyz      # Extended XYZ (1,182 MST-ordered, Kabsch-aligned frames)
│   ├── benzophenone_pes_dataset.h5            # Compressed HDF5 archive (coords, G8 perms, MST, modes, energies)
│   ├── mst_orbital_propagation_schedule.csv   # Tabular job schedule & collective variables
│   ├── skeletal_anchors_11.json               # 11 reference minima, TS, and seam-prototype structures
│   └── skeletal_anchors_11.pdb                # Multi-MODEL PDB of the 11 skeletal anchors
├── figures/
│   └── benzophenone_sampling_diagnostics.png  # 4-panel configuration-space & MST step-size diagnostic plot
└── scripts/
    ├── stage1_anchors.py                      # Topology, G8 group builder, and anchor optimizer
    ├── stage2_sampling.py                     # Hessians, projected Wigner, geodesics, and S0/T1 Langevin MD
    ├── stage3_fps_mst_export.py               # G8-invariant chromophore-weighted FPS & MST builder
    └── inspect_dataset.py                     # Dataset verifier and summary reader
```

---

## Supercomputer Usage: Orbital Propagation Along the MST

Every geometry (`geom_id = 0 … 1181`) in `data/benzophenone_1182_mst_aligned.xyz` and `data/benzophenone_pes_dataset.h5` is **already Kabsch-aligned into the 3D Cartesian frame of its MST parent** (`mst_parent_id`), ordered by breadth-first tree depth (`mst_depth = 0 … 46`).

To preserve active-space character in CASSCF / MRCI / MC-PDFT across all 1,182 geometries:
1. Run `geom_id = 0` (`mst_depth = 0`, `S0_min_P`) first with your curated `(n, π, π*)` active space.
2. Submit each subsequent `mst_depth = d` (`d = 1 … 46`) as an **embarrassingly parallel SLURM job array**, reading the converged orbital file (`.orb` / `.wfu` / `.gbw`) of `mst_parent_id` from `d - 1`:

```python
import h5py
import pandas as pd

sched = pd.read_csv("data/mst_orbital_propagation_schedule.csv")
with h5py.File("data/benzophenone_pes_dataset.h5", "r") as hf:
    coords = hf["positions_angstrom"][:]  # shape: (1182, 24, 3)
    symbols = [s.decode() for s in hf["atomic_symbols"][:]]

for depth, level_df in sched.groupby("mst_depth"):
    print(f"MST Depth {depth:2d}: {len(level_df):4d} parallel single-point/gradient/coupling jobs")
```

---

## Reproducing or Extending the Sampling Locally

With [`uv`](https://docs.astral.sh/uv/) (Python 3.10–3.12):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r pyproject.toml

.venv/bin/python scripts/inspect_dataset.py

# Optional: re-run full sampling pipeline (~6–8 min on a laptop CPU)
.venv/bin/python scripts/stage1_anchors.py
.venv/bin/python scripts/stage2_sampling.py
.venv/bin/python scripts/stage3_fps_mst_export.py
```

## Methodological References

* Wang, Y.; Xie, C.; Guo, H.; Yarkony, D. R. *A Quasi-Diabatic Representation of the 1,2¹A States of Methylamine*. *J. Phys. Chem. A* **2019**, *123* (25), 5231–5241. (`10.1021/acs.jpca.9b03801`)
* Zhu, X.; Yarkony, D. R. *Quasi-diabatic representations of adiabatic potential energy surfaces coupled by conical intersections including bond breaking*. *J. Chem. Phys.* **2012**, *137*, 22A511; **2014**, *140*, 024112.
* Malbon, C. L.; Zhu, X.; Guo, H.; Yarkony, D. R. *J. Chem. Phys.* **2016**, *145*, 234111; Malbon, C. L.; Yarkony, D. R. *J. Phys. Chem. A* **2015**, *119*, 7498–7509.
* Zhu, X.; Thompson, K. C.; Martínez, T. J. *Geodesic interpolation for reaction pathways*. *J. Chem. Phys.* **2019**, *150*, 164103.
* Bannwarth, C.; Ehlert, S.; Grimme, S. *GFN2-xTB—An Accurate and Broadly Parametrized Self-Consistent Tight-Binding Quantum Chemical Method*. *J. Chem. Theory Comput.* **2019**, *15*, 1652–1671.
