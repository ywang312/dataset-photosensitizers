# Photosensitizer PES Geometry Database (`36,000` CNPI-Unique Geometries)

A multi-molecule nuclear configuration database and **20-wave Depth-Bounded Minimum Spanning Tree (MST)** orbital-propagation suite for coupled singlet/triplet excited-state potential energy surfaces ($H^d$) of organic photosensitizers.

Designed to provide the upfront **"first ~80%" global domain-of-definition dataset** for high-level multireference and spin-vibronic *ab initio* calculations (CASSCF, MRCI, MC-PDFT, CASPT2/NEVPT2, or SF-TDDFT) on HPC clusters—adapting the **skeletal-anchor + domain-of-definition** paradigm of the **Zhu–Malbon–Wang–Yarkony** quasi-diabatic Hamiltonian methodology to 63–66 dimensional organic chromophores.

![Photosensitizer Overview](figures/photosensitizers_2d_overview.png)

---

## Benchmark Molecules Overview

| Molecule | Formula (CID) | Atoms / DOFs | Feasible CNPI Group | Curated Points | Global Symmetry Images | MST Waves (`max_depth`) | Key Nonadiabatic & Photochemical Channels Covered |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | :--- |
| **Benzophenone** | $\text{C}_{13}\text{H}_{10}\text{O}$ (`3102`) | 24 / 66 | **$G_{16}$** (order 16) | **12,000** | **192,000** | **20** (median `0.152 Å`) | Diaryl helical/geared/planar torsions, $\text{S}_1({}^1n\pi^*) / \text{T}_2({}^3\pi\pi^*) / \text{T}_1({}^3n\pi^*)$ El-Sayed ISC, quinoidal $\pi\pi^*$, single-ring TICT, pyramidalized $\text{S}_1/\text{S}_0$ MECI |
| **8-Methoxypsoralen (Methoxsalen, 8-MOP)** | $\text{C}_{12}\text{H}_8\text{O}_4$ (`4114`) | 24 / 66 | **$G_6$** (order 6) | **12,000** | **72,000** | **20** (median `0.145 Å`) | Methoxy out-of-plane torsion + $\text{CH}_3$ rotor, competing pyrone $\text{C3=C4}$ vs. furan $\text{C4'=C5'}$ ${}^3\pi\pi^*$ `[2+2]` states, carbonyl ISC, lactone $\text{C2–O1}$ ring-opening (`1.14–2.03 Å`) & ethylenic-twist $\text{S}_1/\text{S}_0$ MECIs |
| **Thioxanthone (`9H`-Thioxanthen-9-one, TX)** | $\text{C}_{13}\text{H}_8\text{OS}$ (`10295`) | 23 / 63 | **$G_4$** (order 4) | **12,000** | **48,000** | **20** (median `0.135 Å`) | 4-state $\text{S}_2({}^1n\pi^*) / \text{S}_1({}^1\pi\pi^*\text{-CT}) / \text{T}_2({}^3n\pi^*) / \text{T}_1({}^3\pi\pi^*\text{-CT})$ state-inversion manifold, second-row $\text{S}$ (`3p`) heavy-atom SOC, central butterfly folding (`0–59°`), $\text{S}^{\bullet+}/\text{C–O}^{\bullet-}$ CT, & asymmetric $\text{C–S}$ ring-opening (`1.64–2.31 Å`) MECI |
| **Total Database** | — | — | — | **36,000** | **312,000** | **20 waves / mol** | — |

---

## Diagnostic Coverage Maps

### 1. Benzophenone ($\text{C}_{13}\text{H}_{10}\text{O}$, 66 DOFs, $G_{16}$ Fundamental Domain)
![Benzophenone Diagnostics](figures/benzophenone_sampling_diagnostics.png)

### 2. 8-Methoxypsoralen ($\text{C}_{12}\text{H}_8\text{O}_4$, 66 DOFs, $G_6$ Fundamental Domain)
![8-Methoxypsoralen Diagnostics](figures/methoxsalen_sampling_diagnostics.png)

### 3. Thioxanthone ($\text{C}_{13}\text{H}_8\text{OS}$, 63 DOFs, $G_4$ Fundamental Domain)
![Thioxanthone Diagnostics](figures/thioxanthone_sampling_diagnostics.png)

---

## Sampling & Symmetry Architecture (How Each 12,000-Point Set Is Built)

Because 63–66 internal DOFs contain $\sim 2,000$ bilinear mode–mode pairs and multiple competing spin/orbital configurations, naive ground-state MD leaves large excited-state holes. Each molecule's 12,000-point dataset is constructed from **~29,700–29,900 clash-free, covalent-topology-verified candidates** across five complementary strata using fast `GFN2-xTB` surrogates:

1. **Exact Feasible CNPI Dirichlet Fundamental-Domain Folding:**
   - **Benzophenone ($G_{16}$):** Two $180^\circ$ phenyl flips ($2 \times 2$) $\times$ diaryl ring swap ($\times 2$) $\times$ spatial inversion $E^*$ ($\times 2$).
   - **8-Methoxypsoralen ($G_6$):** Three proper cyclic $-\text{CH}_3$ rotations $\{I, (123), (132)\}$ (parity $+1$) plus three odd $-\text{CH}_3$ transpositions paired with spatial inversion $\{(12)^*, (23)^*, (13)^*\}$ (parity $-1$), **strictly preserving tetrahedral methyl chirality** while folding $-\tau_{\text{OMe}} \leftrightarrow +\tau_{\text{OMe}}$ and out-of-plane ring puckering.
   - **Thioxanthone ($G_4$):** Left–right fused-benzo exchange $\{E, P_{\text{LR}}\}$ $\times$ spatial inversion $\{I, E^*\}$ ($C_{2v}(\text{M})$ molecular symmetry group), folding upward/downward central thiopyranone butterfly folding ($\theta_{\text{fold}} \ge 0^\circ$) and left/right asymmetric $\text{C–S}$ stretching or single-ring quinoidal ${}^3\pi\pi^*$ localization ($r(\text{C–S})_{\text{L}} \ge r(\text{C–S})_{\text{R}}$) into one canonical Dirichlet cell.
   - Vectorized batch SVD maps every candidate into the unique Dirichlet cell closest in proper $SO(3)$ Kabsch RMSD to a symmetry-broken `S0_min` template.

2. **Fiber-Bundle LAC Grids $\times$ Local Randomized Sobol-Wigner Clouds (`lac_sobol_wigner` + `core_anchors`, ~3,000–3,500 points/mol):**
   - Optimizes 36–38 relaxed Large-Amplitude Coordinate (LAC) grid nodes across $S_0$ (`uhf=0`) and variational $T_1$ (`uhf=2`), computes **30–31 local full-dimensional Hessians**, projects out soft torsional/butterfly modes ($< 125\text{–}150\text{ cm}^{-1}$) to avoid rectilinear stretching artifacts, and samples multi-shell ($0.75\times, 1.05\times, 1.38\times$) **randomized Sobol quasi-Monte Carlo Wigner** distributions.

3. **Systematic 1D All-Mode & 2D 105-Pair Vibronic Coupling Stencils (`vibronic_stencils`, ~2,200–2,600 points/mol):**
   - Full 1D sweeps ($\pm 0.90\sigma, \pm 1.85\sigma$) along all stiff modes around 5 key anchors + $4 \times 4$ 2D bilinear grids across all $\binom{15}{2} = 105$ pairs of the **15 programmatically ranked photophysical tuning/coupling modes** on $S_0$ and $T_1$.

4. **$\pi\pi^*$ & Charge-Transfer Spin/Charge Surrogates (`pipi_ct_surrogates`, ~1,600–1,800 points/mol):**
   - Optimizations, Hessians, Sobol-Wigner clouds, and 600–800 K Langevin MD on variational **quintet (`uhf=4`)**, **radical anion (`charge=-1, uhf=1`)**, **radical cation (`charge=+1, uhf=1`)**, and **site-localized ${}^3\pi\pi^*$/CT** surfaces (single-ring $\pi\pi^*$ in benzophenone; pyrone $\text{C3=C4}$ vs. furan $\text{C4'=C5'}$ ${}^3\pi\pi^*$ in 8-methoxypsoralen; $\text{S}^{\bullet+} \to \text{C9–O}^{\bullet-}$ sulfonium-ketyl CT and single-benzo quinoidal ${}^3\pi\pi^*$ in thioxanthone).

5. **Multi-Dimensional Crossing-Seam Slices & Geodesic Pathways (`seam_slices_geodesics`, ~2,000–2,200 points/mol):**
   - ~75–78 relaxed 3D seam-slice backbone nodes sweeping torsions/butterfly folding $\times$ bond stretches $\times$ pyramidalization/puckering (including lactone $\text{C2–O1}$ ring-opening in 8-MOP and homolytic $\text{C–S}$ ring-opening up to `2.31 Å` in thioxanthone), dressed with local Sobol stencils and 23–28 `geodesic-interpolate` reaction pathways.

6. **Multi-Temperature Langevin MD & 2D Well-Tempered Metadynamics (`md_metadynamics`, ~2,500–2,600 points/mol):**
   - 16 parallel trajectories (22.4 ps/mol at 450–950 K across $S_0$, $T_1$, quintet, and radical-ion surfaces), including 2D Well-Tempered Metadynamics to sample high-energy anharmonic valleys up to ~5.4 eV.

7. **Stratified All-Pair CNPI-FPS & 20-Wave Depth-Bounded MST (`max_depth = 20`):**
   - Exact CNPI-invariant Farthest-Point Sampling over all weighted interatomic distances ($\binom{24}{2} = 276$ or $\binom{23}{2} = 253$) plus out-of-plane pyramidalization/folding invariants selects 12,000 energy-screened geometries per molecule.
   - Depth-constrained Prim's MST (`max_depth = 20`) roots each molecule at `geom_id = 0` (`S0_min`) and sequentially Kabsch-aligns every child into its parent's 3D frame so HPC CASSCF/MRCI active-space orbitals propagate cleanly in **20 parallel SLURM waves** (~600 concurrent jobs/wave).

---

## Repository Layout

Each photosensitizer is categorized under its own subdirectory in `data/<molecule_id>/` and `scripts/<molecule_id>/`, indexed centrally by `data/catalog.json`:

```text
dataset-photosensitizers/
├── README.md
├── LICENSE
├── .gitignore
├── pyproject.toml
├── data/
│   ├── catalog.json                                   # Machine-readable multi-molecule database index
│   ├── benzophenone/
│   │   ├── benzophenone_12000_mst_aligned.xyz         # Extended XYZ (12,000 G16-unique frames)
│   │   ├── benzophenone_pes_dataset.h5                # Compressed HDF5 archive
│   │   ├── mst_orbital_propagation_schedule.csv       # 20-wave HPC job schedule & CVs
│   │   ├── skeletal_anchors_14.json
│   │   └── skeletal_anchors_14.pdb
│   ├── methoxsalen_8mop/
│   │   ├── methoxsalen_12000_mst_aligned.xyz          # Extended XYZ (12,000 G6-unique frames)
│   │   ├── methoxsalen_pes_dataset.h5                 # Compressed HDF5 archive
│   │   ├── mst_orbital_propagation_schedule.csv       # 20-wave HPC job schedule & CVs
│   │   ├── skeletal_anchors_15.json
│   │   └── skeletal_anchors_15.pdb
│   └── thioxanthone/
│       ├── thioxanthone_12000_mst_aligned.xyz         # Extended XYZ (12,000 G4-unique frames)
│       ├── thioxanthone_pes_dataset.h5                # Compressed HDF5 archive
│       ├── mst_orbital_propagation_schedule.csv       # 20-wave HPC job schedule & CVs
│       ├── skeletal_anchors_16.json
│       └── skeletal_anchors_16.pdb
├── figures/
│   ├── photosensitizers_2d_overview.png               # 2D ACS 1996 chemical structures (all 3 molecules)
│   ├── benzophenone_sampling_diagnostics.png          # 6-panel diagnostics (Benzophenone)
│   ├── methoxsalen_sampling_diagnostics.png           # 6-panel diagnostics (8-Methoxypsoralen)
│   └── thioxanthone_sampling_diagnostics.png          # 6-panel diagnostics (Thioxanthone)
└── scripts/
    ├── inspect_database.py                            # Unified multi-molecule verifier & summary CLI
    ├── benzophenone/                                  # 4-stage G16 pipeline for Benzophenone
    ├── methoxsalen_8mop/                              # 4-stage G6 pipeline for 8-Methoxypsoralen
    └── thioxanthone/                                  # 4-stage G4 pipeline for Thioxanthone
```

---

## HPC Cluster Usage: Wave-Parallel Orbital Seeding

```python
import json
import h5py
import pandas as pd

with open("data/catalog.json") as f:
    catalog = json.load(f)

for mol in catalog["molecules"]:
    sched = pd.read_csv(f"{mol['directory']}/{mol['mst_schedule_csv']}")
    with h5py.File(f"{mol['directory']}/{mol['hdf5_file']}", "r") as hf:
        coords = hf["positions_angstrom"][:]  # (12000, N_atoms, 3), Kabsch-aligned to mst_parent_id
        symbols = [s.decode() for s in hf["atomic_symbols"][:]]
    print(f"{mol['name']}: {len(coords):,} geometries across {sched['mst_depth'].max()} parallel waves")
```

## Reproducing or Verifying Locally

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r pyproject.toml

# Inspect all molecules in the database
.venv/bin/python scripts/inspect_database.py
```

## References

1. Wang, Y.; Xie, C.; Guo, H.; Yarkony, D. R. *A Quasi-Diabatic Representation of the 1,2¹A States of Methylamine*. *J. Phys. Chem. A* **2019**, *123* (25), 5231–5241 (`10.1021/acs.jpca.9b03801`).
2. Zhu, X.; Yarkony, D. R. *J. Chem. Phys.* **2012**, *137*, 22A511; **2014**, *140*, 024112; **2016**, *144*, 024105.
3. Malbon, C. L.; Zhu, X.; Guo, H.; Yarkony, D. R. *J. Chem. Phys.* **2016**, *145*, 234111; Malbon, C. L.; Yarkony, D. R. *J. Phys. Chem. A* **2015**, *119*, 7498–7509.
4. Tatchen, J.; Marian, C. M. *On the performance of approximate spin–orbit Hamiltonians in light molecules: The singlet–triplet intersystem crossing in psoralen*. *Phys. Chem. Chem. Phys.* **2006**, *8*, 2133–2144; Serrano-Andrés, L.; Merchán, M. *J. Photochem. Photobiol. C* **2009**, *10*, 21–32.
5. Rai-Constapel, V.; Villnow, T.; Perun, S.; Marian, C. M.; Gilch, P. *Chimeric Behavior of Excited Thioxanthone in Protic Solvents: I. Experiments and Quantum Chemical Calculations*. *J. Phys. Chem. A* **2013**, *117*, 3935–3944; Mundt, R.; Villnow, T.; Ziegenbein, C. T.; Gilch, P.; Marian, C. M.; Rai-Constapel, V. *Phys. Chem. Chem. Phys.* **2016**, *18*, 6637–6647.
6. Zhu, X.; Thompson, K. C.; Martínez, T. J. *Geodesic interpolation for reaction pathways*. *J. Chem. Phys.* **2019**, *150*, 164103.
7. Bannwarth, C.; Ehlert, S.; Grimme, S. *GFN2-xTB*. *J. Chem. Theory Comput.* **2019**, *15*, 1652–1671.
