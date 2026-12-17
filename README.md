# Photosensitizer PES Geometry Database (`48,000` CNPI-Unique Geometries)

A multi-molecule nuclear configuration database and **20-wave Depth-Bounded Minimum Spanning Tree (MST)** orbital-propagation suite for coupled singlet/triplet excited-state potential energy surfaces ($H^d$) of organic and pharmaceutical photosensitizers.

Designed to provide the upfront **"first ~80%" global domain-of-definition dataset** for high-level multireference and spin-vibronic *ab initio* calculations (CASSCF, MRCI, MC-PDFT, CASPT2/NEVPT2, or SF-TDDFT) on HPC clusters—adapting the **skeletal-anchor + domain-of-definition** paradigm of the **Zhu–Malbon–Wang–Yarkony** quasi-diabatic Hamiltonian methodology across 63–108 dimensional chromophores.

![Photosensitizer Overview](figures/photosensitizers_2d_overview.png)

---

## Benchmark Molecules Overview

| Molecule | Formula / Charge (`CID`) | Atoms / DOFs | Feasible CNPI Group | Curated Points | Global Symmetry Images | MST Waves (`max_depth`) | Key Nonadiabatic & Photochemical Channels Covered |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | :--- |
| **Benzophenone** | $\text{C}_{13}\text{H}_{10}\text{O}$ / `0` (`3102`) | 24 / 66 | **$G_{16}$** (order 16) | **12,000** | **192,000** | **20** (median `0.152 Å`) | Diaryl helical/geared/planar torsions, $\text{S}_1({}^1n\pi^*) / \text{T}_2({}^3\pi\pi^*) / \text{T}_1({}^3n\pi^*)$ El-Sayed ISC, quinoidal $\pi\pi^*$, single-ring TICT, pyramidalized $\text{S}_1/\text{S}_0$ MECI |
| **8-Methoxypsoralen (Methoxsalen, 8-MOP)** | $\text{C}_{12}\text{H}_8\text{O}_4$ / `0` (`4114`) | 24 / 66 | **$G_6$** (order 6) | **12,000** | **72,000** | **20** (median `0.145 Å`) | Clinical UVA `PUVA` drug: methoxy torsion + $\text{CH}_3$ rotor, competing pyrone $\text{C3=C4}$ vs. furan $\text{C4'=C5'}$ ${}^3\pi\pi^*$ `[2+2]` states, carbonyl ISC, lactone $\text{C2–O1}$ ring-opening (`1.14–2.03 Å`) MECIs |
| **Thioxanthone (`9H`-Thioxanthen-9-one, TX)** | $\text{C}_{13}\text{H}_8\text{OS}$ / `0` (`10295`) | 23 / 63 | **$G_4$** (order 4) | **12,000** | **48,000** | **20** (median `0.135 Å`) | 4-state $\text{S}_2({}^1n\pi^*) / \text{S}_1({}^1\pi\pi^*\text{-CT}) / \text{T}_2({}^3n\pi^*) / \text{T}_1({}^3\pi\pi^*\text{-CT})$ state-inversion manifold, `3p` sulfur heavy-atom SOC, central butterfly folding (`0–59°`), $\text{S}^{\bullet+}/\text{C–O}^{\bullet-}$ CT, & $\text{C–S}$ ring-opening (`1.64–2.31 Å`) MECI |
| **Methylene Blue⁺ (`MB⁺`)** | $[\text{C}_{16}\text{H}_{18}\text{N}_3\text{S}]^+$ / `+1` (`4139`) | 38 / 108 | **$G_{1296}$** (order 1,296) | **12,000** | **15,552,000** | **20** (median `0.148 Å`) | FDA-approved `664 nm` red clinical PDT drug (non-carbonyl $\text{N}_3\text{S}^+$ phenothiazinium): $\text{N10}{\cdots}\text{S5}$ butterfly-assisted ISC (`0–47°`), dual $-\text{N(CH}_3)_2$ TICT (`0–90°`) & pyramidalization, Type I semiquinone `MB•`/Leuco-folded radicals, & thiazinium $\text{C–S}$ cleavage (`1.66–2.28 Å`) |
| **Total Database** | — | — | — | **48,000** | **15,864,000** | **20 waves / mol** | — |

---

## Diagnostic Coverage Maps

### 1. Benzophenone ($\text{C}_{13}\text{H}_{10}\text{O}$, 66 DOFs, $G_{16}$ Fundamental Domain)
![Benzophenone Diagnostics](figures/benzophenone_sampling_diagnostics.png)

### 2. 8-Methoxypsoralen ($\text{C}_{12}\text{H}_8\text{O}_4$, 66 DOFs, $G_6$ Fundamental Domain)
![8-Methoxypsoralen Diagnostics](figures/methoxsalen_sampling_diagnostics.png)

### 3. Thioxanthone ($\text{C}_{13}\text{H}_8\text{OS}$, 63 DOFs, $G_4$ Fundamental Domain)
![Thioxanthone Diagnostics](figures/thioxanthone_sampling_diagnostics.png)

### 4. Methylene Blue⁺ ($[\text{C}_{16}\text{H}_{18}\text{N}_3\text{S}]^+$, 108 DOFs, $G_{1296}$ Fundamental Domain)
![Methylene Blue+ Diagnostics](figures/methylene_blue_sampling_diagnostics.png)

---

## Sampling & Symmetry Architecture (How Each 12,000-Point Set Is Built)

Because 63–108 internal DOFs contain $2,000\text{–}5,778$ bilinear mode–mode pairs and multiple competing spin/orbital configurations, naive ground-state MD leaves large excited-state holes. Each molecule's 12,000-point dataset is constructed from **~28,600–29,900 clash-free, covalent-topology-verified candidates** across five complementary strata using fast `GFN2-xTB` surrogates:

1. **Exact Feasible CNPI Dirichlet Fundamental-Domain Folding:**
   - **Benzophenone ($G_{16}$):** Two $180^\circ$ phenyl flips ($2 \times 2$) $\times$ diaryl ring swap ($\times 2$) $\times$ spatial inversion $E^*$ ($\times 2$).
   - **8-Methoxypsoralen ($G_6$):** Three proper cyclic $-\text{CH}_3$ rotations $\{I, (123), (132)\}$ (parity $+1$) plus three odd $-\text{CH}_3$ transpositions paired with spatial inversion $\{(12)^*, (23)^*, (13)^*\}$ (parity $-1$), **strictly preserving tetrahedral methyl chirality**.
   - **Thioxanthone ($G_4$):** Left–right fused-benzo exchange $\{E, P_{\text{LR}}\}$ $\times$ spatial inversion $\{I, E^*\}$ ($C_{2v}(\text{M})$ molecular symmetry group).
   - **Methylene Blue⁺ ($G_{1296} = G_{16} \ltimes C_3^4$):** Two $180^\circ$ $-\text{N(CH}_3)_2$ TICT flips ($2 \times 2$) $\times$ left–right phenothiazinium exchange ($\times 2$) $\times$ chirality-preserving spatial inversion $J^*$ ($\times 2$) $\ltimes$ four independent cyclic $-\text{CH}_3$ rotors ($3^4 = 81$), strictly preserving the tetrahedral chirality of all four methyl carbons while folding all `1,296` equivalent nuclear configurations into one canonical Dirichlet cell.
   - Vectorized batch SVD maps every candidate into the unique Dirichlet cell closest in proper $SO(3)$ Kabsch RMSD to a symmetry-broken `S0_min` template.

2. **Fiber-Bundle LAC Grids $\times$ Local Randomized Sobol-Wigner Clouds (`lac_sobol_wigner` + `core_anchors`, ~3,000–3,500 points/mol):**
   - Optimizes 32–38 relaxed Large-Amplitude Coordinate (LAC) grid nodes across $S_0$ and variational $T_1$, computes **26–31 local full-dimensional Hessians** (63–108 DOFs), projects out soft torsional/butterfly modes ($< 125\text{–}165\text{ cm}^{-1}$) to avoid rectilinear stretching artifacts, and samples DOF-scaled multi-shell **randomized Sobol quasi-Monte Carlo Wigner** distributions.

3. **Systematic 1D All-Mode & 2D 105-Pair Vibronic Coupling Stencils (`vibronic_stencils`, ~2,200–2,600 points/mol):**
   - Full 1D sweeps along all stiff modes around 5 key anchors + $4 \times 4$ 2D bilinear grids across all $\binom{15}{2} = 105$ pairs of the **15 programmatically ranked photophysical tuning/coupling modes** on $S_0$ and $T_1$.

4. **$\pi\pi^*$, Charge-Transfer, & Type I Radical Surrogates (`pipi_ct_surrogates`, ~1,600–1,800 points/mol):**
   - Optimizations, Hessians, Sobol-Wigner clouds, and multi-temperature Langevin MD on variational **quintet (`uhf=4`)**, **one-electron reduced (`charge - 1, uhf=1`)**, **one-electron oxidized (`charge + 1, uhf=1`)**, and **site-localized ${}^3\pi\pi^*$/TICT** surfaces (including the biological Type I photoreduced neutral semiquinone radical `MB•` and folded Leuco-like `MB•` states in Methylene Blue⁺).

5. **Multi-Dimensional Crossing-Seam Slices & Geodesic Pathways (`seam_slices_geodesics`, ~2,000–2,200 points/mol):**
   - ~64–78 relaxed 3D seam-slice backbone nodes sweeping torsions/butterfly folding $\times$ bond stretches $\times$ pyramidalization/puckering, dressed with local Sobol stencils and 23–28 `geodesic-interpolate` reaction pathways.

6. **Multi-Temperature Langevin MD & 2D Well-Tempered Metadynamics (`md_metadynamics`, ~2,500–2,600 points/mol):**
   - 16 parallel trajectories across $S_0$, $T_1$, quintet, and open-shell radical surfaces, including 2D Well-Tempered Metadynamics to sample high-energy anharmonic valleys up to ~5.4–6.2 eV.

7. **Stratified CNPI-FPS & 20-Wave Depth-Bounded MST (`max_depth = 20`):**
   - Exact CNPI-invariant Farthest-Point Sampling selects 12,000 energy-screened geometries per molecule.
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
│   ├── thioxanthone/
│   │   ├── thioxanthone_12000_mst_aligned.xyz         # Extended XYZ (12,000 G4-unique frames)
│   │   ├── thioxanthone_pes_dataset.h5                # Compressed HDF5 archive
│   │   ├── mst_orbital_propagation_schedule.csv       # 20-wave HPC job schedule & CVs
│   │   ├── skeletal_anchors_16.json
│   │   └── skeletal_anchors_16.pdb
│   └── methylene_blue/
│       ├── methylene_blue_12000_mst_aligned.xyz       # Extended XYZ (12,000 G1296-unique frames, charge=+1)
│       ├── methylene_blue_pes_dataset.h5              # Compressed HDF5 archive
│       ├── mst_orbital_propagation_schedule.csv       # 20-wave HPC job schedule & CVs
│       ├── skeletal_anchors_16.json
│       └── skeletal_anchors_16.pdb
├── figures/
│   ├── photosensitizers_2d_overview.png               # 2D ACS 1996 chemical structures (all 4 molecules)
│   ├── benzophenone_sampling_diagnostics.png          # 6-panel diagnostics (Benzophenone)
│   ├── methoxsalen_sampling_diagnostics.png           # 6-panel diagnostics (8-Methoxypsoralen)
│   ├── thioxanthone_sampling_diagnostics.png          # 6-panel diagnostics (Thioxanthone)
│   └── methylene_blue_sampling_diagnostics.png        # 6-panel diagnostics (Methylene Blue+)
└── scripts/
    ├── inspect_database.py                            # Unified multi-molecule verifier & summary CLI
    ├── benzophenone/                                  # 4-stage G16 pipeline for Benzophenone
    ├── methoxsalen_8mop/                              # 4-stage G6 pipeline for 8-Methoxypsoralen
    ├── thioxanthone/                                  # 4-stage G4 pipeline for Thioxanthone
    └── methylene_blue/                                # 4-stage G1296 pipeline for Methylene Blue+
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
        charge = int(hf.attrs.get("charge", mol.get("charge", 0)))
    print(f"{mol['name']} (charge={charge:+d}): {len(coords):,} geometries across {sched['mst_depth'].max()} waves")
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
4. Tatchen, J.; Marian, C. M. *Phys. Chem. Chem. Phys.* **2006**, *8*, 2133–2144; Serrano-Andrés, L.; Merchán, M. *J. Photochem. Photobiol. C* **2009**, *10*, 21–32.
5. Rai-Constapel, V.; Villnow, T.; Perun, S.; Marian, C. M.; Gilch, P. *J. Phys. Chem. A* **2013**, *117*, 3935–3944; Mundt, R.; Villnow, T.; Ziegenbein, C. T.; Gilch, P.; Marian, C. M.; Rai-Constapel, V. *Phys. Chem. Chem. Phys.* **2016**, *18*, 6637–6647.
6. Tardivo, J. P. *et al.* *Methylene blue in photodynamic therapy: From basic mechanisms to clinical applications*. *Photodiagnosis Photodyn. Ther.* **2005**, *2*, 175–191 (`10.1016/s1572-1000(05)00097-9`); Nogueira, J. J.; Oppel, M.; González, L. *Angew. Chem. Int. Ed.* **2015**, *54*, 4375–4378.
7. Zhu, X.; Thompson, K. C.; Martínez, T. J. *Geodesic interpolation for reaction pathways*. *J. Chem. Phys.* **2019**, *150*, 164103.
8. Bannwarth, C.; Ehlert, S.; Grimme, S. *GFN2-xTB*. *J. Chem. Theory Comput.* **2019**, *15*, 1652–1671.
