"""Stage 1: Exact G16 CNPI Symmetry Group, Relaxed (tau1, tau2) LAC Grids,
Spin/Charge (pipi*/CT) Surrogates, and 3D Crossing-Seam Slice Backbones.

Runs parallel L-BFGS-B optimizations across CPU cores (OMP_NUM_THREADS=1 per worker)
to construct ~128 relaxed backbone geometries spanning Benzophenone's G16 wedge.
"""

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time
import numpy as np
from scipy.optimize import minimize
from rdkit import Chem
from rdkit.Chem import AllChem
from ase.units import Bohr, Hartree
from tblite.interface import Calculator


def build_benzophenone_g16_topology():
    """Builds 3D Benzophenone, canonical atom indices, and exact G8/G16 symmetry tables."""
    mol = Chem.AddHs(Chem.MolFromSmiles("O=C(c1ccccc1)c1ccccc1"))
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    AllChem.EmbedMolecule(mol, params)
    AllChem.MMFFOptimizeMolecule(mol, mmffVariant="MMFF94s")

    nums = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=int)
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    pos0 = np.array(mol.GetConformer().GetPositions(), dtype=float)

    o_idx = next(a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 8)
    c_carb = mol.GetAtomWithIdx(o_idx).GetNeighbors()[0].GetIdx()
    ipso = [n.GetIdx() for n in mol.GetAtomWithIdx(c_carb).GetNeighbors() if n.GetIdx() != o_idx]

    def trace_phenyl(ipso_idx):
        ring_info = mol.GetRingInfo().AtomRings()
        ring_set = next(set(r) for r in ring_info if ipso_idx in r)
        orthos = sorted(n.GetIdx() for n in mol.GetAtomWithIdx(ipso_idx).GetNeighbors() if n.GetIdx() in ring_set)
        o_a, o_b = orthos
        m_a = next(n.GetIdx() for n in mol.GetAtomWithIdx(o_a).GetNeighbors() if n.GetIdx() in ring_set and n.GetIdx() != ipso_idx)
        para = next(n.GetIdx() for n in mol.GetAtomWithIdx(m_a).GetNeighbors() if n.GetIdx() in ring_set and n.GetIdx() != o_a)
        m_b = next(n.GetIdx() for n in mol.GetAtomWithIdx(para).GetNeighbors() if n.GetIdx() in ring_set and n.GetIdx() != m_a)
        carbons = [ipso_idx, o_a, m_a, para, m_b, o_b]
        hs = [
            next(n.GetIdx() for n in mol.GetAtomWithIdx(c_i).GetNeighbors() if n.GetAtomicNum() == 1)
            for c_i in carbons[1:]
        ]
        return carbons, hs

    r1_c, r1_h = trace_phenyl(ipso[0])
    r2_c, r2_h = trace_phenyl(ipso[1])

    n_atoms = len(nums)
    ident = np.arange(n_atoms, dtype=int)

    def make_flip(rc, rh):
        p = ident.copy()
        p[rc[1]], p[rc[5]] = rc[5], rc[1]
        p[rc[2]], p[rc[4]] = rc[4], rc[2]
        p[rh[0]], p[rh[4]] = rh[4], rh[0]
        p[rh[1]], p[rh[3]] = rh[3], rh[1]
        return p

    flip1 = make_flip(r1_c, r1_h)
    flip2 = make_flip(r2_c, r2_h)
    swap_rings = ident.copy()
    for c1, c2 in zip(r1_c, r2_c):
        swap_rings[c1], swap_rings[c2] = c2, c1
    for h1, h2 in zip(r1_h, r2_h):
        swap_rings[h1], swap_rings[h2] = h2, h1

    perms_g8 = []
    for f1 in (ident, flip1):
        for f2 in (ident, flip2):
            for sr in (ident, swap_rings):
                p = sr[f2[f1]]
                assert np.all(nums[p] == nums)
                perms_g8.append(p)
    perms_g8 = np.array(perms_g8, dtype=int)

    topo = {
        "o_idx": int(o_idx),
        "c_carb": int(c_carb),
        "r1_c": [int(x) for x in r1_c],
        "r1_h": [int(x) for x in r1_h],
        "r2_c": [int(x) for x in r2_c],
        "r2_h": [int(x) for x in r2_h],
        "symbols": symbols,
        "nums": nums.tolist(),
        "perms_g8": perms_g8.tolist(),
    }
    return nums, symbols, pos0, topo


def kabsch_align(P, Q):
    """Proper SO(3) Kabsch alignment of P onto Q (no improper reflections)."""
    q_mean = Q.mean(axis=0, keepdims=True)
    P_c = P - P.mean(axis=0, keepdims=True)
    Q_c = Q - q_mean
    H = P_c.T @ Q_c
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = U @ np.diag([1.0, 1.0, d]) @ Vt
    aligned = P_c @ R + q_mean
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - Q) ** 2, axis=1))))
    return aligned, rmsd


def make_asymmetric_g16_template(pos_s0, topo):
    """Creates a fixed asymmetric reference template from S0_min_P with trivial G16 stabilizer."""
    ref = pos_s0 - pos_s0.mean(axis=0, keepdims=True)
    ref_asym = ref.copy()
    # Infinitesimal deterministic tie-breakers breaking C2 swap and local mirror planes
    ref_asym[topo["r1_c"][0]] += np.array([1.2e-3, -0.7e-3, 0.5e-3])
    ref_asym[topo["r1_c"][1]] += np.array([-0.9e-3, 1.1e-3, -0.6e-3])
    ref_asym[topo["r2_c"][1]] += np.array([0.4e-3, -0.8e-3, 1.3e-3])
    ref_asym -= ref_asym.mean(axis=0, keepdims=True)
    return ref, ref_asym


def canonicalize_g16(pos, ref_s0, ref_asym, perms_g8):
    """Maps pos into the exact G16 = G8 x {+1, -1} Dirichlet fundamental domain around S0_min_P."""
    best_rmsd = 1e30
    best_cand = None
    p_centered = pos - pos.mean(axis=0, keepdims=True)
    for parity in (1.0, -1.0):
        p_par = parity * p_centered
        for perm in perms_g8:
            p_perm = p_par[perm]
            _, r_tie = kabsch_align(p_perm, ref_asym)
            if r_tie < best_rmsd:
                best_rmsd = r_tie
                best_cand = p_perm
    aligned_to_s0, _ = kabsch_align(best_cand, ref_s0)
    return aligned_to_s0


def calc_dihedral_rad(p0, p1, p2, p3):
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1_u = b1 / (np.linalg.norm(b1) + 1e-15)
    v = b0 - np.dot(b0, b1_u) * b1_u
    w = b2 - np.dot(b2, b1_u) * b1_u
    return np.arctan2(np.dot(np.cross(b1_u, v), w), np.dot(v, w))


def compute_cvs(pos, topo):
    """Computes photophysical collective variables including ring-BLA asymmetry."""
    o = pos[topo["o_idx"]]
    c = pos[topo["c_carb"]]
    i1 = pos[topo["r1_c"][0]]
    i2 = pos[topo["r2_c"][0]]
    o1a = pos[topo["r1_c"][1]]
    o2a = pos[topo["r2_c"][1]]

    v_co = o - c
    r_co = float(np.linalg.norm(v_co))
    v_c1 = i1 - c
    v_c2 = i2 - c
    r_cc1 = float(np.linalg.norm(v_c1))
    r_cc2 = float(np.linalg.norm(v_c2))

    cos_ccc = np.clip(np.dot(v_c1, v_c2) / (r_cc1 * r_cc2 + 1e-15), -1.0, 1.0)
    ang_ccc = float(np.degrees(np.arccos(cos_ccc)))

    n_plane = np.cross(v_c1, v_c2)
    sin_pyr = np.clip(np.dot(v_co / (r_co + 1e-15), n_plane / (np.linalg.norm(n_plane) + 1e-15)), -1.0, 1.0)
    pyr_signed = float(np.degrees(np.arcsin(sin_pyr)))

    t1_mod = ((np.degrees(calc_dihedral_rad(o, c, i1, o1a)) + 90.0) % 180.0) - 90.0
    t2_mod = ((np.degrees(calc_dihedral_rad(o, c, i2, o2a)) + 90.0) % 180.0) - 90.0

    # Ring C-C bond-length span & inter-ring asymmetry (detects 3pipi* / CT ring localization!)
    r1_bonds = [np.linalg.norm(pos[topo["r1_c"][k]] - pos[topo["r1_c"][(k + 1) % 6]]) for k in range(6)]
    r2_bonds = [np.linalg.norm(pos[topo["r2_c"][k]] - pos[topo["r2_c"][(k + 1) % 6]]) for k in range(6)]
    ring_bla_max = float(max(max(r1_bonds) - min(r1_bonds), max(r2_bonds) - min(r2_bonds)))
    ring_size_asym = float(abs(np.mean(r1_bonds) - np.mean(r2_bonds)))

    ortho_indices = [topo["r1_c"][1], topo["r1_c"][5], topo["r2_c"][1], topo["r2_c"][5]]
    r_o_ortho_min = float(min(np.linalg.norm(pos[idx] - o) for idx in ortho_indices))

    return {
        "r_CO": r_co,
        "r_CC_mean": 0.5 * (r_cc1 + r_cc2),
        "r_CC_diff": abs(r_cc1 - r_cc2),
        "ang_CCC": ang_ccc,
        "pyr_deg": abs(pyr_signed),
        "pyr_signed": pyr_signed,
        "tau1_mod": float(t1_mod),
        "tau2_mod": float(t2_mod),
        "tau1_abs": abs(float(t1_mod)),
        "tau2_abs": abs(float(t2_mod)),
        "ring_bla_max": ring_bla_max,
        "ring_size_asym": ring_size_asym,
        "r_O_ortho_min": r_o_ortho_min,
    }


class FastXTBCalc:
    """Reusable tblite GFN2-xTB calculator in Angstrom / eV units with clean context reset on SCC retry."""

    def __init__(self, nums, pos_init, charge=0, uhf=0):
        self.nums = np.asarray(nums, dtype=int)
        self.charge = int(charge)
        self.uhf = int(uhf)
        self._init_calc(pos_init, temp_ha=9.500e-4, damp=0.35, max_iter=300)

    def _init_calc(self, pos_ang, temp_ha=9.500e-4, damp=0.35, max_iter=300):
        self.calc = Calculator("GFN2-xTB", self.nums, np.asarray(pos_ang, dtype=float) / Bohr, charge=self.charge, uhf=self.uhf)
        self.calc.set("verbosity", 0)
        self.calc.set("temperature", temp_ha)
        self.calc.set("mixer-damping", damp)
        self.calc.set("max-iter", max_iter)
        self._res = None

    def eval(self, pos_ang):
        p_arr = np.asarray(pos_ang, dtype=float)
        try:
            self.calc.update(positions=p_arr / Bohr)
            if self._res is None:
                self._res = self.calc.singlepoint()
            else:
                try:
                    self._res = self.calc.singlepoint(self._res)
                except Exception:
                    self._init_calc(p_arr, temp_ha=9.500e-4, damp=0.35, max_iter=300)
                    self._res = self.calc.singlepoint()
        except Exception:
            # Re-instantiate Calculator to clear tblite sticky C error context, using Fermi smearing
            converged = False
            for temp_ha, damp in ((4.0e-3, 0.22), (9.5e-3, 0.12)):
                try:
                    self._init_calc(p_arr, temp_ha=temp_ha, damp=damp, max_iter=500)
                    self._res = self.calc.singlepoint()
                    converged = True
                    break
                except Exception:
                    continue
            if not converged or self._res is None:
                self._init_calc(p_arr, temp_ha=9.500e-4, damp=0.35, max_iter=300)
                raise RuntimeError("GFN2-xTB SCC failed even with fresh context & Fermi smearing")
            e_ev = float(self._res.get("energy")) * Hartree
            g_ev_ang = np.array(self._res.get("gradient"), dtype=float) * (Hartree / Bohr)
            # Reset standard electronic temperature for subsequent normal steps
            self._init_calc(p_arr, temp_ha=9.500e-4, damp=0.35, max_iter=300)
            return e_ev, g_ev_ang

        e_ev = float(self._res.get("energy")) * Hartree
        g_ev_ang = np.array(self._res.get("gradient"), dtype=float) * (Hartree / Bohr)
        return e_ev, g_ev_ang


def restraint_energy(pos, topo, restraints):
    if not restraints:
        return 0.0
    cvs = compute_cvs(pos, topo)
    e_r = 0.0
    if "r_CO" in restraints:
        t, k = restraints["r_CO"]
        e_r += 0.5 * k * (cvs["r_CO"] - t) ** 2
    if "pyr_signed" in restraints:
        t, k = restraints["pyr_signed"]
        e_r += 0.5 * k * (cvs["pyr_signed"] - t) ** 2
    if "ang_CCC" in restraints:
        t, k = restraints["ang_CCC"]
        e_r += 0.5 * k * (cvs["ang_CCC"] - t) ** 2
    if "tau1" in restraints:
        t_deg, k = restraints["tau1"]
        phi = calc_dihedral_rad(pos[topo["o_idx"]], pos[topo["c_carb"]], pos[topo["r1_c"][0]], pos[topo["r1_c"][1]])
        e_r += 0.5 * k * (np.sin(phi - np.radians(t_deg)) ** 2)
    if "tau2" in restraints:
        t_deg, k = restraints["tau2"]
        phi = calc_dihedral_rad(pos[topo["o_idx"]], pos[topo["c_carb"]], pos[topo["r2_c"][0]], pos[topo["r2_c"][1]])
        e_r += 0.5 * k * (np.sin(phi - np.radians(t_deg)) ** 2)
    if "r_O_ortho1" in restraints:
        t, k = restraints["r_O_ortho1"]
        d = np.linalg.norm(pos[topo["r1_c"][1]] - pos[topo["o_idx"]])
        e_r += 0.5 * k * (d - t) ** 2
    if "ring1_expand" in restraints:
        # Drives single-ring pi-pi* localization on Ring 1 while Ring 2 relaxes freely
        t, k = restraints["ring1_expand"]
        for m in range(6):
            d = np.linalg.norm(pos[topo["r1_c"][m]] - pos[topo["r1_c"][(m + 1) % 6]])
            e_r += 0.5 * k * (d - t) ** 2
    return float(e_r)


def restraint_grad(pos, topo, restraints, eps=1e-5):
    g = np.zeros_like(pos)
    if not restraints:
        return g
    active_atoms = set([topo["o_idx"], topo["c_carb"], topo["r1_c"][0], topo["r2_c"][0], topo["r1_c"][1], topo["r2_c"][1]])
    if "ring1_expand" in restraints:
        active_atoms.update(topo["r1_c"])
    p_work = pos.copy()
    for idx in active_atoms:
        for xyz in range(3):
            orig = p_work[idx, xyz]
            p_work[idx, xyz] = orig + eps
            ep = restraint_energy(p_work, topo, restraints)
            p_work[idx, xyz] = orig - eps
            em = restraint_energy(p_work, topo, restraints)
            p_work[idx, xyz] = orig
            g[idx, xyz] = (ep - em) / (2.0 * eps)
    return g


def _worker_optimize(task):
    """Worker entrypoint for parallel L-BFGS-B optimization."""
    os.environ["OMP_NUM_THREADS"] = "1"
    name, group_tag, nums, pos_seed, topo, charge, uhf, restraints, maxiter, desc = task
    calc = FastXTBCalc(nums, pos_seed, charge=charge, uhf=uhf)

    def obj(x):
        p = x.reshape(-1, 3)
        # Reject wild L-BFGS-B line-search overshoots cleanly so optimizer backtracks
        if np.max(np.linalg.norm(p - pos_seed, axis=1)) > 2.5:
            return 1e6, (p - pos_seed).ravel()
        try:
            e_qm, g_qm = calc.eval(p)
        except Exception:
            return 1e6, (p - pos_seed).ravel()
        if restraints:
            return e_qm + restraint_energy(p, topo, restraints), (g_qm + restraint_grad(p, topo, restraints)).ravel()
        return e_qm, g_qm.ravel()

    res = minimize(obj, pos_seed.ravel(), method="L-BFGS-B", jac=True, options={"maxiter": maxiter, "gtol": 3e-4, "ftol": 1e-9})
    p_opt = res.x.reshape(-1, 3)
    p_opt -= p_opt.mean(axis=0, keepdims=True)
    return {
        "name": name,
        "group": group_tag,
        "charge_opt": charge,
        "uhf_opt": uhf,
        "description": desc,
        "pos_raw": p_opt,
        "nit": int(res.nit),
    }


def main():
    t0 = time.time()
    repo_root = Path(__file__).resolve().parent.parent.parent
    data_dir = repo_root / "data" / "benzophenone"
    work_dir = repo_root / "scratch_work_bzp"
    data_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    nums, symbols, pos0, topo = build_benzophenone_g16_topology()
    perms_g8 = np.array(topo["perms_g8"], dtype=int)

    # First optimize S0_min and T1_min to serve as clean starting seeds and G16 reference
    s0_res = _worker_optimize(("S0_min", "stationary", nums, pos0, topo, 0, 0, None, 250, "Unconstrained S0 global minimum"))
    pos_s0 = s0_res["pos_raw"]
    ref_s0, ref_asym = make_asymmetric_g16_template(pos_s0, topo)

    t1_res = _worker_optimize(("T1_min", "stationary", nums, pos_s0, topo, 0, 2, None, 250, "Unconstrained variational T1(3npi*) minimum"))
    pos_t1 = canonicalize_g16(t1_res["pos_raw"], ref_s0, ref_asym, perms_g8)

    tasks = []

    # A. Core Spin/Charge (pipi* & CT) Surrogates & Stationary Prototypes (12 tasks)
    core_specs = [
        ("Quintet_min", "surrogate_min", pos_t1, 0, 4, None, 220, "Variational Quintet (uhf=4, npi*+pipi* quinoidal ring)"),
        ("Quintet_ring1_loc", "surrogate_min", pos_t1, 0, 4, {"ring1_expand": (1.435, 30.0)}, 220, "Single-ring localized pipi* symmetry-broken anchor"),
        ("T1_ring1_loc", "surrogate_min", pos_t1, 0, 2, {"ring1_expand": (1.430, 35.0), "r_CO": (1.235, 30.0)}, 220, "T2(3pipi*) benzene-localized triplet prototype"),
        ("Ketyl_anion_min", "surrogate_min", pos_t1, -1, 1, None, 220, "Ketyl radical anion (Ph2CO.-) CT acceptor anchor"),
        ("Radical_cation_min", "surrogate_min", pos_s0, +1, 1, None, 220, "Radical cation (Ph2CO.+) CT donor anchor"),
        ("CT_ring_asym_perp", "surrogate_min", pos_t1, -1, 1, {"tau1": (5.0, 6.0), "tau2": (88.0, 6.0), "ring1_expand": (1.425, 25.0)}, 200, "Perpendicular TICT Ph(.+)->CO(.-) prototype"),
        ("TS_S0_planar", "stationary", pos_s0, 0, 0, {"tau1": (0.0, 8.0), "tau2": (0.0, 8.0)}, 200, "Planar (0,0) steric saddle prototype"),
        ("TS_S0_perp", "stationary", pos_s0, 0, 0, {"tau1": (4.0, 8.0), "tau2": (88.0, 8.0)}, 200, "Geared perpendicular phenyl-rotation TS"),
        ("TS_S0_antigeared", "stationary", pos_s0, 0, 0, {"tau1": (-32.0, 8.0), "tau2": (32.0, 8.0)}, 200, "Antigeared (-32,+32) S0 conformation"),
        ("ISC_doorway_S1T2", "seam_core", pos_t1, 0, 2, {"r_CO": (1.295, 45.0), "pyr_signed": (12.0, 0.005), "tau1": (18.0, 4.0), "tau2": (28.0, 4.0)}, 200, "S1(1npi*)/T2(3pipi*) El-Sayed doorway"),
        ("ISC_pyramidal_S1T1", "seam_core", pos_t1, 0, 2, {"r_CO": (1.360, 45.0), "pyr_signed": (26.0, 0.006)}, 200, "Pyramidalized S1/T1 crossing prototype"),
        ("MECI_S1S0_pyr_twist", "seam_core", pos_t1, 0, 2, {"r_CO": (1.455, 55.0), "pyr_signed": (39.0, 0.007), "tau1": (12.0, 5.0), "tau2": (78.0, 5.0)}, 200, "Pyramidalized + twisted S1/S0 MECI prototype"),
    ]
    for nm, grp, sd, chg, uhf_v, rst, mit, dsc in core_specs:
        tasks.append((nm, grp, nums, sd, topo, chg, uhf_v, rst, mit, dsc))

    # B. Symmetry-Unique (tau1, tau2) LAC Relaxed Grids on S0 (18 nodes) and T1 (18 nodes)
    # Fundamental G16 torsional wedge: tau2 in {10, 30, 50, 70, 86}, tau1 in [-tau2, +tau2]
    lac_pairs = [
        (8.0, 8.0),
        (-25.0, 25.0), (0.0, 25.0), (25.0, 25.0),
        (-45.0, 45.0), (-20.0, 45.0), (10.0, 45.0), (45.0, 45.0),
        (-65.0, 65.0), (-35.0, 65.0), (0.0, 65.0), (35.0, 65.0), (65.0, 65.0),
        (-85.0, 85.0), (-50.0, 85.0), (-15.0, 85.0), (20.0, 85.0), (55.0, 85.0), (85.0, 85.0),
    ]  # 19 symmetry-distinct (tau1, tau2) nodes per manifold = 38 LAC grid nodes!
    for idx_l, (t1_d, t2_d) in enumerate(lac_pairs):
        rst_l = {"tau1": (t1_d, 6.5), "tau2": (t2_d, 6.5)}
        tasks.append((
            f"LAC_S0_{idx_l:02d}_{int(t1_d)}_{int(t2_d)}",
            "lac_S0",
            nums,
            pos_s0,
            topo,
            0,
            0,
            rst_l,
            160,
            f"S0 relaxed torsional grid ({t1_d:.0f}, {t2_d:.0f})",
        ))
        tasks.append((
            f"LAC_T1_{idx_l:02d}_{int(t1_d)}_{int(t2_d)}",
            "lac_T1",
            nums,
            pos_t1,
            topo,
            0,
            2,
            rst_l,
            160,
            f"T1 relaxed torsional grid ({t1_d:.0f}, {t2_d:.0f})",
        ))

    # C. Multi-Dimensional Crossing-Seam Slices (72 nodes across torsions x r_CO x pyr + 6 ortho-attack)
    seam_torsions = [
        (20.0, 25.0),
        (0.0, 5.0),
        (-28.0, 28.0),
        (12.0, 55.0),
        (10.0, 85.0),
        (50.0, 85.0),
    ]
    # Slice 1: S1/T2 & T2/T1 ISC region (r_CO in {1.28, 1.33}, pyr in {0, 14, 24}) -> 36 nodes
    s_idx = 0
    for t1_d, t2_d in seam_torsions:
        for r_co_t in (1.285, 1.335):
            for pyr_t in (0.0, 14.0, 25.0):
                rst_s = {"tau1": (t1_d, 5.0), "tau2": (t2_d, 5.0), "r_CO": (r_co_t, 50.0), "pyr_signed": (pyr_t, 0.006)}
                tasks.append((
                    f"Seam_ISC_{s_idx:02d}",
                    "seam_slice_ISC",
                    nums,
                    pos_t1,
                    topo,
                    0,
                    2,
                    rst_s,
                    150,
                    f"ISC seam slice rCO={r_co_t} pyr={pyr_t} tau=({t1_d:.0f},{t2_d:.0f})",
                ))
                s_idx += 1

    # Slice 2: S1/T1 & S1/S0 stretched/pyramidalized MECI region (r_CO in {1.39, 1.46, 1.54}, pyr in {30, 42}) -> 36 nodes
    m_idx = 0
    for t1_d, t2_d in seam_torsions:
        for r_co_t in (1.39, 1.46, 1.54):
            for pyr_t in (30.0, 42.0):
                rst_m = {"tau1": (t1_d, 5.0), "tau2": (t2_d, 5.0), "r_CO": (r_co_t, 65.0), "pyr_signed": (pyr_t, 0.007)}
                tasks.append((
                    f"Seam_MECI_{m_idx:02d}",
                    "seam_slice_MECI",
                    nums,
                    pos_t1,
                    topo,
                    0,
                    2,
                    rst_m,
                    150,
                    f"S1/S0 MECI slice rCO={r_co_t} pyr={pyr_t} tau=({t1_d:.0f},{t2_d:.0f})",
                ))
                m_idx += 1

    # Slice 3: 6 Closed-angle / ortho-C...O photochemical attack nodes
    for o_i, (ang_t, d_oo) in enumerate([(112.0, 2.45), (109.0, 2.30), (106.0, 2.15), (128.0, 2.85), (133.0, 3.00), (104.0, 2.05)]):
        rst_o = {"r_CO": (1.36, 45.0), "ang_CCC": (ang_t, 0.006), "r_O_ortho1": (d_oo, 15.0), "pyr_signed": (20.0, 0.004)}
        tasks.append((
            f"Seam_AngleOrtho_{o_i:02d}",
            "seam_slice_ortho",
            nums,
            pos_t1,
            topo,
            0,
            2,
            rst_o,
            150,
            f"Angle/ortho seam node angCCC={ang_t} d_O_ortho={d_oo}",
        ))

    print(f"Launching {len(tasks)} parallel restrained GFN2-xTB backbone optimizations across 4 workers...")
    with ProcessPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_worker_optimize, tasks))

    all_raw = [
        {"name": "S0_min", "group": "stationary", "charge_opt": 0, "uhf_opt": 0, "description": s0_res["description"], "pos_raw": pos_s0, "nit": s0_res["nit"]},
        {"name": "T1_min", "group": "stationary", "charge_opt": 0, "uhf_opt": 2, "description": t1_res["description"], "pos_raw": pos_t1, "nit": t1_res["nit"]},
    ] + results

    # Evaluate neutral S0 & T1 GFN2-xTB energies and canonicalize every backbone node into the G16 wedge!
    eval_s0 = FastXTBCalc(nums, pos_s0, charge=0, uhf=0)
    eval_t1 = FastXTBCalc(nums, pos_s0, charge=0, uhf=2)
    e_s0_ref, _ = eval_s0.eval(pos_s0)

    backbone_records = []
    n_skipped = 0
    for item in all_raw:
        p_can = canonicalize_g16(item["pos_raw"], ref_s0, ref_asym, perms_g8)
        try:
            es0, _ = eval_s0.eval(p_can)
            et1, _ = eval_t1.eval(p_can)
        except Exception:
            n_skipped += 1
            continue
        if (es0 - e_s0_ref > 6.5) and (et1 - e_s0_ref > 7.5):
            n_skipped += 1
            continue
        cvs = compute_cvs(p_can, topo)
        backbone_records.append({
            "name": item["name"],
            "group": item["group"],
            "charge_opt": item["charge_opt"],
            "uhf_opt": item["uhf_opt"],
            "description": item["description"],
            "pos": p_can.tolist(),
            "dE_S0_eV": round(es0 - e_s0_ref, 4),
            "dE_T1_eV": round(et1 - e_s0_ref, 4),
            "gap_T1_S0_eV": round(et1 - es0, 4),
            **{k: round(v, 4) for k, v in cvs.items()},
        })

    # Save full 130-node backbone to work_dir and core anchors JSON/PDB to data_dir
    out_backbone = work_dir / "stage1_backbone_130.json"
    with open(out_backbone, "w") as f:
        json.dump({
            "e_s0_ref_eV": e_s0_ref,
            "ref_s0": ref_s0.tolist(),
            "ref_asym": ref_asym.tolist(),
            "topology": topo,
            "backbone": backbone_records,
        }, f)

    core_subset = [r for r in backbone_records if r["group"] in ("stationary", "surrogate_min", "seam_core")]
    with open(data_dir / "skeletal_anchors_14.json", "w") as f:
        json.dump({"e_s0_ref_eV": e_s0_ref, "topology": topo, "anchors": core_subset}, f, indent=2)

    print(f"Stage 1 completed: {len(backbone_records)} G16-canonicalized backbone nodes ({len(core_subset)} core anchors) in {time.time() - t0:.2f} s")
    for r in core_subset:
        print(
            f"  {r['name']:22s} | dE_S0={r['dE_S0_eV']:6.3f} | dE_T1={r['dE_T1_eV']:6.3f} | "
            f"rCO={r['r_CO']:.3f} | pyr={r['pyr_deg']:4.1f} | ringBLA={r['ring_bla_max']:.3f} | ringAsym={r['ring_size_asym']:.3f}"
        )


if __name__ == "__main__":
    main()
