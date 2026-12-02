"""Stage 1 (8-Methoxypsoralen / 8-MOP, C12H8O4, 66 DOFs):
Exact Chirality-Preserving G6 CNPI Symmetry Group, Methoxy/Puckering LAC Grids,
Pyrone vs. Furan pipi*/CT Spin-Charge Surrogates, and 3D Crossing-Seam Slices.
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


SMI_8MOP = "COC1=C2C(=CC3=C1OC=C3)C=CC(=O)O2"


def build_8mop_g6_topology():
    """Builds 3D 8-Methoxypsoralen, functional-group atom indices, and exact G6 CNPI operations."""
    mol = Chem.AddHs(Chem.MolFromSmiles(SMI_8MOP))
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    AllChem.EmbedMolecule(mol, params)
    AllChem.MMFFOptimizeMolecule(mol, mmffVariant="MMFF94s")

    nums = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=int)
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    pos0 = np.array(mol.GetConformer().GetPositions(), dtype=float)

    # 1. Pyrone lactone ring: O_carb (=O), C2, O_lac, C3=C4
    o_carb = next(a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 8 and a.GetDegree() == 1)
    c2_carb = mol.GetAtomWithIdx(o_carb).GetNeighbors()[0].GetIdx()
    o_lac = next(n.GetIdx() for n in mol.GetAtomWithIdx(c2_carb).GetNeighbors() if n.GetAtomicNum() == 8 and n.GetIdx() != o_carb)
    c3_pyr = next(n.GetIdx() for n in mol.GetAtomWithIdx(c2_carb).GetNeighbors() if n.GetAtomicNum() == 6)
    c4_pyr = next(n.GetIdx() for n in mol.GetAtomWithIdx(c3_pyr).GetNeighbors() if n.GetIdx() == c3_pyr or (n.GetAtomicNum() == 6 and n.GetIdx() != c2_carb))
    c8a_ar = next(n.GetIdx() for n in mol.GetAtomWithIdx(o_lac).GetNeighbors() if n.GetIdx() != c2_carb)

    # 2. Methoxy rotor: C8_ar - O_me - C_me(H3)
    ring_atoms = set().union(*mol.GetRingInfo().AtomRings())
    o_me = next(a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 8 and a.GetDegree() == 2 and a.GetIdx() not in ring_atoms)
    c_me = next(n.GetIdx() for n in mol.GetAtomWithIdx(o_me).GetNeighbors() if n.GetIdx() not in ring_atoms)
    c8_ar = next(n.GetIdx() for n in mol.GetAtomWithIdx(o_me).GetNeighbors() if n.GetIdx() in ring_atoms)
    me_hs = sorted(n.GetIdx() for n in mol.GetAtomWithIdx(c_me).GetNeighbors() if n.GetAtomicNum() == 1)
    assert len(me_hs) == 3

    # 3. Furan 5-membered ring: O_fur, C5'=C4', C7, C6
    furan_ring = next(set(r) for r in mol.GetRingInfo().AtomRings() if len(r) == 5)
    o_fur = next(i for i in furan_ring if nums[i] == 8)
    c5p_fur = next(
        n.GetIdx()
        for n in mol.GetAtomWithIdx(o_fur).GetNeighbors()
        if n.GetIdx() in furan_ring and any(nb.GetAtomicNum() == 1 for nb in n.GetNeighbors())
    )
    c4p_fur = next(n.GetIdx() for n in mol.GetAtomWithIdx(c5p_fur).GetNeighbors() if n.GetIdx() in furan_ring and n.GetIdx() != o_fur)
    c6_ar = next(n.GetIdx() for n in mol.GetAtomWithIdx(c4p_fur).GetNeighbors() if n.GetIdx() in furan_ring and n.GetIdx() != c5p_fur)
    c7_ar = next(n.GetIdx() for n in mol.GetAtomWithIdx(o_fur).GetNeighbors() if n.GetIdx() in furan_ring and n.GetIdx() != c5p_fur)

    # 4. Exact feasible G6 CNPI symmetry group preserving tetrahedral methyl chirality:
    #    3 even cyclic rotations (+1 parity) + 3 odd transpositions paired with spatial inversion E* (-1 parity)
    n_atoms = len(nums)
    ident = np.arange(n_atoms, dtype=int)
    h0, h1, h2 = me_hs

    def make_perm(mapping):
        p = ident.copy()
        for src_i, dst_i in mapping.items():
            p[src_i] = dst_i
        assert np.all(nums[p] == nums)
        return p

    # Even permutations (+1 parity)
    p_e0 = ident.copy()
    p_e1 = make_perm({h0: h1, h1: h2, h2: h0})
    p_e2 = make_perm({h0: h2, h1: h0, h2: h1})
    # Odd transpositions (-1 parity, paired with R -> -R so methyl signed volume is preserved!)
    p_o0 = make_perm({h0: h1, h1: h0})
    p_o1 = make_perm({h0: h2, h2: h0})
    p_o2 = make_perm({h1: h2, h2: h1})

    perms_g6 = np.array([p_e0, p_e1, p_e2, p_o0, p_o1, p_o2], dtype=int)
    parities_g6 = np.array([1.0, 1.0, 1.0, -1.0, -1.0, -1.0], dtype=float)

    topo = {
        "o_carb": int(o_carb),
        "c2_carb": int(c2_carb),
        "o_lac": int(o_lac),
        "c3_pyr": int(c3_pyr),
        "c4_pyr": int(c4_pyr),
        "c8a_ar": int(c8a_ar),
        "c8_ar": int(c8_ar),
        "o_me": int(o_me),
        "c_me": int(c_me),
        "me_hs": [int(x) for x in me_hs],
        "o_fur": int(o_fur),
        "c5p_fur": int(c5p_fur),
        "c4p_fur": int(c4p_fur),
        "c6_ar": int(c6_ar),
        "c7_ar": int(c7_ar),
        "symbols": symbols,
        "nums": nums.tolist(),
        "perms_g6": perms_g6.tolist(),
        "parities_g6": parities_g6.tolist(),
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


def make_asymmetric_g6_template(pos_s0, topo):
    """Creates a fixed reference template from S0_min with trivial G6 stabilizer."""
    ref = pos_s0 - pos_s0.mean(axis=0, keepdims=True)
    ref_asym = ref.copy()
    ref_asym[topo["me_hs"][0]] += np.array([1.1e-3, -0.6e-3, 0.8e-3])
    ref_asym[topo["me_hs"][1]] += np.array([-0.7e-3, 1.2e-3, -0.5e-3])
    ref_asym[topo["c_me"]] += np.array([0.0, 0.0, 1.5e-3])
    ref_asym -= ref_asym.mean(axis=0, keepdims=True)
    return ref, ref_asym


def canonicalize_g6(pos, ref_s0, ref_asym, perms_g6, parities_g6):
    """Maps pos into the exact chirality-preserving G6 Dirichlet fundamental cell around S0_min."""
    best_rmsd = 1e30
    best_cand = None
    p_centered = pos - pos.mean(axis=0, keepdims=True)
    for perm, par in zip(perms_g6, parities_g6):
        p_op = (par * p_centered)[perm]
        _, r_tie = kabsch_align(p_op, ref_asym)
        if r_tie < best_rmsd:
            best_rmsd = r_tie
            best_cand = p_op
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
    """Computes key photophysical collective variables for 8-Methoxypsoralen."""
    o_c = pos[topo["o_carb"]]
    c2 = pos[topo["c2_carb"]]
    o_lac = pos[topo["o_lac"]]
    c3 = pos[topo["c3_pyr"]]
    c4 = pos[topo["c4_pyr"]]
    c8a = pos[topo["c8a_ar"]]
    c8 = pos[topo["c8_ar"]]
    o_me = pos[topo["o_me"]]
    c_me = pos[topo["c_me"]]
    o_fur = pos[topo["o_fur"]]
    c5p = pos[topo["c5p_fur"]]
    c4p = pos[topo["c4p_fur"]]

    v_co = o_c - c2
    r_co = float(np.linalg.norm(v_co))
    r_c2_olac = float(np.linalg.norm(o_lac - c2))
    r_c3_c4 = float(np.linalg.norm(c4 - c3))
    r_c4p_c5p = float(np.linalg.norm(c4p - c5p))
    r_ome_cme = float(np.linalg.norm(c_me - o_me))

    # Carbonyl C2=O out-of-plane pyramidalization relative to (O_lac - C2 - C3) plane
    v1 = o_lac - c2
    v2 = c3 - c2
    n_plane = np.cross(v1, v2)
    sin_pyr = np.clip(np.dot(v_co / (r_co + 1e-15), n_plane / (np.linalg.norm(n_plane) + 1e-15)), -1.0, 1.0)
    pyr_signed = float(np.degrees(np.arcsin(sin_pyr)))

    # Methoxy out-of-plane dihedral phi(C8a - C8 - O_me - C_me) in [-180, 180]
    tau_ome = float(np.degrees(calc_dihedral_rad(c8a, c8, o_me, c_me)))
    # Methyl internal torsion phi(C8 - O_me - C_me - H0)
    tau_me = float(np.degrees(calc_dihedral_rad(c8, o_me, c_me, pos[topo["me_hs"][0]])))

    # Pyrone C3=C4 ring-puckering / ethylenic twist |phi(O_lac - C2 - C3 - C4)|
    pyrone_pucker = float(np.degrees(calc_dihedral_rad(o_lac, c2, c3, c4)))
    # Furan C4'=C5' puckering |phi(C7 - O_fur - C5' - C4')|
    furan_pucker = float(np.degrees(calc_dihedral_rad(pos[topo["c7_ar"]], o_fur, c5p, c4p)))

    return {
        "r_CO": r_co,
        "r_C2_Olac": r_c2_olac,
        "r_C3_C4": r_c3_c4,
        "r_C4p_C5p": r_c4p_c5p,
        "bla_pyr_fur_diff": r_c3_c4 - r_c4p_c5p,
        "r_Ome_Cme": r_ome_cme,
        "pyr_deg": abs(pyr_signed),
        "pyr_signed": pyr_signed,
        "tau_OMe_deg": tau_ome,
        "tau_OMe_abs": abs(tau_ome),
        "tau_Me_deg": tau_me,
        "pyrone_pucker_deg": abs(pyrone_pucker),
        "pyrone_pucker_signed": pyrone_pucker,
        "furan_pucker_deg": abs(furan_pucker),
        "furan_pucker_signed": furan_pucker,
    }


class FastXTBCalc:
    """Reusable tblite GFN2-xTB calculator with fresh-context Fermi retry for biradicaloid seams."""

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
    for dist_key in ("r_CO", "r_C2_Olac", "r_C3_C4", "r_C4p_C5p"):
        if dist_key in restraints:
            t, k = restraints[dist_key]
            e_r += 0.5 * k * (cvs[dist_key] - t) ** 2
    for ang_key in ("pyr_signed", "pyrone_pucker_signed", "furan_pucker_signed"):
        if ang_key in restraints:
            t, k = restraints[ang_key]
            e_r += 0.5 * k * (cvs[ang_key] - t) ** 2
    if "tau_OMe" in restraints:
        t_deg, k = restraints["tau_OMe"]
        phi = np.radians(cvs["tau_OMe_deg"])
        e_r += k * (1.0 - np.cos(phi - np.radians(t_deg)))
    if "tau_Me" in restraints:
        t_deg, k = restraints["tau_Me"]
        phi = np.radians(cvs["tau_Me_deg"])
        e_r += k * (1.0 - np.cos(3.0 * (phi - np.radians(t_deg))))
    return float(e_r)


def restraint_grad(pos, topo, restraints, eps=1e-5):
    g = np.zeros_like(pos)
    if not restraints:
        return g
    active_atoms = {
        topo["o_carb"], topo["c2_carb"], topo["o_lac"], topo["c3_pyr"], topo["c4_pyr"],
        topo["c8a_ar"], topo["c8_ar"], topo["o_me"], topo["c_me"], topo["me_hs"][0],
        topo["o_fur"], topo["c5p_fur"], topo["c4p_fur"], topo["c7_ar"],
    }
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
    os.environ["OMP_NUM_THREADS"] = "1"
    name, group_tag, nums, pos_seed, topo, charge, uhf, restraints, maxiter, desc = task
    calc = FastXTBCalc(nums, pos_seed, charge=charge, uhf=uhf)

    def obj(x):
        p = x.reshape(-1, 3)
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
    data_dir = repo_root / "data" / "methoxsalen_8mop"
    work_dir = repo_root / "scratch_work_8mop"
    data_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    nums, symbols, pos0, topo = build_8mop_g6_topology()
    perms_g6 = np.array(topo["perms_g6"], dtype=int)
    parities_g6 = np.array(topo["parities_g6"], dtype=float)

    s0_res = _worker_optimize(("S0_min", "stationary", nums, pos0, topo, 0, 0, None, 250, "Unconstrained S0 out-of-plane methoxy minimum"))
    pos_s0 = s0_res["pos_raw"]
    ref_s0, ref_asym = make_asymmetric_g6_template(pos_s0, topo)

    t1_res = _worker_optimize(("T1_min", "stationary", nums, pos_s0, topo, 0, 2, None, 250, "Unconstrained variational T1(3pipi* pyrone) minimum"))
    pos_t1 = canonicalize_g6(t1_res["pos_raw"], ref_s0, ref_asym, perms_g6, parities_g6)

    tasks = []

    # A. 13 Additional Core Stationary, Surrogate, and Seam Prototypes (15 Core Anchors total)
    core_specs = [
        ("Quintet_min", "surrogate_min", pos_t1, 0, 4, None, 220, "Variational Quintet (uhf=4, dual pyrone+furan pipi*)"),
        ("T_furan_loc", "surrogate_min", pos_t1, 0, 2, {"r_C4p_C5p": (1.465, 45.0), "r_C3_C4": (1.350, 35.0)}, 220, "Furan-localized 3pipi* (C4'=C5' elongated) triplet prototype"),
        ("T_pyrone_birad", "surrogate_min", pos_t1, 0, 2, {"r_C3_C4": (1.475, 45.0), "pyrone_pucker_signed": (22.0, 0.005)}, 220, "Pyrone C3=C4 biradicaloid [2+2]-reactive triplet prototype"),
        ("Radical_anion_min", "surrogate_min", pos_t1, -1, 1, None, 220, "Radical anion (pyrone acceptor CT surrogate)"),
        ("Radical_cation_min", "surrogate_min", pos_s0, +1, 1, None, 220, "Radical cation (furan/methoxy donor CT surrogate)"),
        ("CT_planar_OMe", "surrogate_min", pos_t1, +1, 1, {"tau_OMe": (5.0, 4.0)}, 200, "Planar conjugated methoxy-donor CT prototype"),
        ("TS_OMe_planar_syn", "stationary", pos_s0, 0, 0, {"tau_OMe": (0.0, 6.0)}, 200, "Planar syn (tau_OMe = 0 deg) torsional barrier"),
        ("TS_OMe_planar_anti", "stationary", pos_s0, 0, 0, {"tau_OMe": (180.0, 6.0)}, 200, "Planar anti (tau_OMe = 180 deg) torsional barrier"),
        ("TS_Me_eclipsed", "stationary", pos_s0, 0, 0, {"tau_Me": (0.0, 3.0)}, 200, "Eclipsed methyl internal rotation TS"),
        ("ISC_S1Tn_carbonyl", "seam_core", pos_t1, 0, 2, {"r_CO": (1.295, 45.0), "pyr_signed": (16.0, 0.005)}, 200, "S1(1pipi*)/Tn(3npi*) El-Sayed carbonyl ISC prototype"),
        ("MECI_pyrone_twist", "seam_core", pos_t1, 0, 2, {"r_C3_C4": (1.485, 45.0), "pyrone_pucker_signed": (36.0, 0.007), "pyr_signed": (24.0, 0.004)}, 200, "Pyrone C3=C4 twisted/puckered S1/S0 MECI prototype"),
        ("MECI_furan_pucker", "seam_core", pos_t1, 0, 2, {"r_C4p_C5p": (1.490, 45.0), "furan_pucker_signed": (32.0, 0.007)}, 200, "Furan C4'=C5' puckered S1/S0 MECI prototype"),
        ("MECI_lactone_open", "seam_core", pos_t1, 0, 2, {"r_C2_Olac": (1.680, 40.0), "r_CO": (1.190, 25.0), "pyr_signed": (28.0, 0.005)}, 200, "Lactone C2-O1 ring-opening S1/S0 MECI prototype"),
    ]
    for nm, grp, sd, chg, uhf_v, rst, mit, dsc in core_specs:
        tasks.append((nm, grp, nums, sd, topo, chg, uhf_v, rst, mit, dsc))

    # B. Symmetry-Unique Methoxy Torsion + Ring-Puckering LAC Grids on S0 (18 nodes) & T1 (18 nodes)
    # Under G6 (E* maps -tau_OMe <-> +tau_OMe), fundamental methoxy domain is tau_OMe in [0, 180] deg!
    ome_angles = [8.0, 28.0, 48.0, 68.0, 88.0, 108.0, 128.0, 148.0, 170.0]
    for i_om, om_deg in enumerate(ome_angles):
        for p_idx, p_uck in enumerate((0.0, 15.0)):
            rst_l = {"tau_OMe": (om_deg, 5.0)}
            if p_uck > 0:
                rst_l["pyrone_pucker_signed"] = (p_uck, 0.004)
            tasks.append((
                f"LAC_S0_{i_om:02d}_{p_idx}",
                "lac_S0",
                nums,
                pos_s0,
                topo,
                0,
                0,
                rst_l,
                160,
                f"S0 relaxed LAC tau_OMe={om_deg:.0f} pucker={p_uck:.0f}",
            ))
            tasks.append((
                f"LAC_T1_{i_om:02d}_{p_idx}",
                "lac_T1",
                nums,
                pos_t1,
                topo,
                0,
                2,
                rst_l,
                160,
                f"T1 relaxed LAC tau_OMe={om_deg:.0f} pucker={p_uck:.0f}",
            ))

    # C. 75 Multi-Dimensional Crossing-Seam Slice Nodes across all 4 Photochemical Channels
    # 1) Carbonyl S1/Tn ISC slices: 5 tau_OMe x 2 r_CO x 3 pyr = 30 nodes
    idx_s = 0
    for om_d in (15.0, 55.0, 95.0, 135.0, 170.0):
        for r_co_t in (1.275, 1.335):
            for pyr_t in (0.0, 15.0, 28.0):
                rst_s = {"tau_OMe": (om_d, 4.0), "r_CO": (r_co_t, 50.0), "pyr_signed": (pyr_t, 0.006)}
                tasks.append((f"Seam_ISC_{idx_s:02d}", "seam_slice_ISC", nums, pos_t1, topo, 0, 2, rst_s, 150, f"ISC slice rCO={r_co_t} pyr={pyr_t} OMe={om_d}"))
                idx_s += 1

    # 2) Pyrone C3=C4 twist/stretch MECI slices: 3 tau_OMe x 3 r_C3C4 x 2 pucker = 18 nodes
    idx_p = 0
    for om_d in (25.0, 90.0, 155.0):
        for rc34_t in (1.43, 1.48, 1.53):
            for pck_t in (20.0, 36.0):
                rst_p = {"tau_OMe": (om_d, 4.0), "r_C3_C4": (rc34_t, 50.0), "pyrone_pucker_signed": (pck_t, 0.006)}
                tasks.append((f"Seam_Pyrone_{idx_p:02d}", "seam_slice_pyrone", nums, pos_t1, topo, 0, 2, rst_p, 150, f"Pyrone MECI slice r34={rc34_t} pck={pck_t}"))
                idx_p += 1

    # 3) Furan C4'=C5' pucker/stretch MECI & triplet slices: 3 tau_OMe x 3 r_C4pC5p x 2 pucker = 18 nodes (keep 15)
    idx_f = 0
    for om_d in (30.0, 95.0, 160.0):
        for rc45_t in (1.43, 1.49):
            for fpck_t in (16.0, 30.0):
                rst_f = {"tau_OMe": (om_d, 4.0), "r_C4p_C5p": (rc45_t, 50.0), "furan_pucker_signed": (fpck_t, 0.006)}
                tasks.append((f"Seam_Furan_{idx_f:02d}", "seam_slice_furan", nums, pos_t1, topo, 0, 2, rst_f, 150, f"Furan seam slice r45'={rc45_t} fpck={fpck_t}"))
                idx_f += 1

    # 4) Lactone C2-O_lac ring-opening & stretched C=O MECI slices: 15 nodes
    idx_lo = 0
    for rolac_t in (1.48, 1.58, 1.68, 1.78, 1.88):
        for pyr_t in (0.0, 20.0, 35.0):
            rst_lo = {"r_C2_Olac": (rolac_t, 45.0), "pyr_signed": (pyr_t, 0.005)}
            tasks.append((f"Seam_LactoneOpen_{idx_lo:02d}", "seam_slice_lactone", nums, pos_t1, topo, 0, 2, rst_lo, 150, f"Lactone ring-opening rC2O1={rolac_t} pyr={pyr_t}"))
            idx_lo += 1

    print(f"Launching {len(tasks)} parallel 8-MOP GFN2-xTB backbone optimizations across 4 workers...")
    with ProcessPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_worker_optimize, tasks))

    all_raw = [
        {"name": "S0_min", "group": "stationary", "charge_opt": 0, "uhf_opt": 0, "description": s0_res["description"], "pos_raw": pos_s0, "nit": s0_res["nit"]},
        {"name": "T1_min", "group": "stationary", "charge_opt": 0, "uhf_opt": 2, "description": t1_res["description"], "pos_raw": pos_t1, "nit": t1_res["nit"]},
    ] + results

    eval_s0 = FastXTBCalc(nums, pos_s0, charge=0, uhf=0)
    eval_t1 = FastXTBCalc(nums, pos_s0, charge=0, uhf=2)
    e_s0_ref, _ = eval_s0.eval(pos_s0)

    backbone_records = []
    for item in all_raw:
        p_can = canonicalize_g6(item["pos_raw"], ref_s0, ref_asym, perms_g6, parities_g6)
        try:
            es0, _ = eval_s0.eval(p_can)
            et1, _ = eval_t1.eval(p_can)
        except Exception:
            continue
        if (es0 - e_s0_ref > 6.8) and (et1 - e_s0_ref > 7.8):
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

    with open(work_dir / "stage1_backbone.json", "w") as f:
        json.dump({
            "e_s0_ref_eV": e_s0_ref,
            "ref_s0": ref_s0.tolist(),
            "ref_asym": ref_asym.tolist(),
            "topology": topo,
            "backbone": backbone_records,
        }, f)

    core_subset = [r for r in backbone_records if r["group"] in ("stationary", "surrogate_min", "seam_core")]
    with open(data_dir / f"skeletal_anchors_{len(core_subset)}.json", "w") as f:
        json.dump({"e_s0_ref_eV": e_s0_ref, "topology": topo, "anchors": core_subset}, f, indent=2)

    print(f"8-MOP Stage 1 completed: {len(backbone_records)} G6-canonicalized backbone nodes ({len(core_subset)} core anchors) in {time.time() - t0:.2f} s")
    for r in core_subset:
        print(
            f"  {r['name']:22s} | dE_S0={r['dE_S0_eV']:6.3f} | dE_T1={r['dE_T1_eV']:6.3f} | "
            f"rCO={r['r_CO']:.3f} | rOlac={r['r_C2_Olac']:.3f} | r34={r['r_C3_C4']:.3f} | r45'={r['r_C4p_C5p']:.3f} | OMe={r['tau_OMe_deg']:6.1f}"
        )


if __name__ == "__main__":
    main()
