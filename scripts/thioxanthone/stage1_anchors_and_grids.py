"""Stage 1 (Thioxanthone / 9H-Thioxanthen-9-one, C13H8OS, 23 atoms, 63 DOFs):
Exact Feasible G4 CNPI Symmetry Group (C2v Molecular Symmetry), Butterfly/Puckering LAC Grids,
Sulfur-Ketyl pipi*/CT Spin-Charge Surrogates, and 4-Channel 3D Crossing-Seam Slices.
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


SMI_TX = "C1=CC=C2C(=C1)C(=O)C3=CC=CC=C3S2"


def build_thioxanthone_g4_topology():
    """Builds 3D Thioxanthone, functional-group atom indices, and exact G4 CNPI operations."""
    mol = Chem.AddHs(Chem.MolFromSmiles(SMI_TX))
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    AllChem.EmbedMolecule(mol, params)
    AllChem.MMFFOptimizeMolecule(mol, mmffVariant="MMFF94s")

    nums = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=int)
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    pos0 = np.array(mol.GetConformer().GetPositions(), dtype=float)

    matches = mol.GetSubstructMatches(mol, uniquify=False)
    assert len(matches) == 2, f"Expected 2 graph automorphisms for Thioxanthone, got {len(matches)}"
    p_id = np.array(matches[0], dtype=int)
    p_lr = np.array(matches[1], dtype=int)
    assert np.all(nums[p_lr] == nums)

    o_carb = next(a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 8)
    c9_carb = mol.GetAtomWithIdx(o_carb).GetNeighbors()[0].GetIdx()
    s10 = next(a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 16)

    c_co_nbs = sorted(n.GetIdx() for n in mol.GetAtomWithIdx(c9_carb).GetNeighbors() if n.GetAtomicNum() == 6)
    c_co_L, c_co_R = int(c_co_nbs[0]), int(c_co_nbs[1])
    assert int(p_lr[c_co_L]) == c_co_R

    c_s_L = next(
        n.GetIdx()
        for n in mol.GetAtomWithIdx(s10).GetNeighbors()
        if any(nb.GetIdx() == c_co_L for nb in n.GetNeighbors())
    )
    c_s_R = int(p_lr[c_s_L])

    # Outer ortho carbons adjacent to c_co_L and c_s_L for benzo ring BLA tracking
    c_ortho_co_L = next(
        n.GetIdx()
        for n in mol.GetAtomWithIdx(c_co_L).GetNeighbors()
        if n.GetAtomicNum() == 6 and n.GetIdx() not in (c9_carb, c_s_L)
    )
    c_ortho_s_L = next(
        n.GetIdx()
        for n in mol.GetAtomWithIdx(c_s_L).GetNeighbors()
        if n.GetAtomicNum() == 6 and n.GetIdx() not in (s10, c_co_L)
    )
    c_ortho_co_R = int(p_lr[c_ortho_co_L])
    c_ortho_s_R = int(p_lr[c_ortho_s_L])

    # Classify covalent bonds for strict topology-preservation verification
    cc_bonds, ch_bonds = [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        zi, zj = int(nums[i]), int(nums[j])
        if zi == 6 and zj == 6:
            cc_bonds.append([int(i), int(j)])
        elif (zi == 6 and zj == 1) or (zi == 1 and zj == 6):
            ch_bonds.append([int(i), int(j)])

    # Orient initial conformer into canonical C2v frame:
    # +y along S10 -> O_carb, +x along Right -> Left, +z = x cross y
    pos0 = orient_c2v_frame(pos0, o_carb, s10, c_co_L, c_co_R)

    # Exact feasible G4 CNPI group = {E, P_LR} x {I, E*}
    perms_g4 = np.array([p_id, p_lr, p_id, p_lr], dtype=int)
    parities_g4 = np.array([1.0, 1.0, -1.0, -1.0], dtype=float)

    topo = {
        "o_carb": int(o_carb),
        "c9_carb": int(c9_carb),
        "s10": int(s10),
        "c_co_L": int(c_co_L),
        "c_co_R": int(c_co_R),
        "c_s_L": int(c_s_L),
        "c_s_R": int(c_s_R),
        "c_ortho_co_L": int(c_ortho_co_L),
        "c_ortho_co_R": int(c_ortho_co_R),
        "c_ortho_s_L": int(c_ortho_s_L),
        "c_ortho_s_R": int(c_ortho_s_R),
        "cc_bonds": cc_bonds,
        "ch_bonds": ch_bonds,
        "symbols": symbols,
        "nums": nums.tolist(),
        "perms_g4": perms_g4.tolist(),
        "parities_g4": parities_g4.tolist(),
    }
    return nums, symbols, pos0, topo


def orient_c2v_frame(pos, o_carb, s10, c_co_L, c_co_R):
    p = pos - pos.mean(axis=0, keepdims=True)
    vy = p[o_carb] - p[s10]
    vy /= np.linalg.norm(vy) + 1e-15
    vx = p[c_co_L] - p[c_co_R]
    vx -= np.dot(vx, vy) * vy
    vx /= np.linalg.norm(vx) + 1e-15
    vz = np.cross(vx, vy)
    R_frame = np.column_stack([vx, vy, vz])
    return p @ R_frame


def kabsch_align(P, Q):
    """Proper SO(3) Kabsch alignment of P onto Q (no improper reflections)."""
    q_mean = Q.mean(axis=0, keepdims=True)
    P_c = P - P.mean(axis=0, keepdims=True)
    Q_c = Q - q_mean
    H = P_c.T @ Q_c
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = U @ np.diag([1.0, 1.0, d]) @ Vt
    aligned = P_c @ R + q_mean
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - Q) ** 2, axis=1))))
    return aligned, rmsd


def make_asymmetric_g4_template(pos_s0, topo):
    """Creates a fixed reference template from planar C2v S0_min with trivial G4 stabilizer."""
    ref = orient_c2v_frame(pos_s0, topo["o_carb"], topo["s10"], topo["c_co_L"], topo["c_co_R"])
    ref_asym = ref.copy()
    # Break out-of-plane z reflection (+z preferred for C9/O/S10 boat folding)
    ref_asym[topo["c9_carb"], 2] += 2.2e-3
    ref_asym[topo["o_carb"], 2] += 1.8e-3
    ref_asym[topo["s10"], 2] += 2.0e-3
    # Break Left-Right reflection (Left ring preferred for C-S stretch / quinoidal localization)
    ref_asym[topo["c_s_L"], 0] += 2.4e-3
    ref_asym[topo["c_co_L"], 1] -= 1.6e-3
    ref_asym -= ref_asym.mean(axis=0, keepdims=True)
    return ref, ref_asym


def canonicalize_g4(pos, ref_s0, ref_asym, perms_g4, parities_g4):
    """Maps pos into the exact G4 Dirichlet fundamental cell around S0_min."""
    best_rmsd = 1e30
    best_cand = None
    p_centered = pos - pos.mean(axis=0, keepdims=True)
    for perm, par in zip(perms_g4, parities_g4):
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
    """Computes key photophysical collective variables for Thioxanthone."""
    o_c = pos[topo["o_carb"]]
    c9 = pos[topo["c9_carb"]]
    s10 = pos[topo["s10"]]
    cco_L = pos[topo["c_co_L"]]
    cco_R = pos[topo["c_co_R"]]
    cs_L = pos[topo["c_s_L"]]
    cs_R = pos[topo["c_s_R"]]

    v_co = o_c - c9
    r_co = float(np.linalg.norm(v_co))
    r_cs_l = float(np.linalg.norm(cs_L - s10))
    r_cs_r = float(np.linalg.norm(cs_R - s10))
    r_c9_ar_l = float(np.linalg.norm(cco_L - c9))
    r_c9_ar_r = float(np.linalg.norm(cco_R - c9))

    # Bridging C4a-S10-C10a angle
    u_sl = (cs_L - s10) / (r_cs_l + 1e-15)
    u_sr = (cs_R - s10) / (r_cs_r + 1e-15)
    ang_csc = float(np.degrees(np.arccos(np.clip(np.dot(u_sl, u_sr), -1.0, 1.0))))

    # Carbonyl C9=O out-of-plane pyramidalization relative to (c_co_R - C9 - c_co_L) plane
    n_co_plane = np.cross(cco_L - c9, cco_R - c9)
    sin_pyr_co = np.clip(
        np.dot(v_co / (r_co + 1e-15), n_co_plane / (np.linalg.norm(n_co_plane) + 1e-15)),
        -1.0,
        1.0,
    )
    pyr_co_signed = float(np.degrees(np.arcsin(sin_pyr_co)))

    # Smooth C^inf central thiopyranone butterfly folding angle across S10...C9 hinge (0 deg at planar C2v; >0 when C9/S10 bow to +z)
    w_L = 0.5 * (cco_L + cs_L)
    w_R = 0.5 * (cco_R + cs_R)
    phi_hinge = calc_dihedral_rad(w_L, s10, c9, w_R)
    butterfly_signed = float(np.degrees(np.arctan2(np.sin(phi_hinge), -np.cos(phi_hinge))))

    # Sulfur out-of-plane puckering angle relative to central (c_s_L, c_s_R, c_co_L, c_co_R) plane (0 deg at planar C2v)
    v_lr = cs_L - cs_R
    v_y = 0.5 * (cco_L + cco_R) - 0.5 * (cs_L + cs_R)
    n_central = np.cross(v_lr, v_y)
    v_s = s10 - 0.5 * (cs_L + cs_R)
    sin_pyr_s = np.clip(
        np.dot(v_s / (np.linalg.norm(v_s) + 1e-15), n_central / (np.linalg.norm(n_central) + 1e-15)),
        -1.0,
        1.0,
    )
    pyr_s_signed = float(np.degrees(np.arcsin(sin_pyr_s)))

    # Left vs Right quinoidal / aryl-ketone distortion index
    r_ring_L = float(np.linalg.norm(pos[topo["c_ortho_co_L"]] - cco_L) - r_c9_ar_l)
    r_ring_R = float(np.linalg.norm(pos[topo["c_ortho_co_R"]] - cco_R) - r_c9_ar_r)

    return {
        "r_CO": r_co,
        "r_CS_L": r_cs_l,
        "r_CS_R": r_cs_r,
        "r_CS_max": max(r_cs_l, r_cs_r),
        "r_CS_min": min(r_cs_l, r_cs_r),
        "asym_CS": abs(r_cs_l - r_cs_r),
        "r_C9_Ar_L": r_c9_ar_l,
        "r_C9_Ar_R": r_c9_ar_r,
        "asym_quinoid": abs(r_ring_L - r_ring_R),
        "ang_CSC_deg": ang_csc,
        "pyr_CO_deg": abs(pyr_co_signed),
        "pyr_CO_signed": pyr_co_signed,
        "butterfly_deg": abs(butterfly_signed),
        "butterfly_signed": butterfly_signed,
        "pyr_S_deg": abs(pyr_s_signed),
        "pyr_S_signed": pyr_s_signed,
    }


class FastXTBCalc:
    """Reusable tblite GFN2-xTB calculator with fresh-context Fermi retry for biradicaloid seams."""

    def __init__(self, nums, pos_init, charge=0, uhf=0):
        self.nums = np.asarray(nums, dtype=int)
        self.charge = int(charge)
        self.uhf = int(uhf)
        self._init_calc(pos_init, temp_ha=9.500e-4, damp=0.35, max_iter=300)

    def _init_calc(self, pos_ang, temp_ha=9.500e-4, damp=0.35, max_iter=300):
        self.calc = Calculator(
            "GFN2-xTB",
            self.nums,
            np.asarray(pos_ang, dtype=float) / Bohr,
            charge=self.charge,
            uhf=self.uhf,
        )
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
    for dist_key in ("r_CO", "r_CS_L", "r_CS_R", "r_C9_Ar_L", "r_C9_Ar_R"):
        if dist_key in restraints:
            t, k = restraints[dist_key]
            e_r += 0.5 * k * (cvs[dist_key] - t) ** 2
    for ang_key in ("pyr_CO_signed", "butterfly_signed", "pyr_S_signed", "ang_CSC_deg"):
        if ang_key in restraints:
            t, k = restraints[ang_key]
            e_r += 0.5 * k * (cvs[ang_key] - t) ** 2
    return float(e_r)


def restraint_grad(pos, topo, restraints, eps=1e-5):
    g = np.zeros_like(pos)
    if not restraints:
        return g
    active_atoms = {
        topo["o_carb"],
        topo["c9_carb"],
        topo["s10"],
        topo["c_co_L"],
        topo["c_co_R"],
        topo["c_s_L"],
        topo["c_s_R"],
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


def make_puckered_seed(pos_base, topo, bfly_z=0.0, pyr_co_z=0.0, pyr_s_z=0.0, stretch_cs_L=0.0):
    """Creates a smooth non-planar 3D initial seed so symmetric planar starts escape exact 0-gradient saddles."""
    p = pos_base.copy()
    if bfly_z != 0.0:
        p[topo["c9_carb"], 2] += bfly_z
        p[topo["o_carb"], 2] += 1.15 * bfly_z
        p[topo["s10"], 2] += bfly_z
    if pyr_co_z != 0.0:
        p[topo["o_carb"], 2] += pyr_co_z
    if pyr_s_z != 0.0:
        p[topo["s10"], 2] += pyr_s_z
    if stretch_cs_L != 0.0:
        v = p[topo["c_s_L"]] - p[topo["s10"]]
        u = v / (np.linalg.norm(v) + 1e-15)
        p[topo["s10"]] -= 0.5 * stretch_cs_L * u
        p[topo["c_s_L"]] += 0.5 * stretch_cs_L * u
    p -= p.mean(axis=0, keepdims=True)
    return p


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

    res = minimize(
        obj,
        pos_seed.ravel(),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": maxiter, "gtol": 3e-4, "ftol": 1e-9},
    )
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
    data_dir = repo_root / "data" / "thioxanthone"
    work_dir = repo_root / "scratch_work_tx"
    data_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    nums, symbols, pos0, topo = build_thioxanthone_g4_topology()
    perms_g4 = np.array(topo["perms_g4"], dtype=int)
    parities_g4 = np.array(topo["parities_g4"], dtype=float)

    s0_res = _worker_optimize(("S0_min", "stationary", nums, pos0, topo, 0, 0, None, 250, "Unconstrained planar C2v S0 minimum"))
    pos_s0, ref_asym = make_asymmetric_g4_template(s0_res["pos_raw"], topo)
    ref_s0 = pos_s0.copy()

    t1_res = _worker_optimize(("T1_min", "stationary", nums, pos_s0, topo, 0, 2, None, 250, "Unconstrained variational T1(3pipi*-CT) minimum"))
    pos_t1 = canonicalize_g4(t1_res["pos_raw"], ref_s0, ref_asym, perms_g4, parities_g4)

    seed_boat_s0 = make_puckered_seed(pos_s0, topo, bfly_z=0.28)
    seed_boat_t1 = make_puckered_seed(pos_t1, topo, bfly_z=0.30, pyr_co_z=0.12)
    seed_chair = make_puckered_seed(pos_s0, topo, pyr_co_z=0.28, pyr_s_z=-0.25)

    tasks = []

    # A. 14 Additional Core Stationary, Surrogate, and Seam Prototypes (16 Core Anchors total)
    core_specs = [
        ("Quintet_min", "surrogate_min", pos_t1, 0, 4, None, 220, "Variational Quintet (uhf=4, dual-benzo + sulfonium-contracted pipi*)"),
        ("Radical_cation_min", "surrogate_min", pos_s0, +1, 1, None, 220, "Sulfur lone-pair hole (S.+, charge=+1) donor-half CT surrogate"),
        ("Radical_anion_min", "surrogate_min", pos_t1, -1, 1, None, 220, "Ketyl carbonyl acceptor (C9-O.-, charge=-1) acceptor-half CT surrogate"),
        ("CT_sulfonium_ketyl", "surrogate_min", pos_t1, 0, 2, {"r_CS_L": (1.700, 45.0), "r_CS_R": (1.700, 45.0), "r_CO": (1.320, 45.0)}, 220, "Intramolecular S->C=O sulfonium-ketyl charge-transfer prototype"),
        ("T_left_benzo_loc", "surrogate_min", pos_t1, 0, 2, {"r_C9_Ar_L": (1.385, 45.0), "r_C9_Ar_R": (1.500, 45.0)}, 220, "Left-benzo localized quinoidal 3pipi* symmetry-broken prototype"),
        ("T_boat_folded", "surrogate_min", seed_boat_t1, 0, 2, {"butterfly_signed": (28.0, 0.008)}, 200, "Deep butterfly-folded syn-boat triplet state"),
        ("S0_boat_folded", "stationary", seed_boat_s0, 0, 0, {"butterfly_signed": (26.0, 0.008)}, 200, "Butterfly-folded syn-boat S0 prototype"),
        ("S0_anti_chair", "stationary", seed_chair, 0, 0, {"pyr_CO_signed": (18.0, 0.006), "pyr_S_signed": (-14.0, 0.008)}, 200, "Anti-chair central thiopyranone puckered prototype"),
        ("ISC_4state_S2S1T2T1", "seam_core", seed_boat_t1, 0, 2, {"r_CO": (1.295, 45.0), "butterfly_signed": (14.0, 0.006), "pyr_CO_signed": (12.0, 0.005)}, 200, "4-state Rai-Constapel-Marian S2(1npi*)/S1(1pipi*)/T2(3npi*)/T1(3pipi*) ISC junction"),
        ("ISC_carbonyl_npi", "seam_core", seed_boat_t1, 0, 2, {"r_CO": (1.355, 45.0), "pyr_CO_signed": (24.0, 0.006)}, 200, "Stretched-carbonyl 1pipi*/3npi* El-Sayed ISC prototype"),
        ("MECI_carbonyl_pyr", "seam_core", seed_boat_t1, 0, 2, {"r_CO": (1.420, 45.0), "pyr_CO_signed": (38.0, 0.007), "butterfly_signed": (24.0, 0.005)}, 200, "Pyramidalized-carbonyl S1/S0 conical intersection prototype"),
        ("MECI_butterfly_pucker", "seam_core", seed_boat_t1, 0, 2, {"butterfly_signed": (40.0, 0.008), "r_CO": (1.345, 40.0)}, 200, "Deep butterfly-boat central-ring-puckered S1/S0 MECI prototype"),
        ("MECI_CS_stretch", "seam_core", make_puckered_seed(pos_t1, topo, bfly_z=0.18, stretch_cs_L=0.22), 0, 2, {"r_CS_L": (1.980, 40.0), "butterfly_signed": (18.0, 0.005)}, 200, "Asymmetric C-S pi-sigma* bond-elongation crossing prototype"),
        ("MECI_CS_ring_open", "seam_core", make_puckered_seed(pos_t1, topo, bfly_z=0.22, pyr_co_z=0.15, stretch_cs_L=0.40), 0, 2, {"r_CS_L": (2.160, 38.0), "pyr_CO_signed": (20.0, 0.005)}, 200, "Homolytic C-S ring-opening S1/S0 biradicaloid MECI prototype"),
    ]
    for nm, grp, sd, chg, uhf_v, rst, mit, dsc in core_specs:
        tasks.append((nm, grp, nums, sd, topo, chg, uhf_v, rst, mit, dsc))

    # B. Symmetry-Unique Butterfly Folding x Central Distortion LAC Grids on S0 (18 nodes) & T1 (18 nodes)
    # Under G4, butterfly_signed >= 0 and r_CS_L >= r_CS_R define the exact fundamental domain.
    bfly_angles = [3.0, 10.0, 17.0, 24.0, 31.0, 38.0]
    for i_bf, bf_deg in enumerate(bfly_angles):
        for m_idx, mode_kind in enumerate(("sym_boat", "asym_CS", "anti_pyr")):
            rst_l = {"butterfly_signed": (bf_deg, 0.007)}
            if mode_kind == "asym_CS":
                rst_l["r_CS_L"] = (1.825, 40.0)
                rst_l["r_CS_R"] = (1.735, 40.0)
            elif mode_kind == "anti_pyr":
                rst_l["pyr_CO_signed"] = (16.0, 0.005)
            sd_s0 = make_puckered_seed(pos_s0, topo, bfly_z=0.010 * bf_deg + 0.04, pyr_co_z=0.12 if mode_kind == "anti_pyr" else 0.0)
            sd_t1 = make_puckered_seed(pos_t1, topo, bfly_z=0.010 * bf_deg + 0.04, pyr_co_z=0.12 if mode_kind == "anti_pyr" else 0.0)
            tasks.append((
                f"LAC_S0_{i_bf:02d}_{m_idx}",
                "lac_S0",
                nums,
                sd_s0,
                topo,
                0,
                0,
                rst_l,
                160,
                f"S0 relaxed LAC butterfly={bf_deg:.0f} mode={mode_kind}",
            ))
            tasks.append((
                f"LAC_T1_{i_bf:02d}_{m_idx}",
                "lac_T1",
                nums,
                sd_t1,
                topo,
                0,
                2,
                rst_l,
                160,
                f"T1 relaxed LAC butterfly={bf_deg:.0f} mode={mode_kind}",
            ))

    # C. 78 Multi-Dimensional Crossing-Seam Slice Nodes across all 4 Photochemical Channels
    # 1) 4-State (S2/S1/T2/T1) Carbonyl x Butterfly x Pyramidalization ISC/IC slices: 3 x 3 x 3 = 27 nodes
    idx_s = 0
    for r_co_t in (1.265, 1.315, 1.370):
        for bf_t in (4.0, 16.0, 28.0):
            for pyr_t in (0.0, 15.0, 30.0):
                rst_s = {"r_CO": (r_co_t, 50.0), "butterfly_signed": (bf_t, 0.006), "pyr_CO_signed": (pyr_t, 0.006)}
                sd_s = make_puckered_seed(pos_t1, topo, bfly_z=0.01 * bf_t + 0.03, pyr_co_z=0.008 * pyr_t)
                tasks.append((f"Seam_4StateISC_{idx_s:02d}", "seam_slice_ISC", nums, sd_s, topo, 0, 2, rst_s, 150, f"4-state ISC slice rCO={r_co_t} bfly={bf_t} pyr={pyr_t}"))
                idx_s += 1

    # 2) Deep Carbonyl Pyramidalization & Boat-Puckering S1/S0 MECI slices: 3 x 3 x 2 = 18 nodes
    idx_m = 0
    for r_co_t in (1.36, 1.43, 1.50):
        for bf_t in (12.0, 26.0, 38.0):
            for pyr_t in (24.0, 40.0):
                rst_m = {"r_CO": (r_co_t, 50.0), "butterfly_signed": (bf_t, 0.007), "pyr_CO_signed": (pyr_t, 0.007)}
                sd_m = make_puckered_seed(pos_t1, topo, bfly_z=0.01 * bf_t + 0.05, pyr_co_z=0.01 * pyr_t)
                tasks.append((f"Seam_PyramMECI_{idx_m:02d}", "seam_slice_pyram", nums, sd_m, topo, 0, 2, rst_m, 150, f"Carbonyl-boat MECI slice rCO={r_co_t} bfly={bf_t} pyr={pyr_t}"))
                idx_m += 1

    # 3) Asymmetric C-S Bond-Elongation & Homolytic Ring-Opening pi-sigma* MECI slices: 6 x 3 = 18 nodes
    idx_cs = 0
    for rcs_t in (1.84, 1.92, 2.00, 2.08, 2.16, 2.24):
        for bf_t in (2.0, 16.0, 30.0):
            rst_cs = {"r_CS_L": (rcs_t, 42.0), "butterfly_signed": (bf_t, 0.006)}
            sd_cs = make_puckered_seed(pos_t1, topo, bfly_z=0.01 * bf_t + 0.03, stretch_cs_L=rcs_t - 1.75)
            tasks.append((f"Seam_CSOpen_{idx_cs:02d}", "seam_slice_CS", nums, sd_cs, topo, 0, 2, rst_cs, 150, f"C-S ring-opening slice rCS={rcs_t} bfly={bf_t}"))
            idx_cs += 1

    # 4) Asymmetric Benzo-Quinoidal 3pipi* & Sulfonium-CT slices: 5 x 3 = 15 nodes
    idx_q = 0
    for rc9_l in (1.365, 1.400, 1.440, 1.515, 1.555):
        for rcs_r in (1.685, 1.750, 1.830):
            rst_q = {"r_C9_Ar_L": (rc9_l, 45.0), "r_CS_R": (rcs_r, 42.0)}
            tasks.append((f"Seam_QuinoidCT_{idx_q:02d}", "seam_slice_quinoid", nums, pos_t1, topo, 0, 2, rst_q, 150, f"Quinoid/CT slice rC9ArL={rc9_l} rCSR={rcs_r}"))
            idx_q += 1

    print(f"Launching {len(tasks)} parallel Thioxanthone GFN2-xTB backbone optimizations across 4 workers...")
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
        p_can = canonicalize_g4(item["pos_raw"], ref_s0, ref_asym, perms_g4, parities_g4)
        try:
            es0, _ = eval_s0.eval(p_can)
            et1, _ = eval_t1.eval(p_can)
        except Exception:
            continue
        if (es0 - e_s0_ref > 6.8) and (et1 - e_s0_ref > 7.8):
            continue
        cvs = compute_cvs(p_can, topo)
        cc_arr = np.array(topo["cc_bonds"], dtype=int)
        cc_dists = np.linalg.norm(p_can[cc_arr[:, 0]] - p_can[cc_arr[:, 1]], axis=-1)
        if np.max(cc_dists) > 1.78 or cvs["r_CS_max"] > 2.38 or cvs["r_CO"] > 1.70:
            continue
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

    print(f"Thioxanthone Stage 1 completed: {len(backbone_records)} G4-canonicalized backbone nodes ({len(core_subset)} core anchors) in {time.time() - t0:.2f} s")
    for r in core_subset:
        print(
            f"  {r['name']:22s} | dE_S0={r['dE_S0_eV']:6.3f} | dE_T1={r['dE_T1_eV']:6.3f} | "
            f"rCO={r['r_CO']:.3f} | rCS={r['r_CS_max']:.3f}/{r['r_CS_min']:.3f} | "
            f"bfly={r['butterfly_signed']:+6.1f} | pyrCO={r['pyr_CO_deg']:5.1f}"
        )


if __name__ == "__main__":
    main()
