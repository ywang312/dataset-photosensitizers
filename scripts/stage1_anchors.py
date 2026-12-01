"""Stage 1: Benzophenone Graph Topology, G8 Permutations, and Skeletal Anchor Optimizations.

Optimizes unconstrained S0_min (helical enantiomers) and T1_min (variational triplet, uhf=2)
on GFN2-xTB, plus 8 photophysically targeted seam/TS prototype anchors via smooth
harmonic-restrained GFN2-xTB L-BFGS-B relaxations.
"""

import inspect
import json
import os
import time
import numpy as np
from scipy.optimize import minimize
from rdkit import Chem
from rdkit.Chem import AllChem
from ase.units import Bohr, Hartree
from tblite.interface import Calculator
from geodesic_interpolate.interpolation import redistribute
from geodesic_interpolate.geodesic import Geodesic


def build_benzophenone_topology():
    """Builds 3D Benzophenone and extracts canonical atom indices and exact G8 permutations."""
    mol = Chem.AddHs(Chem.MolFromSmiles("O=C(c1ccccc1)c1ccccc1"))
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    AllChem.EmbedMolecule(mol, params)
    AllChem.MMFFOptimizeMolecule(mol, mmffVariant="MMFF94s")

    nums = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=int)
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    pos0 = np.array(mol.GetConformer().GetPositions(), dtype=float)

    # Identify carbonyl O and C
    o_idx = next(a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 8)
    o_atom = mol.GetAtomWithIdx(o_idx)
    c_carb = o_atom.GetNeighbors()[0].GetIdx()
    ipso = [n.GetIdx() for n in mol.GetAtomWithIdx(c_carb).GetNeighbors() if n.GetIdx() != o_idx]
    assert len(ipso) == 2

    def trace_phenyl(ipso_idx):
        """Returns ordered ring carbons [ipso, o_a, m_a, para, m_b, o_b] and attached Hs [h_oa, h_ma, h_p, h_mb, h_ob]."""
        ring_info = mol.GetRingInfo().AtomRings()
        ring_set = next(set(r) for r in ring_info if ipso_idx in r)
        orthos = [n.GetIdx() for n in mol.GetAtomWithIdx(ipso_idx).GetNeighbors() if n.GetIdx() in ring_set]
        o_a, o_b = sorted(orthos)
        m_a = next(n.GetIdx() for n in mol.GetAtomWithIdx(o_a).GetNeighbors() if n.GetIdx() in ring_set and n.GetIdx() != ipso_idx)
        para = next(n.GetIdx() for n in mol.GetAtomWithIdx(m_a).GetNeighbors() if n.GetIdx() in ring_set and n.GetIdx() != o_a)
        m_b = next(n.GetIdx() for n in mol.GetAtomWithIdx(para).GetNeighbors() if n.GetIdx() in ring_set and n.GetIdx() != m_a)
        assert o_b in [n.GetIdx() for n in mol.GetAtomWithIdx(m_b).GetNeighbors()]
        carbons = [ipso_idx, o_a, m_a, para, m_b, o_b]
        hs = []
        for c_i in carbons[1:]:
            h_i = next(n.GetIdx() for n in mol.GetAtomWithIdx(c_i).GetNeighbors() if n.GetAtomicNum() == 1)
            hs.append(h_i)
        return carbons, hs

    r1_c, r1_h = trace_phenyl(ipso[0])
    r2_c, r2_h = trace_phenyl(ipso[1])

    # Build exact G8 permutation group (2 x 2 x 2 = 8 operations)
    n_atoms = len(nums)
    ident = np.arange(n_atoms, dtype=int)

    def make_flip(rc, rh):
        p = ident.copy()
        # rc = [ipso, oa, ma, para, mb, ob], rh = [hoa, hma, hp, hmb, hob]
        p[rc[1]], p[rc[5]] = rc[5], rc[1]
        p[rc[2]], p[rc[4]] = rc[4], rc[2]
        p[rh[0]], p[rh[4]] = rh[4], rh[0]
        p[rh[1]], p[rh[3]] = rh[3], rh[1]
        return p

    flip1 = make_flip(r1_c, r1_h)
    flip2 = make_flip(r2_c, r2_h)
    swap_rings = ident.copy()
    for c1, c2 in zip(r1_c, r2_c):
        swap_rings[c1] = c2
        swap_rings[c2] = c1
    for h1, h2 in zip(r1_h, r2_h):
        swap_rings[h1] = h2
        swap_rings[h2] = h1

    perms = []
    for f1 in (ident, flip1):
        for f2 in (ident, flip2):
            for sr in (ident, swap_rings):
                p = sr[f2[f1]]
                assert np.all(nums[p] == nums), "Permutation violated atomic numbers!"
                perms.append(p)
    perms_g8 = np.array(perms, dtype=int)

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


def calc_dihedral_rad(p0, p1, p2, p3):
    b0 = -1.0 * (p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1_norm = np.linalg.norm(b1) + 1e-15
    b1_u = b1 / b1_norm
    v = b0 - np.dot(b0, b1_u) * b1_u
    w = b2 - np.dot(b2, b1_u) * b1_u
    x = np.dot(v, w)
    y = np.dot(np.cross(b1_u, v), w)
    return np.arctan2(y, x)


def compute_cvs(pos, topo):
    """Computes key photophysical collective variables for Benzophenone."""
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

    # Signed carbonyl out-of-plane pyramidalization angle (deg)
    n_plane = np.cross(v_c1, v_c2)
    n_norm = np.linalg.norm(n_plane) + 1e-15
    sin_pyr = np.clip(np.dot(v_co / (r_co + 1e-15), n_plane / n_norm), -1.0, 1.0)
    pyr_signed = float(np.degrees(np.arcsin(sin_pyr)))

    # Phenyl twist dihedrals (deg), reduced modulo 180 to [-90, 90] and abs [0, 90]
    t1_raw = np.degrees(calc_dihedral_rad(o, c, i1, o1a))
    t2_raw = np.degrees(calc_dihedral_rad(o, c, i2, o2a))
    # Map dihedral into [-90, 90] accounting for 180-deg phenyl symmetry
    t1_mod = ((t1_raw + 90.0) % 180.0) - 90.0
    t2_mod = ((t2_raw + 90.0) % 180.0) - 90.0

    # Closest ortho-C to carbonyl-O distance (photochemical attack coordinate)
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
        "r_O_ortho_min": r_o_ortho_min,
    }


class FastXTBCalc:
    """Reusable tblite GFN2-xTB wrapper in Angstrom / eV units."""

    def __init__(self, nums, pos_init, uhf=0):
        self.nums = np.asarray(nums, dtype=int)
        self.uhf = int(uhf)
        self.calc = Calculator("GFN2-xTB", self.nums, pos_init / Bohr, charge=0, uhf=self.uhf)
        self.calc.set("verbosity", 0)
        self.calc.set("max-iter", 250)
        self._res = None

    def eval(self, pos_ang):
        self.calc.update(positions=np.asarray(pos_ang, dtype=float) / Bohr)
        if self._res is None:
            self._res = self.calc.singlepoint()
        else:
            try:
                self._res = self.calc.singlepoint(self._res)
            except Exception:
                self._res = self.calc.singlepoint()
        e_ev = float(self._res.get("energy")) * Hartree
        g_ev_ang = np.array(self._res.get("gradient"), dtype=float) * (Hartree / Bohr)
        return e_ev, g_ev_ang


def restraint_energy(pos, topo, restraints):
    """Smooth harmonic restraint energy in eV."""
    if not restraints:
        return 0.0
    cvs = compute_cvs(pos, topo)
    e_r = 0.0
    if "r_CO" in restraints:
        target, k = restraints["r_CO"]
        e_r += 0.5 * k * (cvs["r_CO"] - target) ** 2
    if "pyr_signed" in restraints:
        target, k = restraints["pyr_signed"]
        e_r += 0.5 * k * (cvs["pyr_signed"] - target) ** 2
    if "ang_CCC" in restraints:
        target, k = restraints["ang_CCC"]
        e_r += 0.5 * k * (cvs["ang_CCC"] - target) ** 2
    if "tau1" in restraints:
        target_deg, k = restraints["tau1"]
        # pi-periodic smooth restraint: sin^2(phi - target)
        o, c, i1, o1a = pos[topo["o_idx"]], pos[topo["c_carb"]], pos[topo["r1_c"][0]], pos[topo["r1_c"][1]]
        phi = calc_dihedral_rad(o, c, i1, o1a)
        e_r += 0.5 * k * (np.sin(phi - np.radians(target_deg)) ** 2)
    if "tau2" in restraints:
        target_deg, k = restraints["tau2"]
        o, c, i2, o2a = pos[topo["o_idx"]], pos[topo["c_carb"]], pos[topo["r2_c"][0]], pos[topo["r2_c"][1]]
        phi = calc_dihedral_rad(o, c, i2, o2a)
        e_r += 0.5 * k * (np.sin(phi - np.radians(target_deg)) ** 2)
    if "r_O_ortho1" in restraints:
        target, k = restraints["r_O_ortho1"]
        d = np.linalg.norm(pos[topo["r1_c"][1]] - pos[topo["o_idx"]])
        e_r += 0.5 * k * (d - target) ** 2
    return float(e_r)


def restraint_grad(pos, topo, restraints, eps=1e-5):
    """Fast pure-geometry finite-difference gradient of restraint energy (zero QM calls)."""
    g = np.zeros_like(pos)
    if not restraints:
        return g
    active_atoms = {
        topo["o_idx"],
        topo["c_carb"],
        topo["r1_c"][0],
        topo["r2_c"][0],
        topo["r1_c"][1],
        topo["r2_c"][1],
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


def optimize_anchor(nums, pos_start, topo, uhf=0, restraints=None, maxiter=250):
    calc = FastXTBCalc(nums, pos_start, uhf=uhf)
    x0 = pos_start.ravel().copy()

    def obj(x):
        pos = x.reshape(-1, 3)
        e_qm, g_qm = calc.eval(pos)
        if restraints:
            e_r = restraint_energy(pos, topo, restraints)
            g_r = restraint_grad(pos, topo, restraints)
            return e_qm + e_r, (g_qm + g_r).ravel()
        return e_qm, g_qm.ravel()

    res = minimize(obj, x0, method="L-BFGS-B", jac=True, options={"maxiter": maxiter, "gtol": 2e-4, "ftol": 1e-9})
    pos_opt = res.x.reshape(-1, 3)
    # Center of geometry at origin
    pos_opt -= pos_opt.mean(axis=0, keepdims=True)
    return pos_opt, float(res.fun), int(res.nit)


def main():
    t0 = time.time()
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    os.makedirs(out_dir, exist_ok=True)

    nums, symbols, pos0, topo = build_benzophenone_topology()

    # Evaluators for reporting S0 and T1 GFN2 energies at every anchor
    eval_s0 = FastXTBCalc(nums, pos0, uhf=0)
    eval_t1 = FastXTBCalc(nums, pos0, uhf=2)

    anchors = []

    # 1. Unconstrained S0 minimum (helical propeller 1)
    pos_s0, _, nit = optimize_anchor(nums, pos0, topo, uhf=0, restraints=None)
    e_s0_ref, _ = eval_s0.eval(pos_s0)

    # 2. Enantiomeric helical propeller S0 minimum (mirror across Z or opposite torsions)
    pos_mirror_seed = pos_s0.copy()
    pos_mirror_seed[:, 2] *= -1.0
    # Note: reflection inverts chirality of nothing here (achiral atoms), giving opposite helical twist!
    pos_s0_enant, _, _ = optimize_anchor(nums, pos_mirror_seed, topo, uhf=0, restraints=None)

    # 3. Unconstrained T1 minimum (variational triplet uhf=2)
    pos_t1, _, _ = optimize_anchor(nums, pos_s0, topo, uhf=2, restraints=None)

    anchor_specs = [
        ("S0_min_P", pos_s0, None, "Unconstrained S0 helical minimum (+,+)"),
        ("S0_min_M", pos_s0_enant, None, "Unconstrained S0 enantiomeric helical minimum (-,-)"),
        ("T1_min", pos_t1, None, "Unconstrained variational T1 minimum (uhf=2)"),
    ]

    # 8 Targeted Seam & TS Prototype Anchors
    prototype_defs = [
        (
            "TS_S0_planar",
            pos_s0,
            0,
            {"tau1": (0.0, 6.0), "tau2": (0.0, 6.0)},
            "Planar (0,0) steric saddle prototype",
        ),
        (
            "TS_S0_perp",
            pos_s0,
            0,
            {"tau1": (5.0, 6.0), "tau2": (88.0, 6.0)},
            "Orthogonal (5,88) phenyl-rotation TS prototype",
        ),
        (
            "ISC_doorway_S1T2",
            pos_t1,
            2,
            {"r_CO": (1.295, 35.0), "pyr_signed": (12.0, 0.004), "tau1": (18.0, 3.0), "tau2": (28.0, 3.0)},
            "Early S1(1npi*)/T2(3pipi*) El-Sayed ISC doorway prototype",
        ),
        (
            "ISC_pyramidal_S1T1",
            pos_t1,
            2,
            {"r_CO": (1.355, 35.0), "pyr_signed": (26.0, 0.005)},
            "Pyramidalized S1/T1 crossing seam prototype",
        ),
        (
            "TICT_perp_triplet",
            pos_t1,
            2,
            {"r_CO": (1.365, 30.0), "tau1": (8.0, 5.0), "tau2": (86.0, 5.0), "pyr_signed": (15.0, 0.003)},
            "Perpendicular twisted TICT-like excited prototype",
        ),
        (
            "MECI_S1S0_pyr_twist",
            pos_t1,
            2,
            {"r_CO": (1.440, 35.0), "pyr_signed": (38.0, 0.006), "tau1": (12.0, 4.0), "tau2": (76.0, 4.0)},
            "Pyramidalized + twisted S1/S0 MECI prototype",
        ),
        (
            "MECI_S1S0_stretched_CO",
            pos_t1,
            2,
            {"r_CO": (1.510, 40.0), "pyr_signed": (45.0, 0.006), "ang_CCC": (111.0, 0.004)},
            "Elongated C-O ketyl-biradicaloid S1/S0 seam prototype",
        ),
        (
            "Seam_ortho_attack",
            pos_t1,
            2,
            {"r_CO": (1.390, 30.0), "ang_CCC": (109.0, 0.004), "r_O_ortho1": (2.25, 12.0), "pyr_signed": (-22.0, 0.004)},
            "Closed-angle ortho-C...O photochemical attack prototype",
        ),
    ]

    for name, seed, uhf_opt, restr, desc in prototype_defs:
        p_opt, _, _ = optimize_anchor(nums, seed, topo, uhf=uhf_opt, restraints=restr)
        anchor_specs.append((name, p_opt, restr, desc))

    for name, pos_a, _, desc in anchor_specs:
        es0, _ = eval_s0.eval(pos_a)
        et1, _ = eval_t1.eval(pos_a)
        cvs = compute_cvs(pos_a, topo)
        rec = {
            "name": name,
            "description": desc,
            "pos": pos_a.tolist(),
            "dE_S0_eV": round(es0 - e_s0_ref, 4),
            "dE_T1_eV": round(et1 - e_s0_ref, 4),
            "gap_T1_S0_eV": round(et1 - es0, 4),
            **{k: round(v, 3) for k, v in cvs.items()},
        }
        anchors.append(rec)
        print(
            f"{name:24s} | dE_S0={rec['dE_S0_eV']:6.3f} eV | dE_T1={rec['dE_T1_eV']:6.3f} eV | "
            f"gap={rec['gap_T1_S0_eV']:6.3f} eV | rCO={rec['r_CO']:.3f} A | rCC={rec['r_CC_mean']:.3f} A | "
            f"pyr={rec['pyr_deg']:5.1f} deg | tau=({rec['tau1_mod']:5.1f},{rec['tau2_mod']:5.1f})"
        )

    out_json = os.path.join(out_dir, "skeletal_anchors_11.json")
    with open(out_json, "w") as f:
        json.dump({"e_s0_ref_eV": e_s0_ref, "topology": topo, "anchors": anchors}, f, indent=2)

    print(f"\nSaved {len(anchors)} skeletal anchors to {out_json} in {time.time() - t0:.2f} s")
    print("redistribute sig:", inspect.signature(redistribute))
    print("Geodesic init sig:", inspect.signature(Geodesic.__init__))
    print("Geodesic smooth sig:", inspect.signature(Geodesic.smooth))


if __name__ == "__main__":
    main()
