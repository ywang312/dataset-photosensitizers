"""Stage 1 (Methylene Blue+ / 3,7-Bis(dimethylamino)phenothiazin-5-ium, [C16H18N3S]+, 38 atoms, 108 DOFs):
Exact Chirality-Preserving G1296 CNPI Symmetry Group (G16 Skeletal x C3^4 Four Methyl Rotors),
Butterfly x TICT LAC Grids, Type I Semiquinone/Dication Surrogates, and 4-Channel Crossing-Seam Slices.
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


SMI_MB = "CN(C)C1=CC2=C(C=C1)N=C3C=CC(=[N+](C)C)C=C3S2"
BASE_CHARGE = 1
CYC3 = np.array([[0, 1, 2], [1, 2, 0], [2, 0, 1]], dtype=int)


def orient_c2v_frame(pos, n_center, s_center, c_n_L, c_n_R):
    p = pos - pos.mean(axis=0, keepdims=True)
    vy = p[n_center] - p[s_center]
    vy /= np.linalg.norm(vy) + 1e-15
    vx = p[c_n_L] - p[c_n_R]
    vx -= np.dot(vx, vy) * vy
    vx /= np.linalg.norm(vx) + 1e-15
    vz = np.cross(vx, vy)
    return p @ np.column_stack([vx, vy, vz])


def orient_methyl_rh(pos, idx_n, idx_c, h_list):
    """Orders methyl hydrogens [h0, h1, h2] in right-handed cyclic order around N -> C_me."""
    axis = pos[idx_c] - pos[idx_n]
    h0, h1, h2 = sorted(h_list)
    if np.dot(np.cross(pos[h1] - pos[h0], pos[h2] - pos[h0]), axis) < 0:
        h1, h2 = h2, h1
    tri = [h0, h1, h2]
    bs = max(range(3), key=lambda s: pos[tri[s], 2] + 0.3 * pos[tri[s], 1])
    return [int(tri[bs]), int(tri[(bs + 1) % 3]), int(tri[(bs + 2) % 3])]


def build_mb_g1296_topology():
    """Builds 3D Methylene Blue+, functional-group atom indices, and exact G1296 = G16 x C3^4 CNPI group."""
    mol = Chem.AddHs(Chem.MolFromSmiles(SMI_MB))
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    AllChem.EmbedMolecule(mol, params)
    AllChem.MMFFOptimizeMolecule(mol, mmffVariant="MMFF94s")

    nums = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=int)
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    pos0 = np.array(mol.GetConformer().GetPositions(), dtype=float)

    # Central ring heteroatoms: N9 (degree 2 ring N), S19 (Z=16)
    s_center = next(a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 16)
    n_center = next(a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 7 and a.GetDegree() == 2)
    dma_ns = sorted(a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 7 and a.GetDegree() == 3)
    assert len(dma_ns) == 2
    n_dma_L, n_dma_R = int(dma_ns[0]), int(dma_ns[1])

    # Identify Left vs Right wing atoms by graph distance to n_dma_L
    dmat = Chem.GetDistanceMatrix(mol)
    c_n_nbs = [n.GetIdx() for n in mol.GetAtomWithIdx(n_center).GetNeighbors()]
    if dmat[c_n_nbs[0], n_dma_L] < dmat[c_n_nbs[1], n_dma_L]:
        c_n_L, c_n_R = int(c_n_nbs[0]), int(c_n_nbs[1])
    else:
        c_n_L, c_n_R = int(c_n_nbs[1]), int(c_n_nbs[0])

    c_s_nbs = [n.GetIdx() for n in mol.GetAtomWithIdx(s_center).GetNeighbors()]
    if dmat[c_s_nbs[0], n_dma_L] < dmat[c_s_nbs[1], n_dma_L]:
        c_s_L, c_s_R = int(c_s_nbs[0]), int(c_s_nbs[1])
    else:
        c_s_L, c_s_R = int(c_s_nbs[1]), int(c_s_nbs[0])

    pos0 = orient_c2v_frame(pos0, n_center, s_center, c_n_L, c_n_R)

    # Left & Right aryl C bonded to DMA N, and the 4 methyl carbons
    c_ar_L = next(n.GetIdx() for n in mol.GetAtomWithIdx(n_dma_L).GetNeighbors() if mol.GetAtomWithIdx(n.GetIdx()).IsInRing())
    me_cs_L = sorted(n.GetIdx() for n in mol.GetAtomWithIdx(n_dma_L).GetNeighbors() if n.GetIdx() != c_ar_L)
    c_ar_R = next(n.GetIdx() for n in mol.GetAtomWithIdx(n_dma_R).GetNeighbors() if mol.GetAtomWithIdx(n.GetIdx()).IsInRing())
    me_cs_R = sorted(n.GetIdx() for n in mol.GetAtomWithIdx(n_dma_R).GetNeighbors() if n.GetIdx() != c_ar_R)

    # Order top (+y) vs bottom (-y) methyl on each side so C2y Left<->Right swap pairs top<->top & bot<->bot
    c_L_top, c_L_bot = (me_cs_L[0], me_cs_L[1]) if pos0[me_cs_L[0], 1] > pos0[me_cs_L[1], 1] else (me_cs_L[1], me_cs_L[0])
    c_R_top, c_R_bot = (me_cs_R[0], me_cs_R[1]) if pos0[me_cs_R[0], 1] > pos0[me_cs_R[1], 1] else (me_cs_R[1], me_cs_R[0])

    def get_hs(c_idx):
        return [n.GetIdx() for n in mol.GetAtomWithIdx(c_idx).GetNeighbors() if n.GetAtomicNum() == 1]

    me_Lt = orient_methyl_rh(pos0, n_dma_L, c_L_top, get_hs(c_L_top))
    me_Lb = orient_methyl_rh(pos0, n_dma_L, c_L_bot, get_hs(c_L_bot))
    me_Rt = orient_methyl_rh(pos0, n_dma_R, c_R_top, get_hs(c_R_top))
    me_Rb = orient_methyl_rh(pos0, n_dma_R, c_R_bot, get_hs(c_R_bot))
    me_triads = [me_Lt, me_Lb, me_Rt, me_Rb]

    # Remaining benzo ring carbons & aryl hydrogens paired by C2y symmetry
    c_ortho_s_L = next(n.GetIdx() for n in mol.GetAtomWithIdx(c_s_L).GetNeighbors() if n.GetAtomicNum() == 6 and n.GetIdx() != c_n_L)
    c_ortho_s_R = next(n.GetIdx() for n in mol.GetAtomWithIdx(c_s_R).GetNeighbors() if n.GetAtomicNum() == 6 and n.GetIdx() != c_n_R)
    c_ortho_n_L = next(n.GetIdx() for n in mol.GetAtomWithIdx(c_n_L).GetNeighbors() if n.GetAtomicNum() == 6 and n.GetIdx() != c_s_L)
    c_ortho_n_R = next(n.GetIdx() for n in mol.GetAtomWithIdx(c_n_R).GetNeighbors() if n.GetAtomicNum() == 6 and n.GetIdx() != c_s_R)
    c_meta_n_L = next(n.GetIdx() for n in mol.GetAtomWithIdx(c_ortho_n_L).GetNeighbors() if n.GetAtomicNum() == 6 and n.GetIdx() != c_n_L)
    c_meta_n_R = next(n.GetIdx() for n in mol.GetAtomWithIdx(c_ortho_n_R).GetNeighbors() if n.GetAtomicNum() == 6 and n.GetIdx() != c_n_R)

    def get_1h(c_idx):
        return next(n.GetIdx() for n in mol.GetAtomWithIdx(c_idx).GetNeighbors() if n.GetAtomicNum() == 1)

    n_at = len(nums)
    ident = np.arange(n_at, dtype=int)

    def p_sw(pairs):
        q = ident.copy()
        for a, b in pairs:
            q[a], q[b] = b, a
        return q

    p_dma_L = p_sw([(c_L_top, c_L_bot)] + list(zip(me_Lt, me_Lb)))
    p_dma_R = p_sw([(c_R_top, c_R_bot)] + list(zip(me_Rt, me_Rb)))
    p_lr = p_sw(
        [
            (c_n_L, c_n_R),
            (c_s_L, c_s_R),
            (c_ortho_s_L, c_ortho_s_R),
            (c_ortho_n_L, c_ortho_n_R),
            (c_meta_n_L, c_meta_n_R),
            (c_ar_L, c_ar_R),
            (get_1h(c_ortho_s_L), get_1h(c_ortho_s_R)),
            (get_1h(c_ortho_n_L), get_1h(c_ortho_n_R)),
            (get_1h(c_meta_n_L), get_1h(c_meta_n_R)),
            (n_dma_L, n_dma_R),
            (c_L_top, c_R_top),
            (c_L_bot, c_R_bot),
        ]
        + list(zip(me_Lt, me_Rt))
        + list(zip(me_Lb, me_Rb))
    )
    p_odd_h = p_sw([(tr[1], tr[2]) for tr in me_triads])

    perms_g16, parities_g16 = [], []
    for b_inv in (0, 1):
        for b_lr in (0, 1):
            for b_l in (0, 1):
                for b_r in (0, 1):
                    q = ident.copy()
                    if b_l:
                        q = q[p_dma_L]
                    if b_r:
                        q = q[p_dma_R]
                    if b_lr:
                        q = q[p_lr]
                    if b_inv:
                        q = q[p_odd_h]
                    assert np.all(nums[q] == nums)
                    perms_g16.append(q)
                    parities_g16.append(-1.0 if b_inv else 1.0)

    perms_g16 = np.array(perms_g16, dtype=int)
    parities_g16 = np.array(parities_g16, dtype=float)

    # Verify chirality preservation across all 16 skeletal cosets
    me_specs = [(n_dma_L, c_L_top, me_Lt), (n_dma_L, c_L_bot, me_Lb), (n_dma_R, c_R_top, me_Rt), (n_dma_R, c_R_bot, me_Rb)]
    for g_i in range(16):
        qg = (parities_g16[g_i] * pos0)[perms_g16[g_i]]
        for idx_n, idx_c, hh in me_specs:
            vol = np.dot(np.cross(qg[hh[1]] - qg[hh[0]], qg[hh[2]] - qg[hh[0]]), qg[idx_c] - qg[idx_n])
            assert vol > 0.3, f"Methyl chirality violation at g={g_i}: {vol}"

    me_h_flat = {h for tr in me_triads for h in tr}
    skel_idx = sorted(i for i in range(n_at) if i not in me_h_flat)

    # Classify covalent bonds for topology preservation checks
    heavy_bonds, ch_bonds = [], []
    for b in mol.GetBonds():
        i, j = int(b.GetBeginAtomIdx()), int(b.GetEndAtomIdx())
        if nums[i] == 1 or nums[j] == 1:
            ch_bonds.append([i, j])
        elif s_center not in (i, j):
            heavy_bonds.append([i, j])

    topo = {
        "n_center": int(n_center),
        "s_center": int(s_center),
        "c_n_L": int(c_n_L),
        "c_n_R": int(c_n_R),
        "c_s_L": int(c_s_L),
        "c_s_R": int(c_s_R),
        "c_ar_L": int(c_ar_L),
        "c_ar_R": int(c_ar_R),
        "c_ortho_s_L": int(c_ortho_s_L),
        "c_ortho_s_R": int(c_ortho_s_R),
        "c_meta_n_L": int(c_meta_n_L),
        "c_meta_n_R": int(c_meta_n_R),
        "n_dma_L": int(n_dma_L),
        "n_dma_R": int(n_dma_R),
        "c_L_top": int(c_L_top),
        "c_L_bot": int(c_L_bot),
        "c_R_top": int(c_R_top),
        "c_R_bot": int(c_R_bot),
        "me_triads": me_triads,
        "skel_idx": skel_idx,
        "heavy_bonds_no_S": heavy_bonds,
        "ch_bonds": ch_bonds,
        "symbols": symbols,
        "nums": nums.tolist(),
        "perms_g16": perms_g16.tolist(),
        "parities_g16": parities_g16.tolist(),
    }
    return nums, symbols, pos0, topo


def kabsch_align(P, Q):
    """Proper SO(3) Kabsch alignment of P onto Q."""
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


def make_asymmetric_g1296_template(pos_s0, topo):
    """Creates a fixed reference template from S0_min with trivial G1296 stabilizer."""
    ref = orient_c2v_frame(pos_s0, topo["n_center"], topo["s_center"], topo["c_n_L"], topo["c_n_R"])
    ref_asym = ref.copy()
    ref_asym[topo["n_center"], 2] += 2.5e-3
    ref_asym[topo["s_center"], 2] += 2.2e-3
    ref_asym[topo["c_s_L"], 0] += 2.4e-3
    ref_asym[topo["c_L_top"], 2] += 1.9e-3
    ref_asym[topo["c_R_top"], 2] -= 1.5e-3
    for tr in topo["me_triads"]:
        ref_asym[tr[0]] += np.array([1.2e-3, -0.7e-3, 0.9e-3])
    ref_asym -= ref_asym.mean(axis=0, keepdims=True)
    return ref, ref_asym


def canonicalize_g1296_batch(pos_batch, ref_s0, ref_asym, topo):
    """Exact vectorized mapping of (M, 38, 3) geometries into the chirality-preserving G1296 Dirichlet cell."""
    perms_g16 = np.asarray(topo["perms_g16"], dtype=int)
    pars_g16 = np.asarray(topo["parities_g16"], dtype=float)
    me_triads = np.asarray(topo["me_triads"], dtype=int)
    skel_idx = np.asarray(topo["skel_idx"], dtype=int)

    M = len(pos_batch)
    bc = pos_batch - pos_batch.mean(axis=1, keepdims=True)
    c16 = bc[:, perms_g16, :] * pars_g16[None, :, None, None]  # (M, 16, 38, 3)

    Hs = np.einsum("mgai,aj->mgij", c16[:, :, skel_idx, :], ref_asym[skel_idx])
    U, _, Vt = np.linalg.svd(Hs)
    d = np.sign(np.linalg.det(Vt) * np.linalg.det(U))
    R = np.einsum("mgik,mgkj->mgij", U * np.stack([np.ones_like(d), np.ones_like(d), d], axis=-1)[:, :, None, :], Vt)

    for _ in range(2):
        rot = np.einsum("mgai,mgij->mgaj", c16, R)
        for m_i in range(4):
            tr = me_triads[m_i]
            rot_me = rot[:, :, tr][:, :, CYC3, :]
            dots = np.einsum("mgcai,ai->mgc", rot_me, ref_asym[tr])
            best_c = np.argmax(dots, axis=-1)
            src = c16[:, :, tr, :]
            idx_gather = CYC3[best_c]
            c16[:, :, tr, :] = np.take_along_axis(src, idx_gather[:, :, :, None], axis=2)
        Hf = np.einsum("mgai,aj->mgij", c16, ref_asym)
        U, S, Vt = np.linalg.svd(Hf)
        d = np.sign(np.linalg.det(Vt) * np.linalg.det(U))
        R = np.einsum("mgik,mgkj->mgij", U * np.stack([np.ones_like(d), np.ones_like(d), d], axis=-1)[:, :, None, :], Vt)

    tr_val = S[:, :, 0] + S[:, :, 1] + d * S[:, :, 2]
    bg = np.argmax(tr_val, axis=1)
    chosen = c16[np.arange(M), bg]

    H0 = np.einsum("mai,aj->mij", chosen, ref_s0)
    U0, _, Vt0 = np.linalg.svd(H0)
    d0 = np.sign(np.linalg.det(Vt0) * np.linalg.det(U0))
    R0 = np.einsum("mik,mkj->mij", U0 * np.stack([np.ones_like(d0), np.ones_like(d0), d0], axis=-1)[:, None, :], Vt0)
    return np.einsum("mai,mij->maj", chosen, R0)


def canonicalize_g1296(pos, ref_s0, ref_asym, topo):
    return canonicalize_g1296_batch(pos[None, :, :], ref_s0, ref_asym, topo)[0]


def calc_dihedral_rad(p0, p1, p2, p3):
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1_u = b1 / (np.linalg.norm(b1) + 1e-15)
    v = b0 - np.dot(b0, b1_u) * b1_u
    w = b2 - np.dot(b2, b1_u) * b1_u
    return np.arctan2(np.dot(np.cross(b1_u, v), w), np.dot(v, w))


def compute_cvs(pos, topo):
    """Computes key photophysical collective variables for Methylene Blue+."""
    nc = pos[topo["n_center"]]
    sc = pos[topo["s_center"]]
    cn_L = pos[topo["c_n_L"]]
    cn_R = pos[topo["c_n_R"]]
    cs_L = pos[topo["c_s_L"]]
    cs_R = pos[topo["c_s_R"]]

    r_cn_l = float(np.linalg.norm(cn_L - nc))
    r_cn_r = float(np.linalg.norm(cn_R - nc))
    r_cs_l = float(np.linalg.norm(cs_L - sc))
    r_cs_r = float(np.linalg.norm(cs_R - sc))

    car_L, nd_L = pos[topo["c_ar_L"]], pos[topo["n_dma_L"]]
    car_R, nd_R = pos[topo["c_ar_R"]], pos[topo["n_dma_R"]]
    r_cdma_l = float(np.linalg.norm(nd_L - car_L))
    r_cdma_r = float(np.linalg.norm(nd_R - car_R))

    # Smooth central phenothiazine butterfly folding across S19...N9 hinge
    w_L = 0.5 * (cn_L + cs_L)
    w_R = 0.5 * (cn_R + cs_R)
    phi_hinge = calc_dihedral_rad(w_L, sc, nc, w_R)
    butterfly_signed = float(np.degrees(np.arctan2(np.sin(phi_hinge), -np.cos(phi_hinge))))

    # Sulfur out-of-plane puckering relative to central (cs_L, cs_R, cn_L, cn_R) plane
    v_lr = cs_L - cs_R
    v_y = 0.5 * (cn_L + cn_R) - 0.5 * (cs_L + cs_R)
    n_central = np.cross(v_lr, v_y)
    v_s = sc - 0.5 * (cs_L + cs_R)
    sin_pyr_s = np.clip(np.dot(v_s / (np.linalg.norm(v_s) + 1e-15), n_central / (np.linalg.norm(n_central) + 1e-15)), -1.0, 1.0)
    pyr_s_signed = float(np.degrees(np.arcsin(sin_pyr_s)))

    # Left & Right -N(CH3)2 TICT twist angles (raw signed dihedral & acute [0, 90] twist)
    phi_dma_L = calc_dihedral_rad(pos[topo["c_ortho_s_L"]], car_L, nd_L, pos[topo["c_L_top"]])
    phi_dma_R = calc_dihedral_rad(pos[topo["c_ortho_s_R"]], car_R, nd_R, pos[topo["c_R_top"]])
    tau_L_acute = float(np.degrees(np.arcsin(np.clip(abs(np.sin(phi_dma_L)), 0.0, 1.0))))
    tau_R_acute = float(np.degrees(np.arcsin(np.clip(abs(np.sin(phi_dma_R)), 0.0, 1.0))))

    # Amino N pyramidalization angles relative to (C_ar, C_me_top, C_me_bot) plane
    def amino_pyr_signed(p_n, p_ar, p_m1, p_m2):
        n_pl = np.cross(p_m1 - p_ar, p_m2 - p_ar)
        n_pl /= np.linalg.norm(n_pl) + 1e-15
        v_c = p_n - (p_ar + p_m1 + p_m2) / 3.0
        # Normalize height by average C-N bond length (~1.42 A) -> improper out-of-plane angle
        h = np.dot(v_c, n_pl)
        return float(np.degrees(np.arcsin(np.clip(h / 0.65, -1.0, 1.0))))

    pyr_dma_L = amino_pyr_signed(nd_L, car_L, pos[topo["c_L_top"]], pos[topo["c_L_bot"]])
    pyr_dma_R = amino_pyr_signed(nd_R, car_R, pos[topo["c_R_top"]], pos[topo["c_R_bot"]])

    return {
        "r_CN_max": max(r_cn_l, r_cn_r),
        "r_CN_min": min(r_cn_l, r_cn_r),
        "r_CN_L": r_cn_l,
        "r_CN_R": r_cn_r,
        "r_CS_max": max(r_cs_l, r_cs_r),
        "r_CS_min": min(r_cs_l, r_cs_r),
        "r_CS_L": r_cs_l,
        "r_CS_R": r_cs_r,
        "r_CDMA_L": r_cdma_l,
        "r_CDMA_R": r_cdma_r,
        "asym_cyanine": abs(r_cdma_l - r_cdma_r),
        "butterfly_deg": abs(butterfly_signed),
        "butterfly_signed": butterfly_signed,
        "pyr_S_deg": abs(pyr_s_signed),
        "pyr_S_signed": pyr_s_signed,
        "phi_DMA_L_deg": float(np.degrees(phi_dma_L)),
        "phi_DMA_R_deg": float(np.degrees(phi_dma_R)),
        "tau_DMA_L_deg": tau_L_acute,
        "tau_DMA_R_deg": tau_R_acute,
        "tau_DMA_max_deg": max(tau_L_acute, tau_R_acute),
        "tau_DMA_min_deg": min(tau_L_acute, tau_R_acute),
        "pyr_DMA_L_signed": pyr_dma_L,
        "pyr_DMA_R_signed": pyr_dma_R,
        "pyr_DMA_max_deg": max(abs(pyr_dma_L), abs(pyr_dma_R)),
    }


class FastXTBCalc:
    """Reusable tblite GFN2-xTB calculator with fresh-context Fermi retry for biradicaloid seams."""

    def __init__(self, nums, pos_init, charge=BASE_CHARGE, uhf=0):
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
    for dkey in ("r_CN_L", "r_CS_L", "r_CDMA_L", "r_CDMA_R"):
        if dkey in restraints:
            t, k = restraints[dkey]
            e_r += 0.5 * k * (cvs[dkey] - t) ** 2
    for akey in ("butterfly_signed", "pyr_S_signed", "pyr_DMA_L_signed"):
        if akey in restraints:
            t, k = restraints[akey]
            e_r += 0.5 * k * (cvs[akey] - t) ** 2
    # Periodic 180-deg-symmetric TICT restraint: 1 - cos(2*(phi - target))
    if "tau_DMA_L" in restraints:
        t_deg, k = restraints["tau_DMA_L"]
        phi = np.radians(cvs["phi_DMA_L_deg"])
        e_r += k * (1.0 - np.cos(2.0 * (phi - np.radians(t_deg))))
    if "tau_DMA_R" in restraints:
        t_deg, k = restraints["tau_DMA_R"]
        phi = np.radians(cvs["phi_DMA_R_deg"])
        e_r += k * (1.0 - np.cos(2.0 * (phi - np.radians(t_deg))))
    return float(e_r)


def restraint_grad(pos, topo, restraints, eps=1e-5):
    g = np.zeros_like(pos)
    if not restraints:
        return g
    active_atoms = {
        topo["n_center"], topo["s_center"], topo["c_n_L"], topo["c_n_R"],
        topo["c_s_L"], topo["c_s_R"], topo["c_ar_L"], topo["c_ar_R"],
        topo["c_ortho_s_L"], topo["c_ortho_s_R"], topo["n_dma_L"], topo["n_dma_R"],
        topo["c_L_top"], topo["c_L_bot"], topo["c_R_top"], topo["c_R_bot"],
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


def rotate_group_around_axis(pos, origin_idx, axis_end_idx, group_idxs, angle_deg):
    if abs(angle_deg) < 1e-3:
        return pos
    p = pos.copy()
    o = p[origin_idx]
    ax = p[axis_end_idx] - o
    ax /= np.linalg.norm(ax) + 1e-15
    th = np.radians(angle_deg)
    c, s = np.cos(th), np.sin(th)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    R = np.eye(3) + s * K + (1.0 - c) * (K @ K)
    for gi in group_idxs:
        p[gi] = o + (p[gi] - o) @ R.T
    return p


def make_mb_seed(pos_base, topo, bfly_z=0.0, tau_L=0.0, tau_R=0.0, pyr_L_z=0.0, stretch_cs_L=0.0):
    p = pos_base.copy()
    if tau_L != 0.0:
        grp_L = [topo["c_L_top"], topo["c_L_bot"]] + topo["me_triads"][0] + topo["me_triads"][1]
        p = rotate_group_around_axis(p, topo["c_ar_L"], topo["n_dma_L"], grp_L, tau_L)
    if tau_R != 0.0:
        grp_R = [topo["c_R_top"], topo["c_R_bot"]] + topo["me_triads"][2] + topo["me_triads"][3]
        p = rotate_group_around_axis(p, topo["c_ar_R"], topo["n_dma_R"], grp_R, tau_R)
    if bfly_z != 0.0:
        p[topo["n_center"], 2] += bfly_z
        p[topo["s_center"], 2] += bfly_z
    if pyr_L_z != 0.0:
        p[topo["n_dma_L"], 2] += pyr_L_z
    if stretch_cs_L != 0.0:
        v = p[topo["c_s_L"]] - p[topo["s_center"]]
        u = v / (np.linalg.norm(v) + 1e-15)
        p[topo["s_center"]] -= 0.5 * stretch_cs_L * u
        p[topo["c_s_L"]] += 0.5 * stretch_cs_L * u
    p -= p.mean(axis=0, keepdims=True)
    return p


def has_valid_mb_topology(pos, topo):
    hb = np.asarray(topo["heavy_bonds_no_S"], dtype=int)
    hdists = np.linalg.norm(pos[hb[:, 0]] - pos[hb[:, 1]], axis=-1)
    if np.max(hdists) > 1.76 or np.min(hdists) < 1.15:
        return False
    ch = np.asarray(topo["ch_bonds"], dtype=int)
    cdists = np.linalg.norm(pos[ch[:, 0]] - pos[ch[:, 1]], axis=-1)
    if np.max(cdists) > 1.44 or np.min(cdists) < 0.85:
        return False
    r_csl = np.linalg.norm(pos[topo["c_s_L"]] - pos[topo["s_center"]])
    r_csr = np.linalg.norm(pos[topo["c_s_R"]] - pos[topo["s_center"]])
    if max(r_csl, r_csr) > 2.38 or min(r_csl, r_csr) < 1.45:
        return False
    return True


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
        options={"maxiter": maxiter, "gtol": 4e-4, "ftol": 1e-9},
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
    data_dir = repo_root / "data" / "methylene_blue"
    work_dir = repo_root / "scratch_work_mb"
    data_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    nums, symbols, pos0, topo = build_mb_g1296_topology()

    s0_res = _worker_optimize(("S0_min", "stationary", nums, pos0, topo, BASE_CHARGE, 0, None, 200, "Unconstrained planar C2v S0 minimum (phenothiazinium cation)"))
    pos_s0, ref_asym = make_asymmetric_g1296_template(s0_res["pos_raw"], topo)
    ref_s0 = pos_s0.copy()

    t1_res = _worker_optimize(("T1_min", "stationary", nums, pos_s0, topo, BASE_CHARGE, 2, None, 200, "Unconstrained variational T1(3pipi*) minimum"))
    pos_t1 = canonicalize_g1296(t1_res["pos_raw"], ref_s0, ref_asym, topo)

    tasks = []

    # A. 14 Additional Core Stationary, Type I Radical, TICT, and Seam Prototypes (16 Core Anchors total)
    core_specs = [
        ("Quintet_min", "surrogate_min", pos_t1, +1, 4, None, 160, "Variational Quintet (charge=+1, uhf=4, dual-wing pipi* expansion)"),
        ("TypeI_neutral_rad", "surrogate_min", pos_s0, 0, 1, None, 160, "Type I photoreduced neutral semiquinone radical MB. (charge=0, uhf=1)"),
        ("TypeI_folded_leuco", "surrogate_min", make_mb_seed(pos_s0, topo, bfly_z=0.35), 0, 1, {"butterfly_signed": (32.0, 0.008)}, 150, "Butterfly-folded Type I Leuco-MB-like neutral radical prototype"),
        ("Oxidized_dicat_rad", "surrogate_min", pos_s0, +2, 1, None, 160, "One-electron oxidized dication radical MB.2+ (charge=+2, uhf=1)"),
        ("S0_butterfly_boat", "stationary", make_mb_seed(pos_s0, topo, bfly_z=0.30), +1, 0, {"butterfly_signed": (28.0, 0.008)}, 150, "Butterfly-folded syn-boat S0 prototype"),
        ("T1_butterfly_boat", "surrogate_min", make_mb_seed(pos_t1, topo, bfly_z=0.32), +1, 2, {"butterfly_signed": (30.0, 0.008)}, 150, "Nogueira-Gonzalez SOC-active butterfly-folded T1 boat prototype"),
        ("TICT_single_90", "surrogate_min", make_mb_seed(pos_t1, topo, tau_L=88.0), +1, 2, {"tau_DMA_L": (90.0, 1.8)}, 150, "Single -N(CH3)2 90-deg twisted TICT triplet/CT prototype"),
        ("TICT_dual_90_90", "surrogate_min", make_mb_seed(pos_t1, topo, tau_L=88.0, tau_R=88.0), +1, 2, {"tau_DMA_L": (90.0, 1.8), "tau_DMA_R": (90.0, 1.8)}, 150, "Dual -N(CH3)2 (90, 90)-deg twisted biradicaloid prototype"),
        ("TS_DMA_S0_90", "stationary", make_mb_seed(pos_s0, topo, tau_L=88.0), +1, 0, {"tau_DMA_L": (90.0, 1.8)}, 150, "Ground-state -N(CH3)2 90-deg rotational barrier"),
        ("ISC_butterfly_npi", "seam_core", make_mb_seed(pos_t1, topo, bfly_z=0.26), +1, 2, {"butterfly_signed": (24.0, 0.007), "r_CN_L": (1.400, 45.0), "pyr_S_signed": (15.0, 0.006)}, 150, "N10/S5 lone-pair-mixed S1(1pipi*)/T2(3npi*) ISC prototype"),
        ("MECI_TICT_pyram", "seam_core", make_mb_seed(pos_t1, topo, bfly_z=0.22, tau_L=88.0, pyr_L_z=0.22), +1, 2, {"tau_DMA_L": (90.0, 1.8), "pyr_DMA_L_signed": (32.0, 0.006), "butterfly_signed": (22.0, 0.006)}, 150, "Pyramidalized 90-deg TICT + butterfly S1/S0 MECI prototype"),
        ("MECI_deep_butterfly", "seam_core", make_mb_seed(pos_t1, topo, bfly_z=0.44), +1, 2, {"butterfly_signed": (42.0, 0.008), "r_CN_L": (1.425, 45.0)}, 150, "Deep central-ring boat-puckered S1/S0 MECI prototype"),
        ("MECI_CS_stretch", "seam_core", make_mb_seed(pos_t1, topo, bfly_z=0.18, stretch_cs_L=0.22), +1, 2, {"r_CS_L": (1.980, 40.0), "butterfly_signed": (18.0, 0.005)}, 150, "Asymmetric thiazinium C-S pi-sigma* bond-elongation prototype"),
        ("MECI_CS_ring_open", "seam_core", make_mb_seed(pos_t1, topo, bfly_z=0.26, stretch_cs_L=0.38), +1, 2, {"r_CS_L": (2.150, 38.0), "butterfly_signed": (26.0, 0.006)}, 150, "Homolytic C-S thiazinium ring-opening S1/S0 biradicaloid prototype"),
    ]
    for nm, grp, sd, chg, uhf_v, rst, mit, dsc in core_specs:
        tasks.append((nm, grp, nums, sd, topo, chg, uhf_v, rst, mit, dsc))

    # B. 32 Symmetry-Unique Butterfly x Dual-TICT LAC Grid Nodes (16 on S0 + 16 on T1)
    # Under G1296, butterfly >= 0 and tau_DMA_L >= tau_DMA_R in [0, 90] deg define the fundamental cell.
    bfly_grid = [3.0, 13.0, 24.0, 35.0]
    tict_pairs = [(0.0, 0.0), (38.0, 0.0), (78.0, 0.0), (62.0, 62.0)]
    for i_bf, bf_d in enumerate(bfly_grid):
        for i_tc, (tl, tr) in enumerate(tict_pairs):
            rst_l = {"butterfly_signed": (bf_d, 0.007), "tau_DMA_L": (tl, 1.5), "tau_DMA_R": (tr, 1.5)}
            sd_s0 = make_mb_seed(pos_s0, topo, bfly_z=0.010 * bf_d + 0.03, tau_L=tl, tau_R=tr)
            sd_t1 = make_mb_seed(pos_t1, topo, bfly_z=0.010 * bf_d + 0.03, tau_L=tl, tau_R=tr)
            tasks.append((f"LAC_S0_{i_bf:02d}_{i_tc}", "lac_S0", nums, sd_s0, topo, +1, 0, rst_l, 120, f"S0 LAC bfly={bf_d:.0f} TICT=({tl:.0f},{tr:.0f})"))
            tasks.append((f"LAC_T1_{i_bf:02d}_{i_tc}", "lac_T1", nums, sd_t1, topo, +1, 2, rst_l, 120, f"T1 LAC bfly={bf_d:.0f} TICT=({tl:.0f},{tr:.0f})"))

    # C. 64 Multi-Dimensional Crossing-Seam Slice Nodes across 4 Photochemical Channels
    # 1) Butterfly x Central C-N10 Stretch x TICT ISC Slices: 5 x 2 x 2 = 20 nodes
    idx_s = 0
    for bf_t in (6.0, 15.0, 24.0, 33.0, 42.0):
        for rcn_t in (1.375, 1.430):
            for tl_t in (0.0, 48.0):
                rst_s = {"butterfly_signed": (bf_t, 0.007), "r_CN_L": (rcn_t, 45.0), "tau_DMA_L": (tl_t, 1.4)}
                sd_s = make_mb_seed(pos_t1, topo, bfly_z=0.010 * bf_t + 0.03, tau_L=tl_t)
                tasks.append((f"Seam_ButterflyISC_{idx_s:02d}", "seam_slice_ISC", nums, sd_s, topo, +1, 2, rst_s, 110, f"Butterfly ISC slice bfly={bf_t} rCN={rcn_t} tauL={tl_t}"))
                idx_s += 1

    # 2) TICT Torsion x Amino Pyramidalization x Butterfly S1/S0 MECI Slices: 3 x 3 x 2 = 18 nodes
    idx_t = 0
    for tl_t in (52.0, 72.0, 90.0):
        for bf_t in (5.0, 20.0, 35.0):
            for pyr_t in (16.0, 34.0):
                rst_t = {"tau_DMA_L": (tl_t, 1.6), "butterfly_signed": (bf_t, 0.006), "pyr_DMA_L_signed": (pyr_t, 0.006)}
                sd_t = make_mb_seed(pos_t1, topo, bfly_z=0.010 * bf_t + 0.02, tau_L=tl_t, pyr_L_z=0.007 * pyr_t)
                tasks.append((f"Seam_TICT_{idx_t:02d}", "seam_slice_TICT", nums, sd_t, topo, +1, 2, rst_t, 110, f"TICT MECI slice tauL={tl_t} bfly={bf_t} pyrN={pyr_t}"))
                idx_t += 1

    # 3) Asymmetric Thiazinium C-S Stretch / Ring-Opening pi-sigma* Slices: 7 x 2 = 14 nodes
    idx_cs = 0
    for rcs_t in (1.84, 1.91, 1.98, 2.05, 2.12, 2.19, 2.26):
        for bf_t in (6.0, 24.0):
            rst_cs = {"r_CS_L": (rcs_t, 42.0), "butterfly_signed": (bf_t, 0.006)}
            sd_cs = make_mb_seed(pos_t1, topo, bfly_z=0.010 * bf_t + 0.03, stretch_cs_L=rcs_t - 1.75)
            tasks.append((f"Seam_CSOpen_{idx_cs:02d}", "seam_slice_CS", nums, sd_cs, topo, +1, 2, rst_cs, 110, f"C-S ring-opening slice rCS={rcs_t} bfly={bf_t}"))
            idx_cs += 1

    # 4) Cyanine Symmetry-Breaking & Type I Leuco-Folded Slices: 4 x 3 = 12 nodes
    idx_cy = 0
    for rcd_l in (1.33, 1.42, 1.46, 1.50):
        for bf_t in (2.0, 18.0, 34.0):
            rst_cy = {"r_CDMA_L": (rcd_l, 45.0), "r_CDMA_R": (1.355, 40.0), "butterfly_signed": (bf_t, 0.006)}
            sd_cy = make_mb_seed(pos_t1, topo, bfly_z=0.010 * bf_t + 0.02, tau_L=35.0 if rcd_l > 1.43 else 0.0)
            tasks.append((f"Seam_Cyanine_{idx_cy:02d}", "seam_slice_cyanine", nums, sd_cy, topo, +1, 2, rst_cy, 110, f"Cyanine-asymmetry slice rCDMA_L={rcd_l} bfly={bf_t}"))
            idx_cy += 1

    print(f"Launching {len(tasks)} parallel Methylene Blue+ GFN2-xTB backbone optimizations across 4 workers...")
    with ProcessPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_worker_optimize, tasks))

    all_raw = [
        {"name": "S0_min", "group": "stationary", "charge_opt": +1, "uhf_opt": 0, "description": s0_res["description"], "pos_raw": pos_s0, "nit": s0_res["nit"]},
        {"name": "T1_min", "group": "stationary", "charge_opt": +1, "uhf_opt": 2, "description": t1_res["description"], "pos_raw": pos_t1, "nit": t1_res["nit"]},
    ] + results

    eval_s0 = FastXTBCalc(nums, pos_s0, charge=BASE_CHARGE, uhf=0)
    eval_t1 = FastXTBCalc(nums, pos_s0, charge=BASE_CHARGE, uhf=2)
    e_s0_ref, _ = eval_s0.eval(pos_s0)

    backbone_records = []
    for item in all_raw:
        p_can = canonicalize_g1296(item["pos_raw"], ref_s0, ref_asym, topo)
        if not has_valid_mb_topology(p_can, topo):
            continue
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

    print(f"Methylene Blue+ Stage 1 completed: {len(backbone_records)} G1296-canonicalized backbone nodes ({len(core_subset)} core anchors) in {time.time() - t0:.2f} s")
    for r in core_subset:
        print(
            f"  {r['name']:22s} | dE_S0={r['dE_S0_eV']:6.3f} | dE_T1={r['dE_T1_eV']:6.3f} | "
            f"bfly={r['butterfly_deg']:5.1f} | TICT=({r['tau_DMA_max_deg']:4.1f},{r['tau_DMA_min_deg']:4.1f}) | "
            f"rCS={r['r_CS_max']:.3f} | rCN={r['r_CN_max']:.3f}"
        )


if __name__ == "__main__":
    main()
