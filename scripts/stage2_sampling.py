"""Stage 2: Fast Multi-Modal Geometry Sampling for Benzophenone on Laptop CPU.

Combines:
1. Semi-numerical GFN2-xTB Hessians at S0_min and T1_min -> Projected Harmonic Wigner
   ensembles (projecting out soft torsions < 150 cm^-1 to avoid rectilinear C-H stretching).
2. Geodesic interpolations across 9 photophysical channels + zero-point reaction-tube clouds
   + extended C=O stretch / pyramidalization seam grid.
3. Dual-surface elevated-temperature Langevin MD (550 K and 850 K) on BOTH S0 (uhf=0)
   and variational T1 (uhf=2).
"""

import json
import os
import time
import numpy as np
from scipy.spatial.transform import Rotation
from ase.data import atomic_masses
from ase.units import Bohr, Hartree, fs, kB
from geodesic_interpolate.interpolation import redistribute
from geodesic_interpolate.geodesic import Geodesic

from stage1_anchors import FastXTBCalc, compute_cvs


# Constants for Wigner harmonic sampling
AMU_TO_ME = 1822.888486209  # electron masses per amu
HARTREE_TO_CM1 = 219474.63136320


def kabsch_align(P, Q):
    """Aligns P onto reference Q (both N x 3) via Kabsch algorithm without reflection."""
    P_c = P - P.mean(axis=0, keepdims=True)
    Q_c = Q - Q.mean(axis=0, keepdims=True)
    H = P_c.T @ Q_c
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = U @ D @ Vt
    return P_c @ R + Q.mean(axis=0, keepdims=True)


def compute_hessian_and_modes(nums, pos_eq, uhf=0, delta_ang=0.005):
    """Computes semi-numerical GFN2-xTB Hessian and mass-weighted normal modes."""
    t0 = time.time()
    calc = FastXTBCalc(nums, pos_eq, uhf=uhf)
    e0, _ = calc.eval(pos_eq)
    n_atoms = len(nums)
    ndof = 3 * n_atoms
    hess_ev_ang2 = np.zeros((ndof, ndof), dtype=float)

    x_eq = pos_eq.ravel().copy()
    for i in range(ndof):
        xp = x_eq.copy()
        xm = x_eq.copy()
        xp[i] += delta_ang
        xm[i] -= delta_ang
        _, gp = calc.eval(xp.reshape(-1, 3))
        _, gm = calc.eval(xm.reshape(-1, 3))
        hess_ev_ang2[:, i] = (gp.ravel() - gm.ravel()) / (2.0 * delta_ang)

    # Symmetrize Hessian
    hess_ev_ang2 = 0.5 * (hess_ev_ang2 + hess_ev_ang2.T)
    # Convert eV / Ang^2 -> Hartree / Bohr^2
    hess_au = hess_ev_ang2 * (Bohr ** 2 / Hartree)

    masses_amu = np.array([atomic_masses[z] for z in nums], dtype=float)
    masses_au = np.repeat(masses_amu * AMU_TO_ME, 3)
    inv_sqrt_m = 1.0 / np.sqrt(masses_au)
    mw_hess = hess_au * np.outer(inv_sqrt_m, inv_sqrt_m)

    eigvals, eigvecs = np.linalg.eigh(mw_hess)
    freqs_cm1 = np.sign(eigvals) * np.sqrt(np.abs(eigvals)) * HARTREE_TO_CM1

    print(
        f"Hessian (uhf={uhf}) done in {time.time() - t0:.2f} s | "
        f"lowest vibs (after 6 TR): {np.round(freqs_cm1[6:14], 1)} cm^-1 | "
        f"highest vib: {freqs_cm1[-1]:.1f} cm^-1"
    )
    return freqs_cm1, eigvals, eigvecs, inv_sqrt_m


def sample_projected_wigner(pos_eq, freqs_cm1, eigvals, eigvecs, inv_sqrt_m, n_samples, rng, scale=1.0, cutoff_cm1=150.0):
    """Samples T=0 K Wigner coordinates projecting out TR and soft torsions (< cutoff_cm1)."""
    # Keep real vibrations above cutoff_cm1 (excludes 6 TR modes and soft phenyl torsions)
    active_mask = freqs_cm1 >= cutoff_cm1
    omega_au = np.sqrt(eigvals[active_mask])  # in atomic units (Hartree / hbar)
    # For T=0 K Wigner distribution of harmonic oscillator: Q_k ~ N(0, sigma_Q^2), sigma_Q = sqrt(1 / (2 * omega_k))
    sigma_q = scale * np.sqrt(1.0 / (2.0 * omega_au))  # shape (n_active,)
    L_active = eigvecs[:, active_mask]  # (3N, n_active)

    z = rng.standard_normal(size=(n_samples, len(omega_au)))
    q_samples = z * sigma_q[None, :]  # mass-weighted normal coords in a.u.
    dx_bohr = (q_samples @ L_active.T) * inv_sqrt_m[None, :]  # Cartesian Bohr displacements
    dx_ang = dx_bohr * Bohr
    geoms = pos_eq[None, :, :] + dx_ang.reshape(n_samples, -1, 3)
    return geoms, int(np.sum(active_mask))


def build_geodesic_paths(symbols, anchor_map, n_images=18):
    """Generates smooth geodesic interpolation pathways across key anchor pairs."""
    pairs = [
        ("S0_min_P", "T1_min"),
        ("S0_min_P", "TS_S0_perp"),
        ("TS_S0_perp", "S0_min_M"),
        ("S0_min_P", "TS_S0_planar"),
        ("S0_min_P", "ISC_doorway_S1T2"),
        ("ISC_doorway_S1T2", "ISC_pyramidal_S1T1"),
        ("T1_min", "ISC_pyramidal_S1T1"),
        ("ISC_pyramidal_S1T1", "MECI_S1S0_pyr_twist"),
        ("T1_min", "TICT_perp_triplet"),
        ("TICT_perp_triplet", "MECI_S1S0_pyr_twist"),
        ("ISC_pyramidal_S1T1", "MECI_S1S0_stretched_CO"),
        ("T1_min", "Seam_ortho_attack"),
    ]
    all_frames = []
    all_labels = []
    for a_name, b_name in pairs:
        pa = np.array(anchor_map[a_name], dtype=float)
        pb = kabsch_align(np.array(anchor_map[b_name], dtype=float), pa)
        raw_path = redistribute(symbols, [pa, pb], n_images, tol=1e-2)
        geo = Geodesic(symbols, raw_path, scaler=1.7, threshold=3.0, log_level=40, friction=1e-3)
        geo.smooth(tol=2e-3, max_iter=40, log_level=40)
        smoothed = np.array(geo.path, dtype=float)
        # Keep interior images (endpoints are already in anchors)
        for idx in range(1, len(smoothed) - 1):
            all_frames.append(smoothed[idx])
            all_labels.append(f"geodesic:{a_name}->{b_name}:{idx}")
    return np.array(all_frames, dtype=float), all_labels


def build_extended_co_seam_fan(anchor_map, topo, freqs_t1, eigvals_t1, eigvecs_t1, inv_sqrt_m, rng):
    """Explicitly scans extended C=O stretching (1.32-1.54 A) and pyramidalization around seam prototypes."""
    frames = []
    labels = []
    o_idx = topo["o_idx"]
    c_idx = topo["c_carb"]

    base_names = ["T1_min", "ISC_pyramidal_S1T1", "MECI_S1S0_pyr_twist", "MECI_S1S0_stretched_CO"]
    for bname in base_names:
        p_base = np.array(anchor_map[bname], dtype=float)
        v_co = p_base[o_idx] - p_base[c_idx]
        r0 = np.linalg.norm(v_co)
        u_co = v_co / r0
        # Stretch C=O cleanly across 1.24 .. 1.54 A while adding small stiff-mode ZPE jitter
        for r_target in np.linspace(1.24, 1.54, 12):
            p_mod = p_base.copy()
            p_mod[o_idx] = p_base[c_idx] + u_co * r_target
            jitter, _ = sample_projected_wigner(
                p_mod, freqs_t1, eigvals_t1, eigvecs_t1, inv_sqrt_m, 2, rng, scale=0.35, cutoff_cm1=250.0
            )
            for j_frame in jitter:
                frames.append(j_frame)
                labels.append(f"seam_fan:{bname}:rCO_{r_target:.2f}")
    return np.array(frames, dtype=float), labels


def run_langevin_md(nums, pos_init, uhf, temp_K, n_steps, save_every, rng, label_prefix, dt_fs=1.0, gamma_fs=0.015):
    """Fast BAOAB Langevin MD directly on reusable GFN2-xTB calculator."""
    calc = FastXTBCalc(nums, pos_init, uhf=uhf)
    masses = np.array([atomic_masses[z] for z in nums], dtype=float)[:, None]  # amu, shape (N, 1)

    # Convert to ASE native dynamic time unit
    dt = dt_fs * fs
    gamma = gamma_fs / fs

    pos = pos_init.copy()
    # Maxwell-Boltzmann initial velocities
    sigma_v = np.sqrt(kB * temp_K / masses)
    vel = rng.standard_normal(size=pos.shape) * sigma_v
    vel -= (masses * vel).sum(axis=0, keepdims=True) / masses.sum()

    e_pot, grad = calc.eval(pos)
    forces = -grad

    c1 = np.exp(-gamma * dt)
    c2 = np.sqrt(1.0 - c1 ** 2)

    saved_pos = []
    saved_e = []
    saved_labels = []

    for step in range(1, n_steps + 1):
        # B (half kick)
        vel += 0.5 * dt * (forces / masses)
        # A (half drift)
        pos += 0.5 * dt * vel
        # O (Ornstein-Uhlenbeck thermostat)
        vel = c1 * vel + c2 * sigma_v * rng.standard_normal(size=pos.shape)
        # Remove COM drift
        vel -= (masses * vel).sum(axis=0, keepdims=True) / masses.sum()
        # A (half drift)
        pos += 0.5 * dt * vel
        pos -= pos.mean(axis=0, keepdims=True)
        # Evaluate new forces
        e_pot, grad = calc.eval(pos)
        forces = -grad
        # B (half kick)
        vel += 0.5 * dt * (forces / masses)

        if step % save_every == 0:
            saved_pos.append(pos.copy())
            saved_e.append(e_pot)
            saved_labels.append(f"{label_prefix}:step_{step}")

    return np.array(saved_pos, dtype=float), np.array(saved_e, dtype=float), saved_labels


def has_steric_clash(pos, nums):
    """Fast physical sanity filter preventing nuclear overlaps or broken covalent C-H/C-C bonds."""
    diff = pos[:, None, :] - pos[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(dist, 99.0)

    is_h = nums == 1
    hh_mask = np.outer(is_h, is_h)
    xh_mask = np.outer(~is_h, is_h) | np.outer(is_h, ~is_h)
    xx_mask = np.outer(~is_h, ~is_h)

    if np.min(dist[hh_mask]) < 1.30:
        return True
    if np.min(dist[xh_mask]) < 0.84:
        return True
    if np.min(dist[xx_mask]) < 1.08:
        return True
    # Also ensure every H stays bound within 1.45 A of at least one heavy atom (no spurious H dissociation)
    for h_i in np.where(is_h)[0]:
        if np.min(dist[h_i, ~is_h]) > 1.42:
            return True
    return False


def main():
    t_start = time.time()
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    with open(os.path.join(out_dir, "skeletal_anchors_11.json")) as f:
        s1 = json.load(f)

    topo = s1["topology"]
    nums = np.array(topo["nums"], dtype=int)
    symbols = topo["symbols"]
    anchor_map = {a["name"]: np.array(a["pos"], dtype=float) for a in s1["anchors"]}

    rng = np.random.default_rng(20261130)

    # 1. Hessians & Projected Harmonic Wigner Ensembles
    freqs_s0, eig_s0, vec_s0, inv_m = compute_hessian_and_modes(nums, anchor_map["S0_min_P"], uhf=0)
    freqs_t1, eig_t1, vec_t1, _ = compute_hessian_and_modes(nums, anchor_map["T1_min"], uhf=2)

    w_s0_1x, n_act_s0 = sample_projected_wigner(anchor_map["S0_min_P"], freqs_s0, eig_s0, vec_s0, inv_m, 1400, rng, scale=1.0, cutoff_cm1=150.0)
    w_s0_hot, _ = sample_projected_wigner(anchor_map["S0_min_M"], freqs_s0, eig_s0, vec_s0, inv_m, 600, rng, scale=1.25, cutoff_cm1=150.0)
    w_t1_1x, n_act_t1 = sample_projected_wigner(anchor_map["T1_min"], freqs_t1, eig_t1, vec_t1, inv_m, 1400, rng, scale=1.0, cutoff_cm1=150.0)
    w_t1_hot, _ = sample_projected_wigner(anchor_map["T1_min"], freqs_t1, eig_t1, vec_t1, inv_m, 600, rng, scale=1.25, cutoff_cm1=150.0)
    print(f"Sampled 4,000 Wigner geometries (active modes >=150 cm^-1: S0={n_act_s0}/66, T1={n_act_t1}/66)")

    # 2. Geodesic Pathways + Vibrational Reaction-Tube Perturbations + Extended Seam Fan
    t_geo = time.time()
    geo_frames, geo_labels = build_geodesic_paths(symbols, anchor_map, n_images=18)
    tube_frames = []
    tube_labels = []
    for gf, gl in zip(geo_frames, geo_labels):
        jit, _ = sample_projected_wigner(gf, freqs_t1, eig_t1, vec_t1, inv_m, 3, rng, scale=0.35, cutoff_cm1=220.0)
        for j_idx, jf in enumerate(jit):
            tube_frames.append(jf)
            tube_labels.append(f"{gl}:tube_{j_idx}")
    tube_frames = np.array(tube_frames, dtype=float)

    fan_frames, fan_labels = build_extended_co_seam_fan(anchor_map, topo, freqs_t1, eig_t1, vec_t1, inv_m, rng)
    print(
        f"Geodesics ({len(geo_frames)}) + Reaction tubes ({len(tube_frames)}) + Seam fan ({len(fan_frames)}) "
        f"built in {time.time() - t_geo:.2f} s"
    )

    # 3. Dual-Surface Langevin MD (S0 and variational T1)
    t_md = time.time()
    md_runs = [
        (anchor_map["S0_min_P"], 0, 550.0, 900, 2, "MD_S0_550K"),
        (anchor_map["TS_S0_perp"], 0, 850.0, 900, 2, "MD_S0_850K"),
        (anchor_map["T1_min"], 2, 550.0, 900, 2, "MD_T1_550K"),
        (anchor_map["ISC_pyramidal_S1T1"], 2, 850.0, 900, 2, "MD_T1_850K"),
    ]
    md_pos_list = []
    md_labels = []
    for seed_p, uhf_v, temp_v, nst, sev, pref in md_runs:
        t_sub = time.time()
        p_arr, _, lbls = run_langevin_md(nums, seed_p, uhf_v, temp_v, nst, sev, rng, pref)
        md_pos_list.append(p_arr)
        md_labels.extend(lbls)
        print(f"  {pref:14s}: {len(p_arr)} frames ({nst} steps) in {time.time() - t_sub:.2f} s")
    md_frames = np.concatenate(md_pos_list, axis=0)
    print(f"Dual-surface Langevin MD total: {len(md_frames)} frames in {time.time() - t_md:.2f} s")

    # Pool all candidates (anchors first!)
    anchor_frames = np.array([a["pos"] for a in s1["anchors"]], dtype=float)
    anchor_labels = [f"anchor:{a['name']}" for a in s1["anchors"]]

    sources = [
        (anchor_frames, anchor_labels, "anchor"),
        (geo_frames, geo_labels, "geodesic"),
        (tube_frames, tube_labels, "geodesic_tube"),
        (fan_frames, fan_labels, "seam_fan"),
        (w_s0_1x, [f"wigner_S0_1x:{i}" for i in range(len(w_s0_1x))], "wigner_S0"),
        (w_s0_hot, [f"wigner_S0_1.25x:{i}" for i in range(len(w_s0_hot))], "wigner_S0"),
        (w_t1_1x, [f"wigner_T1_1x:{i}" for i in range(len(w_t1_1x))], "wigner_T1"),
        (w_t1_hot, [f"wigner_T1_1.25x:{i}" for i in range(len(w_t1_hot))], "wigner_T1"),
        (md_frames[:900], md_labels[:900], "md_S0"),
        (md_frames[900:], md_labels[900:], "md_T1"),
    ]

    clean_pos = []
    clean_labels = []
    clean_cats = []
    n_clashed = 0

    for arr, lbls, cat in sources:
        for p, l in zip(arr, lbls):
            if cat != "anchor" and has_steric_clash(p, nums):
                n_clashed += 1
                continue
            p_centered = p - p.mean(axis=0, keepdims=True)
            clean_pos.append(p_centered)
            clean_labels.append(l)
            clean_cats.append(cat)

    clean_pos = np.array(clean_pos, dtype=float)
    out_npz = os.path.join(out_dir, "stage2_raw_pool.npz")
    np.savez_compressed(
        out_npz,
        positions=clean_pos,
        labels=np.array(clean_labels),
        categories=np.array(clean_cats),
        freqs_s0_cm1=freqs_s0,
        freqs_t1_cm1=freqs_t1,
    )
    print(
        f"\nSaved {len(clean_pos)} clash-free candidate geometries (rejected {n_clashed} steric clashes) "
        f"to {out_npz} in {time.time() - t_start:.2f} s total."
    )


if __name__ == "__main__":
    main()
