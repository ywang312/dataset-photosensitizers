"""Stage 2A (Thioxanthone / 9H-Thioxanthen-9-one, C13H8OS, 63 DOFs):
30 Parallel 63-DOF Hessians, Sobol-Wigner LAC Fibers, 1D/2D 105-Pair Vibronic Stencils,
Sulfur-Ketyl pipi*-CT Surrogate Clouds, and Multi-D Seam Slices + Geodesics.
"""

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time
import numpy as np
from scipy.stats import norm, qmc
from ase.data import atomic_masses
from ase.units import Bohr, Hartree
from geodesic_interpolate.interpolation import redistribute
from geodesic_interpolate.geodesic import Geodesic

from stage1_anchors_and_grids import FastXTBCalc, compute_cvs, kabsch_align


AMU_TO_ME = 1822.888486209
HARTREE_TO_CM1 = 219474.63136320


def has_steric_clash(pos, nums, topo=None):
    diff = pos[:, None, :] - pos[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(dist, 99.0)

    is_h = nums == 1
    is_s = nums == 16
    hh_mask = np.outer(is_h, is_h)
    xh_mask = np.outer(~is_h, is_h) | np.outer(is_h, ~is_h)
    xx_mask = np.outer(~is_h, ~is_h)
    sx_mask = np.outer(is_s, (~is_h) & (~is_s)) | np.outer((~is_h) & (~is_s), is_s)

    if np.min(dist[hh_mask]) < 1.28:
        return True
    if np.min(dist[xh_mask]) < 0.83:
        return True
    if np.min(dist[xx_mask]) < 1.07:
        return True
    if np.min(dist[sx_mask]) < 1.35:
        return True
    for h_i in np.where(is_h)[0]:
        if np.min(dist[h_i, ~is_h]) > 1.44:
            return True
    if topo is not None:
        for ia, ib in topo["cc_bonds"]:
            if dist[ia, ib] > 1.78 or dist[ia, ib] < 1.15:
                return True
        if dist[topo["o_carb"], topo["c9_carb"]] > 1.70:
            return True
        if dist[topo["s10"], topo["c_s_L"]] > 2.38 or dist[topo["s10"], topo["c_s_R"]] > 2.38:
            return True
    return False


def _worker_hessian(task):
    os.environ["OMP_NUM_THREADS"] = "1"
    name, nums, pos_eq, charge, uhf, delta_ang = task
    calc = FastXTBCalc(nums, pos_eq, charge=charge, uhf=uhf)
    calc.eval(pos_eq)
    ndof = 3 * len(nums)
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

    hess_ev_ang2 = 0.5 * (hess_ev_ang2 + hess_ev_ang2.T)
    hess_au = hess_ev_ang2 * (Bohr ** 2 / Hartree)

    masses_amu = np.array([atomic_masses[z] for z in nums], dtype=float)
    masses_au = np.repeat(masses_amu * AMU_TO_ME, 3)
    inv_sqrt_m = 1.0 / np.sqrt(masses_au)
    mw_hess = hess_au * np.outer(inv_sqrt_m, inv_sqrt_m)

    eigvals, eigvecs = np.linalg.eigh(mw_hess)
    freqs_cm1 = np.sign(eigvals) * np.sqrt(np.abs(eigvals)) * HARTREE_TO_CM1
    return name, freqs_cm1, eigvals, eigvecs, inv_sqrt_m


def rotate_eigvecs(eigvecs, P_src, Q_dst):
    P_c = P_src - P_src.mean(axis=0, keepdims=True)
    Q_c = Q_dst - Q_dst.mean(axis=0, keepdims=True)
    U, _, Vt = np.linalg.svd(P_c.T @ Q_c)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = U @ np.diag([1.0, 1.0, d]) @ Vt
    n_atoms = P_src.shape[0]
    v_rot = np.einsum("aij,ik->akj", eigvecs.reshape(n_atoms, 3, -1), R)
    return v_rot.reshape(3 * n_atoms, -1)


def sample_sobol_wigner(pos_eq, freqs_cm1, eigvals, eigvecs, inv_sqrt_m, n_samples, seed, scale=1.0, cutoff_cm1=125.0):
    active_mask = freqs_cm1 >= cutoff_cm1
    n_act = int(np.sum(active_mask))
    omega_au = np.sqrt(eigvals[active_mask])
    sigma_q = scale * np.sqrt(1.0 / (2.0 * omega_au))
    L_act = eigvecs[:, active_mask]

    sampler = qmc.Sobol(d=n_act, scramble=True, seed=seed)
    u = sampler.random(n_samples)
    z = norm.ppf(np.clip(u, 1e-5, 1.0 - 1e-5))
    q_samples = z * sigma_q[None, :]
    dx_ang = ((q_samples @ L_act.T) * inv_sqrt_m[None, :]) * Bohr
    return pos_eq[None, :, :] + dx_ang.reshape(n_samples, -1, 3)


def rank_active_tx_modes(pos_eq, freqs_cm1, eigvals, eigvecs, inv_sqrt_m, pos_other, topo, cutoff_cm1=125.0, top_k=15):
    """Ranks top_k stiff modes driving C9=O, C-S sym/asym stretch, butterfly folding, C=O/S pyramidalization, & benzo BLA."""
    active_idx = np.where(freqs_cm1 >= cutoff_cm1)[0]
    base_cvs = compute_cvs(pos_eq, topo)
    tuning_vec = (pos_other - pos_eq).ravel()
    tuning_vec /= np.linalg.norm(tuning_vec) + 1e-15

    scores = []
    for k in active_idx:
        sigma_q = np.sqrt(1.0 / (2.0 * np.sqrt(eigvals[k])))
        dx_ang = (sigma_q * eigvecs[:, k] * inv_sqrt_m) * Bohr
        c_disp = compute_cvs(pos_eq + dx_ang.reshape(-1, 3), topo)

        d_rco = abs(c_disp["r_CO"] - base_cvs["r_CO"]) / 0.024
        d_cs_sym = (abs(c_disp["r_CS_L"] - base_cvs["r_CS_L"]) + abs(c_disp["r_CS_R"] - base_cvs["r_CS_R"])) / 0.030
        d_cs_asym = abs(c_disp["asym_CS"] - base_cvs["asym_CS"]) / 0.022
        d_bfly = abs(c_disp["butterfly_signed"] - base_cvs["butterfly_signed"]) / 3.0
        d_pyr_co = abs(c_disp["pyr_CO_signed"] - base_cvs["pyr_CO_signed"]) / 3.2
        d_pyr_s = abs(c_disp["pyr_S_signed"] - base_cvs["pyr_S_signed"]) / 3.2
        d_quin = abs(c_disp["asym_quinoid"] - base_cvs["asym_quinoid"]) / 0.018
        proj_tun = abs(np.dot(dx_ang / (np.linalg.norm(dx_ang) + 1e-15), tuning_vec)) * 3.0

        score = (
            3.8 * d_rco
            + 3.2 * d_cs_sym
            + 3.0 * d_cs_asym
            + 2.8 * d_bfly
            + 3.0 * d_pyr_co
            + 2.2 * d_pyr_s
            + 2.4 * d_quin
            + proj_tun
        )
        scores.append((score, int(k)))

    scores.sort(reverse=True)
    return [k for _, k in scores[:top_k]]


def generate_1d_and_2d_stencils(pos_eq, freqs_cm1, eigvals, eigvecs, inv_sqrt_m, active_modes, ref_tag, seed, cutoff_cm1=125.0, add_2d=True):
    frames, labels = [], []
    stiff_idx = np.where(freqs_cm1 >= cutoff_cm1)[0]

    for k in stiff_idx:
        sigma_q = np.sqrt(1.0 / (2.0 * np.sqrt(eigvals[k])))
        unit_dx = (eigvecs[:, k] * inv_sqrt_m * Bohr).reshape(-1, 3)
        for amp in (-1.85, -0.90, 0.90, 1.85):
            frames.append(pos_eq + (amp * sigma_q) * unit_dx)
            labels.append(f"stencil1D:{ref_tag}:m{k}:{amp:+.2f}")

    if add_2d:
        n_pairs = len(active_modes) * (len(active_modes) - 1) // 2
        grid_vals = (-1.55, -0.70, 0.70, 1.55)
        bath_jitter = (
            sample_sobol_wigner(pos_eq, freqs_cm1, eigvals, eigvecs, inv_sqrt_m, n_pairs * 16, seed + 77, scale=0.22, cutoff_cm1=cutoff_cm1)
            - pos_eq[None, :, :]
        )
        b_cursor = 0
        for idx_a in range(len(active_modes)):
            ka = active_modes[idx_a]
            sa = np.sqrt(1.0 / (2.0 * np.sqrt(eigvals[ka])))
            dxa = (eigvecs[:, ka] * inv_sqrt_m * Bohr).reshape(-1, 3)
            for idx_b in range(idx_a + 1, len(active_modes)):
                kb = active_modes[idx_b]
                sb = np.sqrt(1.0 / (2.0 * np.sqrt(eigvals[kb])))
                dxb = (eigvecs[:, kb] * inv_sqrt_m * Bohr).reshape(-1, 3)
                for ga in grid_vals:
                    for gb in grid_vals:
                        base_2d = pos_eq + (ga * sa) * dxa + (gb * sb) * dxb
                        if (b_cursor % 2) == 1:
                            base_2d = base_2d + bath_jitter[b_cursor]
                        frames.append(base_2d)
                        labels.append(f"stencil2D:{ref_tag}:m{ka}_m{kb}")
                        b_cursor += 1

    return np.array(frames, dtype=float), labels


def main():
    t0 = time.time()
    repo_root = Path(__file__).resolve().parent.parent.parent
    work_dir = repo_root / "scratch_work_tx"

    with open(work_dir / "stage1_backbone.json") as f:
        bdata = json.load(f)

    topo = bdata["topology"]
    nums = np.array(topo["nums"], dtype=int)
    symbols = topo["symbols"]
    backbone = bdata["backbone"]
    bmap = {r["name"]: r for r in backbone}

    lac_s0_nodes = [r for r in backbone if r["group"] == "lac_S0"]
    lac_t1_nodes = [r for r in backbone if r["group"] == "lac_T1"]

    hess_names = [
        "S0_min",
        "T1_min",
        "Quintet_min",
        "Radical_cation_min",
        "Radical_anion_min",
        "CT_sulfonium_ketyl",
        "T_left_benzo_loc",
        "T_boat_folded",
        "S0_boat_folded",
        "S0_anti_chair",
        "ISC_4state_S2S1T2T1",
        "ISC_carbonyl_npi",
        "MECI_carbonyl_pyr",
        "MECI_butterfly_pucker",
        "MECI_CS_stretch",
        "MECI_CS_ring_open",
    ]
    hess_targets = [bmap[nm] for nm in hess_names if nm in bmap]
    for r in lac_s0_nodes[::2][:7]:
        hess_targets.append(r)
    for r in lac_t1_nodes[::2][:7]:
        hess_targets.append(r)

    hess_tasks = [(r["name"], nums, np.array(r["pos"], dtype=float), r["charge_opt"], r["uhf_opt"], 0.005) for r in hess_targets]
    print(f"Computing {len(hess_tasks)} full 63-DOF Thioxanthone Hessians across 4 workers...")
    t_h = time.time()
    with ProcessPoolExecutor(max_workers=4) as ex:
        hess_results = list(ex.map(_worker_hessian, hess_tasks))
    print(f"Completed {len(hess_results)} Hessians in {time.time() - t_h:.2f} s")

    hess_dict = {
        nm: {"freqs": fr, "eigvals": ev, "eigvecs": vec, "inv_m": invm, "pos": np.array(bmap[nm]["pos"], dtype=float)}
        for nm, fr, ev, vec, invm in hess_results
    }

    def get_local_modes(node_rec):
        nm = node_rec["name"]
        p_node = np.array(node_rec["pos"], dtype=float)
        if nm in hess_dict:
            hd = hess_dict[nm]
            return hd["freqs"], hd["eigvals"], hd["eigvecs"], hd["inv_m"]
        cand_names = [k for k in hess_dict if bmap[k]["uhf_opt"] == node_rec["uhf_opt"]]
        if not cand_names:
            cand_names = list(hess_dict.keys())
        best_k = min(cand_names, key=lambda k: kabsch_align(hess_dict[k]["pos"], p_node)[1])
        hd = hess_dict[best_k]
        return hd["freqs"], hd["eigvals"], rotate_eigvecs(hd["eigvecs"], hd["pos"], p_node), hd["inv_m"]

    # Stratum 1: LAC Grid x Multi-Shell Randomized Sobol-Wigner Fibers
    s1_frames, s1_labels = [], []
    fiber_nodes = [("S0_min", 256), ("T1_min", 256)]
    for nm in ("S0_boat_folded", "S0_anti_chair"):
        if nm in bmap:
            fiber_nodes.append((nm, 64))
    for r in lac_s0_nodes + lac_t1_nodes:
        fiber_nodes.append((r["name"], 64))

    seed_counter = 3000
    for nm, n_per_shell in fiber_nodes:
        rec = bmap[nm]
        p_eq = np.array(rec["pos"], dtype=float)
        fr, ev, vec, invm = get_local_modes(rec)
        s1_frames.append(p_eq[None, :, :])
        s1_labels.append([f"lac_node:{nm}"])
        for sh_scale in (0.75, 1.05, 1.38):
            wb = sample_sobol_wigner(p_eq, fr, ev, vec, invm, n_per_shell, seed_counter, scale=sh_scale, cutoff_cm1=125.0)
            seed_counter += 1
            s1_frames.append(wb)
            s1_labels.append([f"sobol_wigner:{nm}:{sh_scale:.2f}x:{i}" for i in range(len(wb))])
    s1_pos = np.concatenate(s1_frames, axis=0)
    s1_lbl = [x for sub in s1_labels for x in sub]

    # Stratum 2: 1D All-Mode + 2D 105-Pair Active Vibronic Stencils
    hd_s0 = hess_dict["S0_min"]
    hd_t1 = hess_dict["T1_min"]
    act_s0 = rank_active_tx_modes(hd_s0["pos"], hd_s0["freqs"], hd_s0["eigvals"], hd_s0["eigvecs"], hd_s0["inv_m"], hd_t1["pos"], topo, top_k=15)
    act_t1 = rank_active_tx_modes(hd_t1["pos"], hd_t1["freqs"], hd_t1["eigvals"], hd_t1["eigvecs"], hd_t1["inv_m"], hd_s0["pos"], topo, top_k=15)
    print("Top 15 active Thioxanthone S0 mode freqs (cm^-1):", np.round(hd_s0["freqs"][act_s0], 1))
    print("Top 15 active Thioxanthone T1 mode freqs (cm^-1):", np.round(hd_t1["freqs"][act_t1], 1))

    st_frames, st_labels = [], []
    for ref_nm, act_m, do_2d, sd_i in [
        ("S0_min", act_s0, True, 5100),
        ("T1_min", act_t1, True, 5200),
        ("ISC_4state_S2S1T2T1", act_t1, False, 5300),
        ("CT_sulfonium_ketyl", act_t1, False, 5400),
        ("Quintet_min", act_t1, False, 5500),
    ]:
        if ref_nm not in hess_dict:
            continue
        hd = hess_dict[ref_nm]
        f_arr, l_arr = generate_1d_and_2d_stencils(hd["pos"], hd["freqs"], hd["eigvals"], hd["eigvecs"], hd["inv_m"], act_m, ref_nm, sd_i, add_2d=do_2d)
        st_frames.append(f_arr)
        st_labels.extend(l_arr)
    s2_pos = np.concatenate(st_frames, axis=0)
    s2_lbl = st_labels

    # Stratum 3A: Sulfur-Ketyl pipi* & CT Spin/Charge Surrogate Sobol-Wigner Clouds
    surr_names = [
        "Quintet_min",
        "Radical_cation_min",
        "Radical_anion_min",
        "CT_sulfonium_ketyl",
        "T_left_benzo_loc",
        "T_boat_folded",
    ]
    s3_frames, s3_labels = [], []
    for nm in surr_names:
        if nm not in bmap:
            continue
        rec = bmap[nm]
        p_eq = np.array(rec["pos"], dtype=float)
        fr, ev, vec, invm = get_local_modes(rec)
        s3_frames.append(p_eq[None, :, :])
        s3_labels.append([f"surrogate_anchor:{nm}"])
        for sh_scale in (0.80, 1.12, 1.42):
            wb = sample_sobol_wigner(p_eq, fr, ev, vec, invm, 128, seed_counter, scale=sh_scale, cutoff_cm1=125.0)
            seed_counter += 1
            s3_frames.append(wb)
            s3_labels.append([f"surrogate_wigner:{nm}:{sh_scale:.2f}x:{i}" for i in range(len(wb))])
    s3_pos = np.concatenate(s3_frames, axis=0)
    s3_lbl = [x for sub in s3_labels for x in sub]

    # Stratum 4: Multi-D Seam Slices + Local Stencils + 25 Geodesic Pathways + Explicit C=O & C-S Scans
    t_s4 = time.time()
    seam_nodes = [r for r in backbone if r["group"].startswith("seam_")]
    s4_frames, s4_labels = [], []

    for r in seam_nodes:
        nm = r["name"]
        p_eq = np.array(r["pos"], dtype=float)
        fr, ev, vec, invm = get_local_modes(r)
        s4_frames.append(p_eq[None, :, :])
        s4_labels.append([f"seam_backbone:{nm}"])
        for sh_scale, cnt in ((0.55, 16), (1.05, 32)):
            wb = sample_sobol_wigner(p_eq, fr, ev, vec, invm, cnt, seed_counter, scale=sh_scale, cutoff_cm1=155.0)
            seed_counter += 1
            s4_frames.append(wb)
            s4_labels.append([f"seam_stencil:{nm}:{sh_scale:.2f}x:{i}" for i in range(len(wb))])

    geo_pairs = [
        ("S0_min", "T1_min"),
        ("S0_min", "CT_sulfonium_ketyl"),
        ("T1_min", "CT_sulfonium_ketyl"),
        ("Radical_cation_min", "Radical_anion_min"),
        ("S0_min", "Quintet_min"),
        ("T1_min", "Quintet_min"),
        ("T1_min", "T_left_benzo_loc"),
        ("T1_min", "T_boat_folded"),
        ("S0_min", "S0_boat_folded"),
        ("S0_min", "S0_anti_chair"),
        ("S0_min", "ISC_4state_S2S1T2T1"),
        ("ISC_4state_S2S1T2T1", "T1_min"),
        ("ISC_4state_S2S1T2T1", "ISC_carbonyl_npi"),
        ("T1_min", "MECI_carbonyl_pyr"),
        ("S0_min", "MECI_carbonyl_pyr"),
        ("T1_min", "MECI_butterfly_pucker"),
        ("S0_min", "MECI_butterfly_pucker"),
        ("T1_min", "MECI_CS_stretch"),
        ("MECI_CS_stretch", "MECI_CS_ring_open"),
        ("S0_min", "MECI_CS_ring_open"),
    ]
    for grp_nm in ("seam_slice_ISC", "seam_slice_pyram", "seam_slice_CS", "seam_slice_quinoid"):
        g_list = [r["name"] for r in backbone if r["group"] == grp_nm]
        if len(g_list) >= 2:
            geo_pairs.append(("T1_min", g_list[len(g_list) // 2]))

    for a_nm, b_nm in geo_pairs:
        if a_nm not in bmap or b_nm not in bmap:
            continue
        pa = np.array(bmap[a_nm]["pos"], dtype=float)
        pb, _ = kabsch_align(np.array(bmap[b_nm]["pos"], dtype=float), pa)
        raw_p = redistribute(symbols, [pa, pb], 16, tol=1e-2)
        geo = Geodesic(symbols, raw_p, scaler=1.7, threshold=3.0, log_level=40, friction=1e-3)
        geo.smooth(tol=2e-3, max_iter=35, log_level=40)
        sm = np.array(geo.path, dtype=float)[1:-1]
        s4_frames.append(sm)
        s4_labels.append([f"geodesic:{a_nm}->{b_nm}:{k}" for k in range(len(sm))])
        for k_idx, gframe in enumerate(sm[::2]):
            tb = sample_sobol_wigner(gframe, hd_t1["freqs"], hd_t1["eigvals"], hd_t1["eigvecs"], hd_t1["inv_m"], 2, seed_counter, scale=0.35, cutoff_cm1=200.0)
            seed_counter += 1
            s4_frames.append(tb)
            s4_labels.append([f"geodesic_tube:{a_nm}->{b_nm}:{k_idx}:{m}" for m in range(2)])

    # Explicit C9=O scan (1.08 .. 1.58 A) across key states
    o_idx, c_idx = topo["o_carb"], topo["c9_carb"]
    for base_nm in ("S0_min", "T1_min", "T_boat_folded", "ISC_4state_S2S1T2T1", "MECI_carbonyl_pyr"):
        if base_nm not in bmap:
            continue
        p_b = np.array(bmap[base_nm]["pos"], dtype=float)
        v_co = p_b[o_idx] - p_b[c_idx]
        u_co = v_co / np.linalg.norm(v_co)
        for r_t in np.linspace(1.08, 1.58, 16):
            pm = p_b.copy()
            pm[o_idx] = p_b[c_idx] + u_co * r_t
            wb = sample_sobol_wigner(pm, hd_t1["freqs"], hd_t1["eigvals"], hd_t1["eigvecs"], hd_t1["inv_m"], 2, seed_counter, scale=0.30, cutoff_cm1=220.0)
            seed_counter += 1
            s4_frames.append(wb)
            s4_labels.append([f"co_scan:{base_nm}:r{r_t:.2f}:{m}" for m in range(2)])

    # Explicit C4a-S10 stretch/compression scan (1.62 .. 2.25 A)
    s_idx, cs_l_idx = topo["s10"], topo["c_s_L"]
    for base_nm in ("S0_min", "T1_min", "T_boat_folded"):
        if base_nm not in bmap:
            continue
        p_b = np.array(bmap[base_nm]["pos"], dtype=float)
        v_cs = p_b[s_idx] - p_b[cs_l_idx]
        u_cs = v_cs / np.linalg.norm(v_cs)
        for r_t in np.linspace(1.62, 2.25, 14):
            pm = p_b.copy()
            pm[s_idx] = p_b[cs_l_idx] + u_cs * r_t
            wb = sample_sobol_wigner(pm, hd_t1["freqs"], hd_t1["eigvals"], hd_t1["eigvecs"], hd_t1["inv_m"], 2, seed_counter, scale=0.28, cutoff_cm1=220.0)
            seed_counter += 1
            s4_frames.append(wb)
            s4_labels.append([f"cs_scan:{base_nm}:r{r_t:.2f}:{m}" for m in range(2)])

    s4_pos = np.concatenate(s4_frames, axis=0)
    s4_lbl = [x for sub in s4_labels for x in sub]
    print(f"Built Thioxanthone Stratum 4 ({len(s4_pos)} raw) in {time.time() - t_s4:.2f} s")

    out_dict = {
        "freqs_s0_cm1": hd_s0["freqs"],
        "freqs_t1_cm1": hd_t1["freqs"],
        "active_modes_s0": np.array(act_s0, dtype=int),
        "active_modes_t1": np.array(act_t1, dtype=int),
    }
    for key, arr, lbls in [
        ("s1_lac_wigner", s1_pos, s1_lbl),
        ("s2_stencils", s2_pos, s2_lbl),
        ("s3a_surrogates", s3_pos, s3_lbl),
        ("s4_seams_geo", s4_pos, s4_lbl),
    ]:
        keep_p, keep_l = [], []
        for p, l in zip(arr, lbls):
            is_prot = l.startswith(("lac_node:", "surrogate_anchor:", "seam_backbone:"))
            if (not is_prot) and has_steric_clash(p, nums, topo):
                continue
            keep_p.append(p - p.mean(axis=0, keepdims=True))
            keep_l.append(l)
        out_dict[f"{key}_pos"] = np.array(keep_p, dtype=np.float32)
        out_dict[f"{key}_lbl"] = np.array(keep_l)
        print(f"  {key:18s}: {len(keep_p):5d} / {len(arr):5d} clash-free geometries")

    np.savez_compressed(work_dir / "stage2a_pools.npz", **out_dict)
    print(f"Thioxanthone Stage 2A finished in {time.time() - t0:.2f} s.")


if __name__ == "__main__":
    main()
