"""Stage 2B (Thioxanthone / 9H-Thioxanthen-9-one, C13H8OS, 63 DOFs):
16 Parallel Multi-Temperature Langevin MD & 2D Well-Tempered Metadynamics Trajectories
across S0, T1(3pipi*-CT), Quintet(dual pipi*), Radical Cation(S.+), and Radical Anion(C9-O.-) Surfaces.
"""

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time
import numpy as np
from ase.data import atomic_masses
from ase.units import fs, kB

from stage1_anchors_and_grids import FastXTBCalc, compute_cvs
from stage2a_wigner_and_stencils import has_steric_clash


def metadynamics_tx_grad(pos, topo, hills, mode="carbonyl_butterfly", eps=1e-5):
    """2D Well-Tempered Metadynamics bias on (r_CO, butterfly_deg) or (r_CS_max, pyr_CO_deg)."""
    cvs_now = compute_cvs(pos, topo)
    if mode == "carbonyl_butterfly":
        cv1, cv2, s1, s2 = cvs_now["r_CO"], cvs_now["butterfly_deg"], 0.032, 4.5
        act_atoms = (
            topo["o_carb"],
            topo["c9_carb"],
            topo["s10"],
            topo["c_co_L"],
            topo["c_co_R"],
            topo["c_s_L"],
            topo["c_s_R"],
        )
    else:
        cv1, cv2, s1, s2 = cvs_now["r_CS_max"], cvs_now["pyr_CO_deg"], 0.045, 5.5
        act_atoms = (
            topo["o_carb"],
            topo["c9_carb"],
            topo["s10"],
            topo["c_co_L"],
            topo["c_co_R"],
            topo["c_s_L"],
            topo["c_s_R"],
        )

    if not hills:
        return cv1, cv2, np.zeros_like(pos)

    h_arr = np.asarray(hills, dtype=float)

    def bias_e(p):
        c = compute_cvs(p, topo)
        x1 = c["r_CO"] if mode == "carbonyl_butterfly" else c["r_CS_max"]
        x2 = c["butterfly_deg"] if mode == "carbonyl_butterfly" else c["pyr_CO_deg"]
        return float(
            np.sum(
                h_arr[:, 2]
                * np.exp(-0.5 * (((x1 - h_arr[:, 0]) / s1) ** 2 + ((x2 - h_arr[:, 1]) / s2) ** 2))
            )
        )

    g_bias = np.zeros_like(pos)
    p_work = pos.copy()
    for idx in act_atoms:
        for xyz in range(3):
            orig = p_work[idx, xyz]
            p_work[idx, xyz] = orig + eps
            ep = bias_e(p_work)
            p_work[idx, xyz] = orig - eps
            em = bias_e(p_work)
            p_work[idx, xyz] = orig
            g_bias[idx, xyz] = (ep - em) / (2.0 * eps)
    return cv1, cv2, g_bias


def _worker_trajectory(task):
    os.environ["OMP_NUM_THREADS"] = "1"
    label_prefix, stratum_tag, nums, pos_init, topo, charge, uhf, temp_K, n_steps, save_every, metad_mode, seed = task

    rng = np.random.default_rng(seed)
    calc = FastXTBCalc(nums, pos_init, charge=charge, uhf=uhf)
    masses = np.array([atomic_masses[z] for z in nums], dtype=float)[:, None]

    dt = 1.0 * fs
    gamma = 0.015 / fs
    c1 = np.exp(-gamma * dt)
    c2 = np.sqrt(1.0 - c1 ** 2)
    sigma_v = np.sqrt(kB * temp_K / masses)

    pos = pos_init.copy()
    vel = rng.standard_normal(size=pos.shape) * sigma_v
    vel -= (masses * vel).sum(axis=0, keepdims=True) / masses.sum()

    hills = []
    w0_eV = 0.042
    delta_T_eV = 1.75

    _, grad_qm = calc.eval(pos)
    forces = -grad_qm

    saved_pos, saved_lbl = [], []

    for step in range(1, n_steps + 1):
        pos_prev = pos.copy()
        vel += 0.5 * dt * (forces / masses)
        pos += 0.5 * dt * vel
        vel = c1 * vel + c2 * sigma_v * rng.standard_normal(size=pos.shape)
        vel -= (masses * vel).sum(axis=0, keepdims=True) / masses.sum()
        pos += 0.5 * dt * vel
        pos -= pos.mean(axis=0, keepdims=True)

        # Soft walls preventing irreversible bond fission (C9=O <= 1.60, C-S <= 2.30)
        g_wall = np.zeros_like(pos)
        for ia, ib, r_cap in [
            (topo["o_carb"], topo["c9_carb"], 1.60),
            (topo["s10"], topo["c_s_L"], 2.30),
            (topo["s10"], topo["c_s_R"], 2.30),
        ]:
            v_ab = pos[ia] - pos[ib]
            rab = float(np.linalg.norm(v_ab))
            if rab > r_cap:
                f_mag = 40.0 * (rab - r_cap)
                u_ab = v_ab / rab
                g_wall[ia] += f_mag * u_ab
                g_wall[ib] -= f_mag * u_ab

        try:
            _, grad_qm = calc.eval(pos)
        except Exception:
            pos = pos_prev
            vel *= -0.5
            continue

        if metad_mode:
            cv1, cv2, grad_b = metadynamics_tx_grad(pos, topo, hills, mode=metad_mode)
            if step % 30 == 0:
                s1, s2 = (0.032, 4.5) if metad_mode == "carbonyl_butterfly" else (0.045, 5.5)
                if hills:
                    h_arr = np.asarray(hills, dtype=float)
                    v_now = float(
                        np.sum(
                            h_arr[:, 2]
                            * np.exp(-0.5 * (((cv1 - h_arr[:, 0]) / s1) ** 2 + ((cv2 - h_arr[:, 1]) / s2) ** 2))
                        )
                    )
                else:
                    v_now = 0.0
                hills.append([cv1, cv2, w0_eV * np.exp(-v_now / delta_T_eV)])
        else:
            grad_b = 0.0

        forces = -(grad_qm + grad_b + g_wall)
        vel += 0.5 * dt * (forces / masses)

        if step % save_every == 0:
            if not has_steric_clash(pos, nums, topo):
                saved_pos.append(pos.astype(np.float32))
                saved_lbl.append(f"{label_prefix}:step_{step}")

    return stratum_tag, label_prefix, np.array(saved_pos, dtype=np.float32), saved_lbl


def main():
    t0 = time.time()
    repo_root = Path(__file__).resolve().parent.parent.parent
    work_dir = repo_root / "scratch_work_tx"

    with open(work_dir / "stage1_backbone.json") as f:
        bdata = json.load(f)

    topo = bdata["topology"]
    nums = np.array(topo["nums"], dtype=int)
    bmap = {r["name"]: np.array(r["pos"], dtype=float) for r in bdata["backbone"]}
    lac_s0 = [r["name"] for r in bdata["backbone"] if r["group"] == "lac_S0"]
    lac_t1 = [r["name"] for r in bdata["backbone"] if r["group"] == "lac_T1"]

    traj_specs = [
        ("MD_S0_450K_A", "s5_md_metad", bmap["S0_min"], 0, 0, 450.0, 1400, 3, None, 7001),
        ("MD_S0_450K_B", "s5_md_metad", bmap[lac_s0[len(lac_s0) // 2]], 0, 0, 450.0, 1400, 3, None, 7002),
        ("MD_S0_750K_A", "s5_md_metad", bmap.get("S0_boat_folded", bmap["S0_min"]), 0, 0, 750.0, 1400, 3, None, 7003),
        ("MD_S0_950K_A", "s5_md_metad", bmap.get("S0_anti_chair", bmap["S0_min"]), 0, 0, 950.0, 1400, 3, None, 7004),
        ("MetaD_S0_Butterfly", "s5_md_metad", bmap["S0_min"], 0, 0, 650.0, 1400, 2, "carbonyl_butterfly", 7005),
        ("MetaD_S0_CSOpen", "s5_md_metad", bmap["S0_min"], 0, 0, 650.0, 1400, 2, "cs_pyram", 7006),
        ("MD_T1_450K_A", "s5_md_metad", bmap["T1_min"], 0, 2, 450.0, 1400, 3, None, 7007),
        ("MD_T1_450K_B", "s5_md_metad", bmap[lac_t1[len(lac_t1) // 2]], 0, 2, 450.0, 1400, 3, None, 7008),
        ("MD_T1_750K_A", "s5_md_metad", bmap.get("T_boat_folded", bmap["T1_min"]), 0, 2, 750.0, 1400, 3, None, 7009),
        ("MD_T1_950K_A", "s5_md_metad", bmap.get("ISC_4state_S2S1T2T1", bmap["T1_min"]), 0, 2, 950.0, 1400, 3, None, 7010),
        ("MetaD_T1_Butterfly", "s5_md_metad", bmap["T1_min"], 0, 2, 650.0, 1400, 2, "carbonyl_butterfly", 7011),
        ("MetaD_T1_CSOpen", "s5_md_metad", bmap.get("CT_sulfonium_ketyl", bmap["T1_min"]), 0, 2, 650.0, 1400, 2, "cs_pyram", 7012),
        # Surrogate MD (Quintet, Radical Cation S.+, Radical Anion C9-O.-)
        ("MD_Quintet_600K", "s3b_surr_md", bmap["Quintet_min"], 0, 4, 600.0, 1400, 2, None, 7013),
        ("MD_Quintet_800K", "s3b_surr_md", bmap["Quintet_min"], 0, 4, 800.0, 1400, 2, None, 7014),
        ("MD_RadCation_650K", "s3b_surr_md", bmap["Radical_cation_min"], +1, 1, 650.0, 1400, 2, None, 7015),
        ("MD_RadAnion_650K", "s3b_surr_md", bmap["Radical_anion_min"], -1, 1, 650.0, 1400, 2, None, 7016),
    ]

    tasks = [
        (pref, stag, nums, p_in, topo, chg, uhf_v, tk, nst, sev, mtd, sd)
        for pref, stag, p_in, chg, uhf_v, tk, nst, sev, mtd, sd in traj_specs
    ]
    print(f"Running {len(tasks)} parallel Thioxanthone MD & Metadynamics trajectories (22,400 steps total)...")
    with ProcessPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_worker_trajectory, tasks))

    s5_pos, s5_lbl, s3b_pos, s3b_lbl = [], [], [], []
    for stag, pref, parr, larr in results:
        print(f"  {pref:20s} -> {len(parr):4d} clash-free frames")
        if stag == "s5_md_metad":
            s5_pos.append(parr)
            s5_lbl.extend(larr)
        else:
            s3b_pos.append(parr)
            s3b_lbl.extend(larr)

    np.savez_compressed(
        work_dir / "stage2b_md_pools.npz",
        s5_md_pos=np.concatenate(s5_pos, axis=0),
        s5_md_lbl=np.array(s5_lbl),
        s3b_md_pos=np.concatenate(s3b_pos, axis=0),
        s3b_md_lbl=np.array(s3b_lbl),
    )
    print(f"Thioxanthone Stage 2B completed in {time.time() - t0:.2f} s.")


if __name__ == "__main__":
    main()
