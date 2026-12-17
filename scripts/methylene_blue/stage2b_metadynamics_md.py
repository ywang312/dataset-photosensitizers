"""Stage 2B (Methylene Blue+ / [C16H18N3S]+, 38 atoms, 108 DOFs):
16 Parallel Multi-Temperature Langevin MD & 2D Well-Tempered Metadynamics Trajectories
across S0(+1), T1(+1), Quintet(+1), Type I Neutral Semiquinone Radical MB.(0), and Oxidized Dication MB.2+(+2).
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


def metadynamics_mb_grad(pos, topo, hills, mode="butterfly_tict", eps=1e-5):
    """2D Well-Tempered Metadynamics bias on (butterfly_deg, tau_DMA_max_deg) or (r_CS_max, r_CN_max)."""
    cvs_now = compute_cvs(pos, topo)
    if mode == "butterfly_tict":
        cv1, cv2, s1, s2 = cvs_now["butterfly_deg"], cvs_now["tau_DMA_max_deg"], 4.5, 7.5
        act_atoms = (
            topo["n_center"], topo["s_center"], topo["c_n_L"], topo["c_n_R"],
            topo["c_s_L"], topo["c_s_R"], topo["c_ar_L"], topo["c_ar_R"],
            topo["c_ortho_s_L"], topo["c_ortho_s_R"], topo["n_dma_L"], topo["n_dma_R"],
            topo["c_L_top"], topo["c_R_top"],
        )
    else:
        cv1, cv2, s1, s2 = cvs_now["r_CS_max"], cvs_now["r_CN_max"], 0.045, 0.030
        act_atoms = (
            topo["n_center"], topo["s_center"], topo["c_n_L"], topo["c_n_R"],
            topo["c_s_L"], topo["c_s_R"],
        )

    if not hills:
        return cv1, cv2, np.zeros_like(pos)

    h_arr = np.asarray(hills, dtype=float)

    def bias_e(p):
        c = compute_cvs(p, topo)
        x1 = c["butterfly_deg"] if mode == "butterfly_tict" else c["r_CS_max"]
        x2 = c["tau_DMA_max_deg"] if mode == "butterfly_tict" else c["r_CN_max"]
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

        # Soft walls preventing irreversible N-CH3 or C-S fragmentation during hot MD / MetaD
        g_wall = np.zeros_like(pos)
        for ia, ib, r_cap in [
            (topo["s_center"], topo["c_s_L"], 2.30),
            (topo["s_center"], topo["c_s_R"], 2.30),
            (topo["n_dma_L"], topo["c_L_top"], 1.62),
            (topo["n_dma_L"], topo["c_L_bot"], 1.62),
            (topo["n_dma_R"], topo["c_R_top"], 1.62),
            (topo["n_dma_R"], topo["c_R_bot"], 1.62),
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
            cv1, cv2, grad_b = metadynamics_mb_grad(pos, topo, hills, mode=metad_mode)
            if step % 30 == 0:
                s1, s2 = (4.5, 7.5) if metad_mode == "butterfly_tict" else (0.045, 0.030)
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
    work_dir = repo_root / "scratch_work_mb"

    with open(work_dir / "stage1_backbone.json") as f:
        bdata = json.load(f)

    topo = bdata["topology"]
    nums = np.array(topo["nums"], dtype=int)
    bmap = {r["name"]: np.array(r["pos"], dtype=float) for r in bdata["backbone"]}
    lac_s0 = [r["name"] for r in bdata["backbone"] if r["group"] == "lac_S0"]
    lac_t1 = [r["name"] for r in bdata["backbone"] if r["group"] == "lac_T1"]

    traj_specs = [
        ("MD_S0_350K_A", "s5_md_metad", bmap["S0_min"], +1, 0, 350.0, 1050, 2, None, 8001),
        ("MD_S0_450K_B", "s5_md_metad", bmap[lac_s0[len(lac_s0) // 2]], +1, 0, 450.0, 1050, 2, None, 8002),
        ("MD_S0_650K_A", "s5_md_metad", bmap.get("S0_butterfly_boat", bmap["S0_min"]), +1, 0, 650.0, 1050, 2, None, 8003),
        ("MD_S0_800K_A", "s5_md_metad", bmap.get("TS_DMA_S0_90", bmap["S0_min"]), +1, 0, 800.0, 1050, 2, None, 8004),
        ("MetaD_S0_BflyTICT", "s5_md_metad", bmap["S0_min"], +1, 0, 520.0, 1050, 2, "butterfly_tict", 8005),
        ("MetaD_S0_CSOpen", "s5_md_metad", bmap["S0_min"], +1, 0, 520.0, 1050, 2, "cs_cyanine", 8006),
        ("MD_T1_350K_A", "s5_md_metad", bmap["T1_min"], +1, 2, 350.0, 1050, 2, None, 8007),
        ("MD_T1_450K_B", "s5_md_metad", bmap[lac_t1[len(lac_t1) // 2]], +1, 2, 450.0, 1050, 2, None, 8008),
        ("MD_T1_650K_A", "s5_md_metad", bmap.get("T1_butterfly_boat", bmap["T1_min"]), +1, 2, 650.0, 1050, 2, None, 8009),
        ("MD_T1_800K_A", "s5_md_metad", bmap.get("TICT_single_90", bmap["T1_min"]), +1, 2, 800.0, 1050, 2, None, 8010),
        ("MetaD_T1_BflyTICT", "s5_md_metad", bmap["T1_min"], +1, 2, 520.0, 1050, 2, "butterfly_tict", 8011),
        ("MetaD_T1_CSOpen", "s5_md_metad", bmap.get("ISC_butterfly_npi", bmap["T1_min"]), +1, 2, 520.0, 1050, 2, "cs_cyanine", 8012),
        # Surrogate MD (Quintet, Type I Neutral Semiquinone Radical MB., Oxidized Dication MB.2+)
        ("MD_Quintet_500K", "s3b_surr_md", bmap["Quintet_min"], +1, 4, 500.0, 1050, 2, None, 8013),
        ("MD_Quintet_680K", "s3b_surr_md", bmap["Quintet_min"], +1, 4, 680.0, 1050, 2, None, 8014),
        ("MD_TypeIRad_520K", "s3b_surr_md", bmap["TypeI_neutral_rad"], 0, 1, 520.0, 1050, 2, None, 8015),
        ("MD_DicatRad_520K", "s3b_surr_md", bmap["Oxidized_dicat_rad"], +2, 1, 520.0, 1050, 2, None, 8016),
    ]

    tasks = [
        (pref, stag, nums, p_in, topo, chg, uhf_v, tk, nst, sev, mtd, sd)
        for pref, stag, p_in, chg, uhf_v, tk, nst, sev, mtd, sd in traj_specs
    ]
    print(f"Running {len(tasks)} parallel Methylene Blue+ MD & Metadynamics trajectories (16,800 steps total)...")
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
    print(f"Methylene Blue+ Stage 2B completed in {time.time() - t0:.2f} s.")


if __name__ == "__main__":
    main()
