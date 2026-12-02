"""Stage 2B: Parallel Multi-Temperature Langevin MD & 2D Well-Tempered Metadynamics
across S0, T1(3npi*), Quintet(pipi*), Ketyl Anion, and Radical Cation Surfaces.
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


def metadynamics_cvs_and_grad(pos, topo, hills, sigma_r=0.035, sigma_pyr=5.5, eps=1e-5):
    """Evaluates 2D Gaussian metadynamics bias energy & analytical/FD forces on (r_CO, |pyr_deg|)."""
    if not hills:
        cvs = compute_cvs(pos, topo)
        return cvs["r_CO"], cvs["pyr_deg"], np.zeros_like(pos)

    def bias_e(p):
        c = compute_cvs(p, topo)
        rco = c["r_CO"]
        pyr = c["pyr_deg"]
        h_arr = np.asarray(hills, dtype=float)  # (n_hills, 3): [r0, p0, height_eV]
        dr = (rco - h_arr[:, 0]) / sigma_r
        dp = (pyr - h_arr[:, 1]) / sigma_pyr
        return float(np.sum(h_arr[:, 2] * np.exp(-0.5 * (dr ** 2 + dp ** 2))))

    cvs_now = compute_cvs(pos, topo)
    g_bias = np.zeros_like(pos)
    active_atoms = (topo["o_idx"], topo["c_carb"], topo["r1_c"][0], topo["r2_c"][0])
    p_work = pos.copy()
    for idx in active_atoms:
        for xyz in range(3):
            orig = p_work[idx, xyz]
            p_work[idx, xyz] = orig + eps
            ep = bias_e(p_work)
            p_work[idx, xyz] = orig - eps
            em = bias_e(p_work)
            p_work[idx, xyz] = orig
            g_bias[idx, xyz] = (ep - em) / (2.0 * eps)
    return cvs_now["r_CO"], cvs_now["pyr_deg"], g_bias


def _worker_trajectory(task):
    """Runs one Langevin MD or Well-Tempered Metadynamics trajectory in an isolated worker."""
    os.environ["OMP_NUM_THREADS"] = "1"
    (
        label_prefix,
        stratum_tag,
        nums,
        pos_init,
        topo,
        charge,
        uhf,
        temp_K,
        n_steps,
        save_every,
        use_metad,
        seed,
    ) = task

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

    hills = []  # [r_CO, pyr_deg, height_eV]
    w0_eV = 0.045
    delta_T_eV = 1.80  # Well-tempered bias temperature factor

    _, grad_qm = calc.eval(pos)
    _, _, grad_b = metadynamics_cvs_and_grad(pos, topo, hills) if use_metad else (0.0, 0.0, 0.0)
    forces = -(grad_qm + grad_b)

    saved_pos = []
    saved_lbl = []

    for step in range(1, n_steps + 1):
        pos_prev = pos.copy()
        vel += 0.5 * dt * (forces / masses)
        pos += 0.5 * dt * vel
        vel = c1 * vel + c2 * sigma_v * rng.standard_normal(size=pos.shape)
        vel -= (masses * vel).sum(axis=0, keepdims=True) / masses.sum()
        pos += 0.5 * dt * vel
        pos -= pos.mean(axis=0, keepdims=True)

        # Soft wall preventing C=O dissociation past 1.62 A during aggressive metadynamics
        v_co = pos[topo["o_idx"]] - pos[topo["c_carb"]]
        rco_now = float(np.linalg.norm(v_co))
        g_wall = np.zeros_like(pos)
        if rco_now > 1.60:
            k_w = 40.0
            f_mag = k_w * (rco_now - 1.60)
            u_co = v_co / rco_now
            g_wall[topo["o_idx"]] += f_mag * u_co
            g_wall[topo["c_carb"]] -= f_mag * u_co

        try:
            _, grad_qm = calc.eval(pos)
        except Exception:
            pos = pos_prev
            vel *= -0.5
            continue
        if use_metad:
            rc_val, py_val, grad_b = metadynamics_cvs_and_grad(pos, topo, hills)
            if step % 30 == 0:
                # Compute current bias height for well-tempered damping
                if hills:
                    h_arr = np.asarray(hills, dtype=float)
                    v_now = float(np.sum(h_arr[:, 2] * np.exp(-0.5 * (((rc_val - h_arr[:, 0]) / 0.035) ** 2 + ((py_val - h_arr[:, 1]) / 5.5) ** 2))))
                else:
                    v_now = 0.0
                h_wt = w0_eV * np.exp(-v_now / delta_T_eV)
                hills.append([rc_val, py_val, h_wt])
        else:
            grad_b = 0.0

        forces = -(grad_qm + grad_b + g_wall)
        vel += 0.5 * dt * (forces / masses)

        if step % save_every == 0:
            if not has_steric_clash(pos, nums):
                saved_pos.append(pos.astype(np.float32))
                saved_lbl.append(f"{label_prefix}:step_{step}")

    return stratum_tag, label_prefix, np.array(saved_pos, dtype=np.float32), saved_lbl


def main():
    t0 = time.time()
    repo_root = Path(__file__).resolve().parent.parent.parent
    work_dir = repo_root / "scratch_work_bzp"

    with open(work_dir / "stage1_backbone_130.json") as f:
        bdata = json.load(f)

    topo = bdata["topology"]
    nums = np.array(topo["nums"], dtype=int)
    bmap = {r["name"]: np.array(r["pos"], dtype=float) for r in bdata["backbone"]}
    lac_s0 = [r["name"] for r in bdata["backbone"] if r["group"] == "lac_S0"]
    lac_t1 = [r["name"] for r in bdata["backbone"] if r["group"] == "lac_T1"]

    # 16 trajectories x 1,400 steps = 22,400 MD steps (~22.4 ps total across 4 workers)
    traj_specs = [
        # Stratum 5: S0 & T1 Multi-T Langevin + 2D Well-Tempered Metadynamics (12 runs)
        ("MD_S0_450K_A", "s5_md_metad", bmap["S0_min"], 0, 0, 450.0, 1400, 3, False, 5001),
        ("MD_S0_450K_B", "s5_md_metad", bmap[lac_s0[6]], 0, 0, 450.0, 1400, 3, False, 5002),
        ("MD_S0_750K_A", "s5_md_metad", bmap["TS_S0_perp"], 0, 0, 750.0, 1400, 3, False, 5003),
        ("MD_S0_950K_A", "s5_md_metad", bmap["TS_S0_planar"], 0, 0, 950.0, 1400, 3, False, 5004),
        ("MetaD_S0_650K_A", "s5_md_metad", bmap["S0_min"], 0, 0, 650.0, 1400, 2, True, 5005),
        ("MetaD_S0_650K_B", "s5_md_metad", bmap["TS_S0_antigeared"], 0, 0, 650.0, 1400, 2, True, 5006),
        ("MD_T1_450K_A", "s5_md_metad", bmap["T1_min"], 0, 2, 450.0, 1400, 3, False, 5007),
        ("MD_T1_450K_B", "s5_md_metad", bmap[lac_t1[10]], 0, 2, 450.0, 1400, 3, False, 5008),
        ("MD_T1_750K_A", "s5_md_metad", bmap["ISC_doorway_S1T2"], 0, 2, 750.0, 1400, 3, False, 5009),
        ("MD_T1_950K_A", "s5_md_metad", bmap["ISC_pyramidal_S1T1"], 0, 2, 950.0, 1400, 3, False, 5010),
        ("MetaD_T1_650K_A", "s5_md_metad", bmap["T1_min"], 0, 2, 650.0, 1400, 2, True, 5011),
        ("MetaD_T1_650K_B", "s5_md_metad", bmap["T1_ring1_loc"], 0, 2, 650.0, 1400, 2, True, 5012),
        # Stratum 3B: Spin/Charge Surrogate (pipi* & CT) Dynamics (4 runs)
        ("MD_Quintet_600K", "s3b_surr_md", bmap["Quintet_min"], 0, 4, 600.0, 1400, 2, False, 5013),
        ("MD_Quintet_800K", "s3b_surr_md", bmap["Quintet_ring1_loc"], 0, 4, 800.0, 1400, 2, False, 5014),
        ("MD_KetylAnion_650K", "s3b_surr_md", bmap["Ketyl_anion_min"], -1, 1, 650.0, 1400, 2, False, 5015),
        ("MD_RadCation_650K", "s3b_surr_md", bmap["Radical_cation_min"], +1, 1, 650.0, 1400, 2, False, 5016),
    ]

    tasks = [
        (pref, stag, nums, p_in, topo, chg, uhf_v, tk, nst, sev, mtd, sd)
        for pref, stag, p_in, chg, uhf_v, tk, nst, sev, mtd, sd in traj_specs
    ]
    print(f"Running {len(tasks)} parallel MD & 2D Well-Tempered Metadynamics trajectories (22,400 steps total)...")
    with ProcessPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_worker_trajectory, tasks))

    s5_pos, s5_lbl = [], []
    s3b_pos, s3b_lbl = [], []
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
    print(f"Stage 2B completed in {time.time() - t0:.2f} s.")


if __name__ == "__main__":
    main()
