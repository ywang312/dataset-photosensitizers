"""Stage 3 (Methylene Blue+ / [C16H18N3S]+, 38 atoms, 108 DOFs):
Exact Chirality-Preserving G1296 Canonicalization, 364-Feature G1296-Invariant Stratified FPS
to N = 12,000 Geometries, Parallel Cationic S0/T1 Energy Evaluation, & Depth-20 MST Export.
"""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
import heapq
import json
import os
from pathlib import Path
import time
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stage1_anchors_and_grids import (
    BASE_CHARGE,
    FastXTBCalc,
    canonicalize_g1296_batch,
    compute_cvs,
    kabsch_align,
)


def build_skeletal_325_weights_mb(topo):
    """Builds all C(26, 2) = 325 pairs among the 26 non-methyl-H atoms weighted by MB+ chromophore coordinates."""
    skel_idx = topo["skel_idx"]
    nums = topo["nums"]

    primary_pairs = {
        frozenset([topo["n_center"], topo["c_n_L"]]): 8.5,
        frozenset([topo["n_center"], topo["c_n_R"]]): 8.5,
        frozenset([topo["s_center"], topo["c_s_L"]]): 8.5,
        frozenset([topo["s_center"], topo["c_s_R"]]): 8.5,
        frozenset([topo["c_ar_L"], topo["n_dma_L"]]): 7.5,
        frozenset([topo["c_ar_R"], topo["n_dma_R"]]): 7.5,
        frozenset([topo["c_n_L"], topo["c_s_L"]]): 5.0,
        frozenset([topo["c_n_R"], topo["c_s_R"]]): 5.0,
        frozenset([topo["n_dma_L"], topo["c_L_top"]]): 4.5,
        frozenset([topo["n_dma_L"], topo["c_L_bot"]]): 4.5,
        frozenset([topo["n_dma_R"], topo["c_R_top"]]): 4.5,
        frozenset([topo["n_dma_R"], topo["c_R_bot"]]): 4.5,
    }
    key_chromo = {
        topo["n_center"], topo["s_center"], topo["c_n_L"], topo["c_n_R"],
        topo["c_s_L"], topo["c_s_R"], topo["c_ar_L"], topo["c_ar_R"],
        topo["c_ortho_s_L"], topo["c_ortho_s_R"], topo["c_meta_n_L"], topo["c_meta_n_R"],
        topo["n_dma_L"], topo["n_dma_R"], topo["c_L_top"], topo["c_L_bot"],
        topo["c_R_top"], topo["c_R_bot"],
    }

    pairs, weights = [], []
    m = len(skel_idx)
    for ii in range(m):
        for jj in range(ii + 1, m):
            i, j = skel_idx[ii], skel_idx[jj]
            fp = frozenset([i, j])
            zi, zj = nums[i], nums[j]
            if fp in primary_pairs:
                w = primary_pairs[fp]
            elif i in key_chromo and j in key_chromo:
                w = 2.4  # Captures central butterfly folding, -NMe2 TICT rotation, and cyanine asymmetry
            elif zi > 1 and zj > 1:
                w = 1.2
            elif zi > 1 or zj > 1:
                w = 0.28
            else:
                w = 0.12
            pairs.append((i, j))
            weights.append(w)
    return np.array(pairs, dtype=int), np.array(weights, dtype=np.float32)


def featurize_364_mb(pos_batch, pairs, weights, topo):
    """Computes 364 C3^4-invariant features (so checking 16 G16 cosets gives exact G1296-invariant distances)."""
    diffs = pos_batch[:, pairs[:, 0], :] - pos_batch[:, pairs[:, 1], :]
    dists_325 = np.linalg.norm(diffs, axis=-1).astype(np.float32) * weights[None, :]

    # 4 methyl groups x 9 C3-invariant sorted H features = 36 features
    me_specs = [
        (topo["c_L_top"], topo["c_ar_L"], topo["me_triads"][0]),
        (topo["c_L_bot"], topo["c_ar_L"], topo["me_triads"][1]),
        (topo["c_R_top"], topo["c_ar_R"], topo["me_triads"][2]),
        (topo["c_R_bot"], topo["c_ar_R"], topo["me_triads"][3]),
    ]
    me_cols = []
    for c_me, c_ar, hh in me_specs:
        p_c = pos_batch[:, c_me, :][:, None, :]
        p_ar = pos_batch[:, c_ar, :][:, None, :]
        p_h = pos_batch[:, hh, :]  # (M, 3, 3)
        r_ch = np.sort(np.linalg.norm(p_h - p_c, axis=-1), axis=1).astype(np.float32) * 0.45
        r_arh = np.sort(np.linalg.norm(p_h - p_ar, axis=-1), axis=1).astype(np.float32) * 0.35
        r_hh = np.sort(
            np.stack(
                [
                    np.linalg.norm(p_h[:, 0] - p_h[:, 1], axis=-1),
                    np.linalg.norm(p_h[:, 1] - p_h[:, 2], axis=-1),
                    np.linalg.norm(p_h[:, 2] - p_h[:, 0], axis=-1),
                ],
                axis=1,
            ),
            axis=1,
        ).astype(np.float32) * 0.25
        me_cols.extend([r_ch, r_arh, r_hh])

    # Central butterfly |sin(phi_hinge)|
    w_L = 0.5 * (pos_batch[:, topo["c_n_L"], :] + pos_batch[:, topo["c_s_L"], :])
    w_R = 0.5 * (pos_batch[:, topo["c_n_R"], :] + pos_batch[:, topo["c_s_R"], :])
    p_s = pos_batch[:, topo["s_center"], :]
    p_n = pos_batch[:, topo["n_center"], :]
    b0 = -(p_s - w_L)
    b1 = p_n - p_s
    b2 = w_R - p_n
    b1_u = b1 / (np.linalg.norm(b1, axis=-1, keepdims=True) + 1e-15)
    v = b0 - np.sum(b0 * b1_u, axis=-1, keepdims=True) * b1_u
    w = b2 - np.sum(b2 * b1_u, axis=-1, keepdims=True) * b1_u
    sin_bfly = np.abs(np.sum(np.cross(b1_u, v) * w, axis=-1)) / (
        (np.linalg.norm(v, axis=-1) * np.linalg.norm(w, axis=-1)) + 1e-12
    )
    bfly_col = (5.0 * sin_bfly.astype(np.float32))[:, None]

    # Left & Right DMA pyramidalization heights
    def pyr_h(n_id, ar_id, m1_id, m2_id):
        pn = pos_batch[:, n_id, :]
        pa = pos_batch[:, ar_id, :]
        pm1 = pos_batch[:, m1_id, :]
        pm2 = pos_batch[:, m2_id, :]
        npl = np.cross(pm1 - pa, pm2 - pa)
        npl /= np.linalg.norm(npl, axis=-1, keepdims=True) + 1e-12
        vc = pn - (pa + pm1 + pm2) / 3.0
        return (4.0 * np.abs(np.sum(vc * npl, axis=-1))).astype(np.float32)[:, None]

    pyr_L = pyr_h(topo["n_dma_L"], topo["c_ar_L"], topo["c_L_top"], topo["c_L_bot"])
    pyr_R = pyr_h(topo["n_dma_R"], topo["c_ar_R"], topo["c_R_top"], topo["c_R_bot"])

    return np.hstack([dists_325] + me_cols + [bfly_col, pyr_L, pyr_R])


def stratified_g1296_fps(strata_list, perms_g16, parities_g16, pairs, weights, topo):
    t0 = time.time()
    n_atoms = len(topo["nums"])
    selected_pos, selected_lbl, selected_cat = [], [], []

    for s_name, pos_s, lbl_s, target_quota, n_mandatory_seed in strata_list:
        ts = time.time()
        m_s = len(pos_s)
        X_pool = featurize_364_mb(pos_s, pairs, weights, topo)
        a2 = np.sum(X_pool ** 2, axis=1, keepdims=True)
        min_dists = np.full(m_s, np.inf, dtype=np.float32)

        if selected_pos:
            prev_arr = np.array(selected_pos, dtype=np.float32)
            for c0 in range(0, len(prev_arr), 256):
                chunk = prev_arr[c0 : c0 + 256]
                chunk_g16 = (chunk[:, perms_g16, :] * parities_g16[None, :, None, None]).reshape(-1, n_atoms, 3)
                X_prev = featurize_364_mb(chunk_g16, pairs, weights, topo)
                b2 = np.sum(X_prev ** 2, axis=1, keepdims=True).T
                d2 = np.maximum(a2 + b2 - 2.0 * (X_pool @ X_prev.T), 0.0)
                np.minimum(min_dists, np.sqrt(np.min(d2, axis=1)), out=min_dists)

        chosen_local = []

        def accept_local(idx_loc):
            chosen_local.append(idx_loc)
            p_one = pos_s[idx_loc]
            p_g16 = p_one[perms_g16] * parities_g16[:, None, None]  # (16, 38, 3)
            X_g16 = featurize_364_mb(p_g16, pairs, weights, topo)
            b2 = np.sum(X_g16 ** 2, axis=1, keepdims=True).T
            d2 = np.maximum(a2 + b2 - 2.0 * (X_pool @ X_g16.T), 0.0)
            np.minimum(min_dists, np.sqrt(np.min(d2, axis=1)), out=min_dists)
            min_dists[idx_loc] = -1.0

        for seed_i in range(min(n_mandatory_seed, m_s)):
            if seed_i == 0 or min_dists[seed_i] > 1e-3:
                accept_local(seed_i)

        while len(chosen_local) < min(target_quota, m_s):
            nxt = int(np.argmax(min_dists))
            if min_dists[nxt] < 2e-3:
                break
            accept_local(nxt)

        for ci in chosen_local:
            selected_pos.append(pos_s[ci])
            selected_lbl.append(str(lbl_s[ci]))
            selected_cat.append(s_name)

        print(f"  Stratum {s_name:24s}: selected {len(chosen_local):5d} / {m_s:5d} in {time.time() - ts:.2f} s")

    print(f"Total Methylene Blue+ G1296-FPS candidates selected: {len(selected_pos)} in {time.time() - t0:.2f} s")
    return np.array(selected_pos, dtype=np.float32), selected_lbl, selected_cat


def _worker_eval_chunk(task):
    os.environ["OMP_NUM_THREADS"] = "1"
    chunk_indices, nums, pos_chunk, topo, e_s0_ref = task
    calc_s0 = FastXTBCalc(nums, pos_chunk[0], charge=BASE_CHARGE, uhf=0)
    calc_t1 = FastXTBCalc(nums, pos_chunk[0], charge=BASE_CHARGE, uhf=2)
    out = []
    for loc_i, glob_i in enumerate(chunk_indices):
        p = np.asarray(pos_chunk[loc_i], dtype=float)
        try:
            es0, _ = calc_s0.eval(p)
            et1, _ = calc_t1.eval(p)
            ok = True
        except Exception:
            es0, et1, ok = e_s0_ref + 99.0, e_s0_ref + 99.0, False
        cvs = compute_cvs(p, topo)
        out.append((glob_i, ok, es0 - e_s0_ref, et1 - e_s0_ref, et1 - es0, cvs))
    return out


def batch_kabsch_rmsd_to_targets(P_src, P_targets):
    n_atoms = P_src.shape[0]
    norm_s = float(np.sum(P_src ** 2))
    norms_t = np.sum(P_targets ** 2, axis=(1, 2))
    H = np.einsum("ai,kaj->kij", P_src, P_targets)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt) * np.linalg.det(U))
    trace_max = S[:, 0] + S[:, 1] + d * S[:, 2]
    msd = np.maximum((norm_s + norms_t - 2.0 * trace_max) / n_atoms, 0.0)
    return np.sqrt(msd)


def build_depth_bounded_mst(positions, k_neighbors=160, max_depth=20, depth_penalty=0.0015):
    t0 = time.time()
    n = len(positions)
    P = (positions - positions.mean(axis=1, keepdims=True)).astype(np.float32)

    flat = P.reshape(n, -1)
    sq_norms = np.sum(flat ** 2, axis=1, keepdims=True)
    d2_euc = np.maximum(sq_norms + sq_norms.T - 2.0 * (flat @ flat.T), 0.0)
    np.fill_diagonal(d2_euc, np.inf)

    P64 = P.astype(np.float64)
    adj = [dict() for _ in range(n)]
    hub_ids = np.arange(min(24, n))

    for i in range(n):
        knn_idx = np.argpartition(d2_euc[i], k_neighbors)[:k_neighbors]
        cand_idx = np.unique(np.concatenate([knn_idx, hub_ids]))
        cand_idx = cand_idx[cand_idx != i]
        rmsds = batch_kabsch_rmsd_to_targets(P64[i], P64[cand_idx])
        for j, r_val in zip(cand_idx, rmsds):
            j_int = int(j)
            rv = float(r_val)
            if j_int not in adj[i] or rv < adj[i][j_int]:
                adj[i][j_int] = rv
                adj[j_int][i] = rv

    print(f"Built exact Methylene Blue+ Kabsch KNN+hub graph ({n} nodes, K={k_neighbors}) in {time.time() - t0:.2f} s")

    t_mst = time.time()
    in_tree = np.zeros(n, dtype=bool)
    parent = np.full(n, -1, dtype=int)
    depth = np.full(n, -1, dtype=int)
    edge_rmsd = np.zeros(n, dtype=float)

    in_tree[0] = True
    depth[0] = 0
    pq = []
    for nb, w in adj[0].items():
        heapq.heappush(pq, (w, w, 0, nb))

    n_visited = 1
    while pq and n_visited < n:
        _, raw_r, u, v = heapq.heappop(pq)
        if in_tree[v] or depth[u] >= max_depth:
            continue
        in_tree[v] = True
        parent[v] = u
        depth[v] = depth[u] + 1
        edge_rmsd[v] = raw_r
        n_visited += 1
        if depth[v] < max_depth:
            pen = depth_penalty * depth[v]
            for nb, w in adj[v].items():
                if not in_tree[nb]:
                    heapq.heappush(pq, (w + pen, w, v, nb))

    if n_visited < n:
        valid_parents = np.where(in_tree & (depth < max_depth))[0]
        for v in np.where(~in_tree)[0]:
            rmsds = batch_kabsch_rmsd_to_targets(P64[v], P64[valid_parents])
            best_loc = int(np.argmin(rmsds))
            u = int(valid_parents[best_loc])
            in_tree[v] = True
            parent[v] = u
            depth[v] = depth[u] + 1
            edge_rmsd[v] = float(rmsds[best_loc])

    children = [[] for _ in range(n)]
    for node_i in range(1, n):
        children[parent[node_i]].append((edge_rmsd[node_i], node_i))
    for u in range(n):
        children[u].sort()

    bfs_order = []
    aligned = P64.copy()
    q = deque([0])
    while q:
        u = q.popleft()
        bfs_order.append(u)
        for _, v in children[u]:
            aligned[v], _ = kabsch_align(aligned[v], aligned[u])
            q.append(v)

    print(f"Depth-bounded Methylene Blue+ MST (max_depth={depth.max()}) constructed & aligned in {time.time() - t_mst:.2f} s")
    return aligned.astype(np.float32), parent, depth, edge_rmsd, np.array(bfs_order, dtype=int)


def write_extended_xyz(path, symbols, positions, df_meta):
    with open(path, "w") as f:
        n_at = len(symbols)
        for i in range(len(positions)):
            row = df_meta.iloc[i]
            f.write(f"{n_at}\n")
            f.write(
                f"geom_id={int(row['geom_id'])} charge=+1 mst_parent={int(row['mst_parent_id'])} "
                f"mst_depth={int(row['mst_depth'])} parent_rmsd_A={row['mst_parent_rmsd_A']:.4f} "
                f"stratum={row['stratum']} dE_S0_eV={row['dE_S0_eV']:.4f} "
                f"dE_T1_eV={row['dE_T1_eV']:.4f} gap_T1_S0_eV={row['gap_T1_S0_eV']:.4f} "
                f"butterfly_deg={row['butterfly_deg']:.2f} tau_DMA_max_deg={row['tau_DMA_max_deg']:.2f} "
                f"r_CS_max_A={row['r_CS_max']:.4f} r_CN_max_A={row['r_CN_max']:.4f} "
                f"pyr_DMA_max_deg={row['pyr_DMA_max_deg']:.2f}\n"
            )
            for sym, (x, y, z) in zip(symbols, positions[i]):
                f.write(f"{sym:2s} {x:11.6f} {y:11.6f} {z:11.6f}\n")


def write_anchors_pdb(path, symbols, core_anchors):
    with open(path, "w") as f:
        f.write("HEADER    METHYLENE BLUE+ CORE ANCHORS (S0, T1, TYPE-I RAD, TICT, BOAT, C-S SEAMS)\n")
        for m_idx, rec in enumerate(core_anchors, start=1):
            f.write(f"MODEL     {m_idx:4d}\n")
            f.write(f"REMARK   1 ANCHOR_NAME {rec['name']} ({rec['description']})\n")
            for a_idx, (sym, (x, y, z)) in enumerate(zip(symbols, rec["pos"]), start=1):
                aname = f"{sym}{a_idx}"[:4]
                f.write(f"HETATM{a_idx:5d} {aname:<4s} MBL A   1    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {sym:>2s}\n")
            f.write("ENDMDL\n")
        f.write("END\n")


def make_6panel_mb_diagnostics(df, out_png):
    try:
        from compat import apply_publication_spines, set_safe_plot_style
        set_safe_plot_style()
    except ImportError:
        apply_publication_spines = None
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 10.0), dpi=220, layout="constrained")
    if apply_publication_spines is not None:
        for ax_item in axes.ravel():
            apply_publication_spines(ax_item)

    strata_styles = [
        ("lac_sobol_wigner", "LAC Grid × Sobol-Wigner", "#2563eb", 7, 0.40),
        ("vibronic_stencils", "1D/2D Vibronic Stencils", "#0891b2", 7, 0.42),
        ("md_metadynamics", "Multi-T MD & Metadynamics", "#10b981", 8, 0.42),
        ("pipi_ct_surrogates", "Type I MB• / TICT / ππ* Surrogates", "#9333ea", 9, 0.55),
        ("seam_slices_geodesics", "3D Seam Slices & Geodesics", "#f59e0b", 10, 0.65),
        ("core_anchors", "Core Skeletal Anchors", "#dc2626", 65, 1.00),
    ]

    # Panel A: Phenothiazine Butterfly Folding vs -N(CH3)2 TICT Rotation
    ax = axes[0, 0]
    for st, lbl, col, sz, al in strata_styles:
        sub = df[df["stratum"] == st]
        ax.scatter(
            sub["butterfly_deg"],
            sub["tau_DMA_max_deg"],
            s=sz,
            color=col,
            alpha=al,
            marker="*" if st == "core_anchors" else "o",
            edgecolors="black" if st == "core_anchors" else "none",
            linewidths=0.5 if st == "core_anchors" else 0.0,
            label=f"{lbl} ({len(sub):,})",
            zorder=6 if st == "core_anchors" else 2,
        )
    ax.set_xlabel("Central N10···S5 Butterfly Folding |θ_fold| (deg)")
    ax.set_ylabel("Max −N(CH₃)₂ TICT Torsion τ_DMA,max (deg)")
    ax.set_title("A. Butterfly Folding × TICT Spin-Vibronic ISC Plane")
    ax.legend(frameon=True, fontsize=7.5, loc="upper right")

    # Panel B: Thiazinium C-S Stretch / Ring-Opening vs Amino N Pyramidalization
    ax = axes[0, 1]
    for st, lbl, col, sz, al in strata_styles:
        sub = df[df["stratum"] == st]
        ax.scatter(
            sub["r_CS_max"],
            sub["pyr_DMA_max_deg"],
            s=sz,
            color=col,
            alpha=al,
            marker="*" if st == "core_anchors" else "o",
            edgecolors="black" if st == "core_anchors" else "none",
            linewidths=0.5 if st == "core_anchors" else 0.0,
            zorder=6 if st == "core_anchors" else 2,
        )
    ax.set_xlabel("Max Thiazinium Bond Length max r(C–S) (Å)")
    ax.set_ylabel("Max Amino Pyramidalization |θ_pyr,NMe₂| (deg)")
    ax.set_title("B. Thiazinium C–S Stretch & TICT Pyramidalization")

    # Panel C: Central Iminium C-N10 vs Thiazinium C-S5 Bonds
    ax = axes[0, 2]
    for st, lbl, col, sz, al in strata_styles:
        sub = df[df["stratum"] == st]
        ax.scatter(
            sub["r_CN_max"],
            sub["r_CS_max"],
            s=sz,
            color=col,
            alpha=al,
            marker="*" if st == "core_anchors" else "o",
            edgecolors="black" if st == "core_anchors" else "none",
            linewidths=0.5 if st == "core_anchors" else 0.0,
            zorder=6 if st == "core_anchors" else 2,
        )
    ax.set_xlabel("Central Aza Bond Length max r(C–N10) (Å)")
    ax.set_ylabel("Central Thia Bond Length max r(C–S5) (Å)")
    ax.set_title("C. Phenothiazinium Central Ring Breathing & Cleavage")

    # Panel D: Dual-Manifold Red-Light Energetics (E(T1) ~ 1.24 eV!)
    ax = axes[1, 0]
    sc = ax.scatter(df["dE_S0_eV"], df["dE_T1_eV"], c=df["gap_T1_S0_eV"], cmap="viridis_r", s=7, alpha=0.65)
    anc = df[df["stratum"] == "core_anchors"]
    ax.scatter(anc["dE_S0_eV"], anc["dE_T1_eV"], color="#dc2626", marker="*", s=65, edgecolors="black", linewidths=0.5, label="Core Anchors")
    ax.plot([0, 6.2], [0, 6.2], "--", color="#64748b", linewidth=1.0, label="E(T₁) = E(S₀)")
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("GFN2-xTB ΔE(T₁ − S₀) (eV)")
    ax.set_xlabel("Relative GFN2-xTB E(S₀, MB⁺) (eV)")
    ax.set_ylabel("Relative GFN2-xTB E(T₁, ³MB⁺) (eV)")
    ax.set_title("D. Red-Window Dual-Manifold Energetics & Gap Closure")
    ax.legend(frameon=True, fontsize=8, loc="lower right")

    # Panel E: MST Step-Size Histogram
    ax = axes[1, 1]
    non_root = df.loc[df["mst_depth"] > 0, "mst_parent_rmsd_A"]
    ax.hist(non_root, bins=42, color="#2563eb", alpha=0.82, edgecolor="white")
    med_r = float(np.median(non_root))
    p95_r = float(np.percentile(non_root, 95))
    ax.axvline(med_r, color="#dc2626", linestyle="--", linewidth=1.5, label=f"Median: {med_r:.3f} Å")
    ax.axvline(p95_r, color="#d97706", linestyle=":", linewidth=1.5, label=f"95th pct: {p95_r:.3f} Å")
    ax.set_xlabel("MST Parent → Child Kabsch RMSD (Å)")
    ax.set_ylabel("Number of Geometries")
    ax.set_title("E. MST Orbital-Seeding Step Sizes")
    ax.legend(frameon=True, fontsize=8.5, loc="upper right")

    # Panel F: HPC Job-Array Waves
    ax = axes[1, 2]
    depth_counts = df["mst_depth"].value_counts().sort_index()
    ax.bar(depth_counts.index, depth_counts.values, color="#059669", alpha=0.85, edgecolor="white")
    ax.set_xlabel("MST Propagation Wave (mst_depth)")
    ax.set_ylabel("Independent Parallel Jobs in Wave")
    ax.set_title(f"F. HPC Job-Array Waves (Max Depth = {int(df['mst_depth'].max())})")

    fig.suptitle(
        f"Methylene Blue⁺ ([C₁₆H₁₈N₃S]⁺, 108 DOFs, G₁₂₉₆ Fundamental Domain) — PES Dataset (N = {len(df):,}; {1296 * len(df):,} Global Symmetry Images)",
        fontsize=12.8,
        fontweight="bold",
    )
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def main():
    t0 = time.time()
    repo_root = Path(__file__).resolve().parent.parent.parent
    data_dir = repo_root / "data" / "methylene_blue"
    fig_dir = repo_root / "figures"
    work_dir = repo_root / "scratch_work_mb"
    fig_dir.mkdir(parents=True, exist_ok=True)

    with open(work_dir / "stage1_backbone.json") as f:
        bdata = json.load(f)

    topo = bdata["topology"]
    e_s0_ref = float(bdata["e_s0_ref_eV"])
    ref_s0 = np.array(bdata["ref_s0"], dtype=float)
    ref_asym = np.array(bdata["ref_asym"], dtype=float)
    nums = np.array(topo["nums"], dtype=int)
    symbols = topo["symbols"]
    perms_g16 = np.array(topo["perms_g16"], dtype=int)
    parities_g16 = np.array(topo["parities_g16"], dtype=float)

    core_anchors = [r for r in bdata["backbone"] if r["group"] in ("stationary", "surrogate_min", "seam_core")]
    core_pos = np.array([r["pos"] for r in core_anchors], dtype=np.float32)
    core_lbl = np.array([f"anchor:{r['name']}" for r in core_anchors])

    p2a = np.load(work_dir / "stage2a_pools.npz", allow_pickle=True)
    p2b = np.load(work_dir / "stage2b_md_pools.npz", allow_pickle=True)

    s3_pos = np.concatenate([p2a["s3a_surrogates_pos"], p2b["s3b_md_pos"]], axis=0)
    s3_lbl = np.concatenate([p2a["s3a_surrogates_lbl"], p2b["s3b_md_lbl"]], axis=0)

    t_can = time.time()
    raw_strata = [
        ("core_anchors", core_pos, core_lbl, len(core_pos), len(core_pos)),
        ("lac_sobol_wigner", p2a["s1_lac_wigner_pos"], p2a["s1_lac_wigner_lbl"], 3900, 32),
        ("vibronic_stencils", p2a["s2_stencils_pos"], p2a["s2_stencils_lbl"], 2500, 0),
        ("pipi_ct_surrogates", s3_pos, s3_lbl, 2100, 7),
        ("seam_slices_geodesics", p2a["s4_seams_geo_pos"], p2a["s4_seams_geo_lbl"], 2350, 64),
        ("md_metadynamics", p2b["s5_md_pos"], p2b["s5_md_lbl"], 2900, 0),
    ]

    canon_strata = []
    total_raw_count = 0
    for s_nm, parr, larr, quota, n_mand in raw_strata:
        total_raw_count += len(parr)
        p_can = canonicalize_g1296_batch(parr.astype(np.float64), ref_s0, ref_asym, topo).astype(np.float32)
        canon_strata.append((s_nm, p_can, larr, quota, n_mand))
    print(f"Canonicalized {total_raw_count:,} clash-free Methylene Blue+ geometries into G1296 cell in {time.time() - t_can:.2f} s")

    pairs, weights = build_skeletal_325_weights_mb(topo)
    fps_pos, fps_lbl, fps_cat = stratified_g1296_fps(canon_strata, perms_g16, parities_g16, pairs, weights, topo)

    t_qm = time.time()
    n_cand = len(fps_pos)
    chunks = np.array_split(np.arange(n_cand), 16)
    eval_tasks = [(ch.tolist(), nums, fps_pos[ch], topo, e_s0_ref) for ch in chunks if len(ch) > 0]
    print(f"Evaluating cationic (charge=+1) GFN2-xTB S0 & T1 energies on {n_cand:,} Methylene Blue+ G1296-FPS candidates across 4 workers...")
    with ProcessPoolExecutor(max_workers=4) as ex:
        chunk_outs = list(ex.map(_worker_eval_chunk, eval_tasks))

    flat_evals = sorted([item for sub in chunk_outs for item in sub], key=lambda x: x[0])
    print(f"Completed {2 * n_cand:,} singlepoints in {time.time() - t_qm:.2f} s")

    target_quotas = {
        "core_anchors": len(core_pos),
        "lac_sobol_wigner": 3500 - len(core_pos),
        "vibronic_stencils": 2200,
        "pipi_ct_surrogates": 1800,
        "seam_slices_geodesics": 2000,
        "md_metadynamics": 2500,
    }
    counts_by_cat = {k: 0 for k in target_quotas}
    kept_indices, overflow_pool = [], []
    meta_rows = {}

    for glob_i, ok, de_s0, de_t1, gap, cvs in flat_evals:
        cat = fps_cat[glob_i]
        is_core = cat == "core_anchors"
        if not ok:
            continue
        if (not is_core) and (de_s0 > 6.2 and de_t1 > 6.8):
            continue
        meta_rows[glob_i] = {
            "stratum": cat,
            "source_label": fps_lbl[glob_i],
            "dE_S0_eV": round(de_s0, 5),
            "dE_T1_eV": round(de_t1, 5),
            "gap_T1_S0_eV": round(gap, 5),
            **{k: round(v, 5) for k, v in cvs.items()},
        }
        if counts_by_cat[cat] < target_quotas[cat]:
            kept_indices.append(glob_i)
            counts_by_cat[cat] += 1
        else:
            overflow_pool.append(glob_i)

    target_total = 12000
    for extra_i in overflow_pool:
        if len(kept_indices) >= target_total:
            break
        kept_indices.append(extra_i)

    kept_indices = np.array(kept_indices[:target_total], dtype=int)
    kept_pos = fps_pos[kept_indices]
    df_kept = pd.DataFrame([meta_rows[i] for i in kept_indices])
    print(f"Retained N = {len(kept_pos):,} G1296-unique Methylene Blue+ geometries:")
    print(df_kept["stratum"].value_counts().to_string())

    aligned_pos, parent, depth, edge_rmsd, bfs_order = build_depth_bounded_mst(
        kept_pos, k_neighbors=160, max_depth=20, depth_penalty=0.0015
    )

    old_to_new = {int(old_i): new_i for new_i, old_i in enumerate(bfs_order)}
    final_pos = aligned_pos[bfs_order]
    df_final = df_kept.iloc[bfs_order].reset_index(drop=True)
    df_final.insert(0, "geom_id", np.arange(len(df_final), dtype=int))
    df_final.insert(1, "mst_parent_id", [old_to_new[int(parent[old_i])] if parent[old_i] >= 0 else -1 for old_i in bfs_order])
    df_final.insert(2, "mst_depth", [int(depth[old_i]) for old_i in bfs_order])
    df_final.insert(3, "mst_parent_rmsd_A", [round(float(edge_rmsd[old_i]), 5) for old_i in bfs_order])

    xyz_path = data_dir / f"methylene_blue_{len(df_final)}_mst_aligned.xyz"
    csv_path = data_dir / "mst_orbital_propagation_schedule.csv"
    h5_path = data_dir / "methylene_blue_pes_dataset.h5"
    pdb_path = data_dir / f"skeletal_anchors_{len(core_anchors)}.pdb"
    png_path = fig_dir / "methylene_blue_sampling_diagnostics.png"

    write_extended_xyz(xyz_path, symbols, final_pos, df_final)
    df_final.to_csv(csv_path, index=False)
    write_anchors_pdb(pdb_path, symbols, core_anchors)

    with h5py.File(h5_path, "w") as hf:
        hf.attrs["molecule"] = "Methylene Blue+ (3,7-Bis(dimethylamino)phenothiazin-5-ium)"
        hf.attrs["formula"] = "C16H18N3S+"
        hf.attrs["charge"] = 1
        hf.attrs["pubchem_cid"] = 4139
        hf.attrs["symmetry_group"] = "G1296 (Chirality-preserving CNPI: G16 skeletal/TICT/E* x C3^4 four methyl rotors)"
        hf.attrs["n_geometries"] = len(final_pos)
        hf.attrs["effective_global_images"] = 1296 * len(final_pos)
        hf.attrs["n_raw_candidates"] = total_raw_count
        hf.attrs["n_atoms"] = len(nums)
        hf.attrs["internal_dofs"] = 3 * len(nums) - 6
        hf.attrs["mst_max_depth"] = int(df_final["mst_depth"].max())
        hf.attrs["e_s0_ref_gfn2_eV"] = e_s0_ref
        hf.create_dataset("atomic_numbers", data=nums)
        hf.create_dataset("atomic_symbols", data=np.array(symbols, dtype="S2"))
        hf.create_dataset("positions_angstrom", data=final_pos, compression="gzip", compression_opts=4)
        hf.create_dataset("perms_g16_skeletal", data=perms_g16)
        hf.create_dataset("parities_g16_skeletal", data=parities_g16)
        hf.create_dataset("methyl_triads", data=np.array(topo["me_triads"], dtype=np.int32))
        hf.create_dataset("mst_parent_id", data=df_final["mst_parent_id"].to_numpy(dtype=np.int32), compression="gzip")
        hf.create_dataset("mst_depth", data=df_final["mst_depth"].to_numpy(dtype=np.int16), compression="gzip")
        hf.create_dataset("mst_parent_rmsd_A", data=df_final["mst_parent_rmsd_A"].to_numpy(dtype=np.float32), compression="gzip")
        hf.create_dataset("gfn2_dE_S0_eV", data=df_final["dE_S0_eV"].to_numpy(dtype=np.float32), compression="gzip")
        hf.create_dataset("gfn2_dE_T1_eV", data=df_final["dE_T1_eV"].to_numpy(dtype=np.float32), compression="gzip")
        hf.create_dataset("gfn2_gap_T1_S0_eV", data=df_final["gap_T1_S0_eV"].to_numpy(dtype=np.float32), compression="gzip")
        hf.create_dataset("butterfly_deg", data=df_final["butterfly_deg"].to_numpy(dtype=np.float32), compression="gzip")
        hf.create_dataset("tau_DMA_max_deg", data=df_final["tau_DMA_max_deg"].to_numpy(dtype=np.float32), compression="gzip")
        hf.create_dataset("tau_DMA_min_deg", data=df_final["tau_DMA_min_deg"].to_numpy(dtype=np.float32), compression="gzip")
        hf.create_dataset("pyr_DMA_max_deg", data=df_final["pyr_DMA_max_deg"].to_numpy(dtype=np.float32), compression="gzip")
        hf.create_dataset("r_CS_max_A", data=df_final["r_CS_max"].to_numpy(dtype=np.float32), compression="gzip")
        hf.create_dataset("r_CS_min_A", data=df_final["r_CS_min"].to_numpy(dtype=np.float32), compression="gzip")
        hf.create_dataset("r_CN_max_A", data=df_final["r_CN_max"].to_numpy(dtype=np.float32), compression="gzip")
        hf.create_dataset("asym_cyanine_A", data=df_final["asym_cyanine"].to_numpy(dtype=np.float32), compression="gzip")
        hf.create_dataset("stratum", data=df_final["stratum"].astype("S28").to_numpy(), compression="gzip")
        hf.create_dataset("freqs_s0_cm1", data=p2a["freqs_s0_cm1"].astype(np.float32))
        hf.create_dataset("freqs_t1_cm1", data=p2a["freqs_t1_cm1"].astype(np.float32))
        hf.create_dataset("active_modes_s0", data=p2a["active_modes_s0"].astype(np.int32))
        hf.create_dataset("active_modes_t1", data=p2a["active_modes_t1"].astype(np.int32))

    make_6panel_mb_diagnostics(df_final, str(png_path))

    non_root = df_final.loc[df_final["mst_depth"] > 0, "mst_parent_rmsd_A"]
    print("\n=== METHYLENE BLUE+ 12,000-GEOMETRY SUMMARY ===")
    print(f"Total Geometries : {len(df_final):,} (G1296-unique; {1296 * len(df_final):,} global symmetry images)")
    print(
        f"MST Stats        : max_depth={df_final['mst_depth'].max()} | "
        f"median_step={non_root.median():.4f} A | 95pct_step={np.percentile(non_root, 95):.4f} A | "
        f"max_step={non_root.max():.4f} A"
    )
    print(
        f"Coordinate Span  : butterfly=[{df_final['butterfly_deg'].min():.1f}, {df_final['butterfly_deg'].max():.1f}] deg | "
        f"tau_DMA=[{df_final['tau_DMA_max_deg'].min():.1f}, {df_final['tau_DMA_max_deg'].max():.1f}] deg | "
        f"r(C-S)_max=[{df_final['r_CS_max'].min():.3f}, {df_final['r_CS_max'].max():.3f}] A | "
        f"r(C-N)_max=[{df_final['r_CN_max'].min():.3f}, {df_final['r_CN_max'].max():.3f}] A"
    )
    print(f"Methylene Blue+ Stage 3 finished in {time.time() - t0:.2f} s.")


if __name__ == "__main__":
    main()
