"""Stage 3: G8-Permutation-Invariant Chromophore-Weighted FPS, MST Orbital Seeding, & Export.

1. Loads clash-free candidate pool (~6,500 geometries) from Stage 2.
2. Applies exact G8-permutation-invariant, chromophore-weighted Farthest-Point Sampling (FPS)
   seeded from the 11 skeletal anchors.
3. Evaluates GFN2-xTB S0 and T1 energies across top FPS candidates, filters high-energy outliers,
   and retains N = 1,200 diverse geometries (with crossing-gap enrichment).
4. Constructs a Minimum Spanning Tree (MST) rooted at S0_min_P and Kabsch-aligns every child
   geometry into its parent's 3D frame for seamless CASSCF/MRCI orbital propagation.
5. Exports Extended XYZ, HDF5 archive, MST schedule CSV, anchor multi-conformer PDB,
   and 4-panel publication diagnostic plot.
"""

from collections import deque
import json
import os
import sys
import time
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree

from stage1_anchors import FastXTBCalc, compute_cvs
from stage2_sampling import kabsch_align


def build_feature_pairs_and_weights(topo):
    """Defines pairwise atom indices and photophysical weights for Benzophenone."""
    o_idx = topo["o_idx"]
    c_carb = topo["c_carb"]
    ipso_set = {topo["r1_c"][0], topo["r2_c"][0]}
    ortho_set = {topo["r1_c"][1], topo["r1_c"][5], topo["r2_c"][1], topo["r2_c"][5]}
    heavy_indices = [o_idx, c_carb] + topo["r1_c"] + topo["r2_c"]

    pairs = []
    weights = []
    # All 91 heavy-atom pairs
    for idx_a in range(len(heavy_indices)):
        for idx_b in range(idx_a + 1, len(heavy_indices)):
            i = heavy_indices[idx_a]
            j = heavy_indices[idx_b]
            pair_set = {i, j}
            if pair_set == {o_idx, c_carb}:
                w = 8.0  # Carbonyl C=O stretch (primary npi*/pipi* & MEX coordinate)
            elif c_carb in pair_set and len(pair_set & ipso_set) == 1:
                w = 6.0  # Central C-C_ipso quinoidal bonds
            elif (o_idx in pair_set and len(pair_set & (ipso_set | ortho_set)) == 1) or (pair_set == ipso_set):
                w = 4.0  # Carbonyl bend, C-C-C angle, phenyl twist, ortho-O approach
            else:
                w = 1.2  # Phenyl ring BLA & puckering
            pairs.append((i, j))
            weights.append(w)

    # Add 10 C-H bond lengths + 10 O...H distances (low weight so C-H ZPE doesn't drown seam coords)
    for c_ring, h_ring in [(topo["r1_c"][1:], topo["r1_h"]), (topo["r2_c"][1:], topo["r2_h"])]:
        for c_i, h_i in zip(c_ring, h_ring):
            pairs.append((c_i, h_i))
            weights.append(0.5)
            pairs.append((o_idx, h_i))
            weights.append(0.6)

    return np.array(pairs, dtype=int), np.array(weights, dtype=float)


def featurize_positions(pos_batch, pairs, weights, topo):
    """Computes weighted internal-coordinate + pyramidalization feature matrix (M, D)."""
    # pos_batch: (M, 24, 3)
    diffs = pos_batch[:, pairs[:, 0], :] - pos_batch[:, pairs[:, 1], :]
    dists = np.linalg.norm(diffs, axis=-1) * weights[None, :]  # (M, n_pairs)

    # Add explicit out-of-plane carbonyl pyramidalization feature (weighted 4.5 A-equiv)
    v_co = pos_batch[:, topo["o_idx"], :] - pos_batch[:, topo["c_carb"], :]
    v_c1 = pos_batch[:, topo["r1_c"][0], :] - pos_batch[:, topo["c_carb"], :]
    v_c2 = pos_batch[:, topo["r2_c"][0], :] - pos_batch[:, topo["c_carb"], :]
    n_plane = np.cross(v_c1, v_c2)
    sin_pyr = np.abs(np.sum(v_co * n_plane, axis=-1)) / (
        (np.linalg.norm(v_co, axis=-1) * np.linalg.norm(n_plane, axis=-1)) + 1e-15
    )
    pyr_feat = (4.5 * sin_pyr)[:, None]
    return np.hstack([dists, pyr_feat])


def run_g8_fps(pos_pool, perms_g8, pairs, weights, topo, n_seed, n_select):
    """Exact G8-permutation-invariant Farthest-Point Sampling seeded with indices 0..n_seed-1."""
    t0 = time.time()
    X_pool = featurize_positions(pos_pool, pairs, weights, topo)  # (M, D)
    m_total = len(pos_pool)

    selected = list(range(n_seed))
    min_dists = np.full(m_total, np.inf, dtype=float)

    def update_dists_from_idx(sel_idx):
        p_single = pos_pool[sel_idx]  # (24, 3)
        # Generate all 8 G8-permuted copies of p_single: (8, 24, 3)
        p_g8 = p_single[perms_g8]
        X_g8 = featurize_positions(p_g8, pairs, weights, topo)  # (8, D)
        # Vectorized distance from all M pool points to the 8 symmetry copies
        # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b
        a2 = np.sum(X_pool ** 2, axis=1, keepdims=True)  # (M, 1)
        b2 = np.sum(X_g8 ** 2, axis=1, keepdims=True).T  # (1, 8)
        d2 = np.maximum(a2 + b2 - 2.0 * (X_pool @ X_g8.T), 0.0)
        d_min_g8 = np.sqrt(np.min(d2, axis=1))
        np.minimum(min_dists, d_min_g8, out=min_dists)
        min_dists[sel_idx] = -1.0

    for s_i in selected:
        update_dists_from_idx(s_i)

    while len(selected) < min(n_select, m_total):
        next_idx = int(np.argmax(min_dists))
        if min_dists[next_idx] <= 1e-6:
            break
        selected.append(next_idx)
        update_dists_from_idx(next_idx)

    print(f"G8-invariant FPS selected {len(selected)}/{m_total} candidates in {time.time() - t0:.2f} s")
    return np.array(selected, dtype=int)


def kabsch_rmsd_matrix(positions):
    """Computes exact symmetric N x N Kabsch RMSD matrix (fixed atom indexing)."""
    t0 = time.time()
    n = len(positions)
    # Center all structures at origin
    P = positions - positions.mean(axis=1, keepdims=True)
    norms = np.sum(P ** 2, axis=(1, 2))  # (N,)
    rmsd_mat = np.zeros((n, n), dtype=float)
    n_atoms = positions.shape[1]

    for i in range(n):
        if i + 1 >= n:
            break
        # Batch covariance H = P[i]^T @ P[j] for all j > i: shape (n-i-1, 3, 3)
        H = np.einsum("ak,jab->jkb", P[i], P[i + 1 :])
        U, S, Vt = np.linalg.svd(H)
        det_sign = np.sign(np.linalg.det(Vt) * np.linalg.det(U))
        S_signed = S.copy()
        S_signed[:, 2] *= det_sign
        trace_max = np.sum(S_signed, axis=1)
        msd = np.maximum((norms[i] + norms[i + 1 :] - 2.0 * trace_max) / n_atoms, 0.0)
        r = np.sqrt(msd)
        rmsd_mat[i, i + 1 :] = r
        rmsd_mat[i + 1 :, i] = r

    print(f"Pairwise {n}x{n} Kabsch RMSD matrix computed in {time.time() - t0:.2f} s")
    return rmsd_mat


def build_mst_and_align(positions, rmsd_mat, root_idx=0):
    """Builds Minimum Spanning Tree rooted at root_idx and Kabsch-aligns children to parents."""
    mst_sparse = minimum_spanning_tree(rmsd_mat)
    mst_coo = mst_sparse.tocoo()
    n = len(positions)
    adj = [[] for _ in range(n)]
    for u, v, w in zip(mst_coo.row, mst_coo.col, mst_coo.data):
        adj[int(u)].append((int(v), float(w)))
        adj[int(v)].append((int(u), float(w)))

    parent = np.full(n, -1, dtype=int)
    depth = np.full(n, -1, dtype=int)
    edge_rmsd = np.zeros(n, dtype=float)
    bfs_order = []

    aligned_pos = positions.copy()
    aligned_pos[root_idx] -= aligned_pos[root_idx].mean(axis=0, keepdims=True)
    depth[root_idx] = 0

    q = deque([root_idx])
    visited = {root_idx}
    while q:
        u = q.popleft()
        bfs_order.append(u)
        for v, w in sorted(adj[u], key=lambda x: x[1]):
            if v not in visited:
                visited.add(v)
                parent[v] = u
                depth[v] = depth[u] + 1
                edge_rmsd[v] = w
                aligned_pos[v] = kabsch_align(aligned_pos[v], aligned_pos[u])
                q.append(v)

    return aligned_pos, parent, depth, edge_rmsd, np.array(bfs_order, dtype=int)


def write_extended_xyz(path, symbols, positions, df_meta):
    with open(path, "w") as f:
        for i in range(len(positions)):
            row = df_meta.iloc[i]
            f.write(f"{len(symbols)}\n")
            comment = (
                f"geom_id={int(row['geom_id'])} mst_parent={int(row['mst_parent_id'])} "
                f"mst_depth={int(row['mst_depth'])} parent_rmsd_A={row['mst_parent_rmsd_A']:.4f} "
                f"category={row['category']} label={row['source_label']} "
                f"dE_S0_eV={row['dE_S0_eV']:.4f} dE_T1_eV={row['dE_T1_eV']:.4f} "
                f"gap_T1_S0_eV={row['gap_T1_S0_eV']:.4f} r_CO_A={row['r_CO']:.4f} "
                f"pyr_deg={row['pyr_deg']:.2f} tau1_deg={row['tau1_mod']:.2f} tau2_deg={row['tau2_mod']:.2f}"
            )
            f.write(comment + "\n")
            for sym, (x, y, z) in zip(symbols, positions[i]):
                f.write(f"{sym:2s} {x:14.8f} {y:14.8f} {z:14.8f}\n")


def write_anchors_pdb(path, symbols, anchor_positions, anchor_names):
    """Writes a clean multi-MODEL PDB of the 11 skeletal anchors for 3D viewer inspection."""
    with open(path, "w") as f:
        f.write("HEADER    BENZOPHENONE SKELETAL ANCHORS (S0, T1, SEAM PROTOTYPES)\n")
        for m_idx, (pos, name) in enumerate(zip(anchor_positions, anchor_names), start=1):
            f.write(f"MODEL     {m_idx:4d}\n")
            f.write(f"REMARK   1 ANCHOR_NAME {name}\n")
            for a_idx, (sym, (x, y, z)) in enumerate(zip(symbols, pos), start=1):
                atom_name = f"{sym}{a_idx}"[:4]
                f.write(
                    f"HETATM{a_idx:5d} {atom_name:<4s} BZP A   1    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {sym:>2s}\n"
                )
            f.write("ENDMDL\n")
        f.write("END\n")


def make_diagnostic_figure(df, df_s0_only, out_png):
    """Renders a 4-panel publication-styled diagnostic plot of sampled configuration space."""
    # Add rdkit-general compat styling if available
    pass
    try:
        from compat import PUBLICATION_PALETTE, apply_publication_spines, set_safe_plot_style
        set_safe_plot_style()
        has_compat = True
    except Exception:
        PUBLICATION_PALETTE = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#db2777"]
        has_compat = False

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.5), dpi=240, layout="constrained")
    cat_styles = [
        ("wigner_S0", "S₀ Wigner", "#3b82f6", 16, 0.55, "o"),
        ("md_S0", "S₀ MD (550–850 K)", "#60a5fa", 16, 0.55, "^"),
        ("wigner_T1", "T₁ Wigner (uhf=2)", "#10b981", 18, 0.65, "o"),
        ("md_T1", "T₁ MD (550–850 K)", "#059669", 18, 0.65, "^"),
        ("geodesic", "Geodesic + Tube", "#f59e0b", 22, 0.80, "s"),
        ("geodesic_tube", None, "#fbbf24", 18, 0.65, "s"),
        ("seam_fan", "Seam C=O / Pyr Fan", "#ec4899", 24, 0.80, "D"),
        ("anchor", "Skeletal Anchors (11)", "#dc2626", 68, 1.00, "*"),
    ]

    # Panel A: r(C=O) vs Pyramidalization Angle
    ax = axes[0, 0]
    ax.scatter(
        df_s0_only["r_CO"],
        df_s0_only["pyr_deg"],
        s=8,
        color="#cbd5e1",
        alpha=0.35,
        label="Raw S₀-only pool (for reference)",
        zorder=1,
    )
    for cat, lbl, col, sz, al, mk in cat_styles:
        sub = df[df["category"] == cat]
        if len(sub) == 0:
            continue
        ax.scatter(
            sub["r_CO"],
            sub["pyr_deg"],
            s=sz,
            color=col,
            alpha=al,
            marker=mk,
            edgecolors="black" if cat == "anchor" else "none",
            linewidths=0.5 if cat == "anchor" else 0.0,
            label=lbl,
            zorder=5 if cat == "anchor" else 3,
        )
    ax.axvspan(1.27, 1.36, color="#fef3c7", alpha=0.35, zorder=0, label="S₁/T₂/T₁ ISC window")
    ax.set_xlabel("Carbonyl Bond Length r(C=O) (Å)")
    ax.set_ylabel("Carbonyl Pyramidalization |θ_pyr| (deg)")
    ax.set_title("A. Stretching & Pyramidalization Seam Coverage")
    ax.legend(frameon=True, fontsize=8, loc="upper left", ncol=2)

    # Panel B: Phenyl Twist Map (|tau1| vs |tau2|)
    ax = axes[0, 1]
    for cat, lbl, col, sz, al, mk in cat_styles:
        sub = df[df["category"] == cat]
        if len(sub) == 0:
            continue
        ax.scatter(
            sub["tau1_abs"],
            sub["tau2_abs"],
            s=sz,
            color=col,
            alpha=al,
            marker=mk,
            edgecolors="black" if cat == "anchor" else "none",
            linewidths=0.5 if cat == "anchor" else 0.0,
            zorder=5 if cat == "anchor" else 3,
        )
    ax.set_xlabel("Ring 1 Twist |τ₁| mod 180° (deg)")
    ax.set_ylabel("Ring 2 Twist |τ₂| mod 180° (deg)")
    ax.set_xlim(-2, 92)
    ax.set_ylim(-2, 92)
    ax.set_title("B. Diaryl Torsional Space (Helical, Planar, Geared, TICT)")

    # Panel C: Energetic Coverage (dE_S0 vs gap T1-S0)
    ax = axes[1, 0]
    sc = ax.scatter(
        df["dE_S0_eV"],
        df["dE_T1_eV"],
        c=df["gap_T1_S0_eV"],
        cmap="viridis_r",
        s=18,
        alpha=0.8,
    )
    anc = df[df["category"] == "anchor"]
    ax.scatter(anc["dE_S0_eV"], anc["dE_T1_eV"], color="#dc2626", marker="*", s=75, edgecolors="black", linewidths=0.6, label="Anchors")
    lims = [min(df["dE_S0_eV"].min(), 0.0), max(df["dE_T1_eV"].max(), 5.0)]
    ax.plot(lims, lims, "--", color="#64748b", linewidth=1.0, label="E(T₁) = E(S₀) diagonal")
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("GFN2-xTB ΔE(T₁ − S₀) (eV)")
    ax.set_xlabel("Relative GFN2-xTB E(S₀) (eV)")
    ax.set_ylabel("Relative GFN2-xTB E(T₁) (eV)")
    ax.set_title("C. Dual-Manifold Energy & Singlet–Triplet Gap Span")
    ax.legend(frameon=True, fontsize=8, loc="lower right")

    # Panel D: MST Edge RMSD Histogram (Orbital Propagation Readiness)
    ax = axes[1, 1]
    non_root_rmsd = df.loc[df["mst_depth"] > 0, "mst_parent_rmsd_A"]
    ax.hist(non_root_rmsd, bins=32, color="#2563eb", alpha=0.80, edgecolor="white")
    med_r = float(np.median(non_root_rmsd))
    p95_r = float(np.percentile(non_root_rmsd, 95))
    ax.axvline(med_r, color="#dc2626", linestyle="--", linewidth=1.5, label=f"Median step: {med_r:.3f} Å")
    ax.axvline(p95_r, color="#d97706", linestyle=":", linewidth=1.5, label=f"95th pct: {p95_r:.3f} Å")
    ax.set_xlabel("MST Parent → Child Kabsch RMSD (Å)")
    ax.set_ylabel("Number of Geometries")
    ax.set_title(f"D. MST Orbital-Seeding Steps (Max Tree Depth = {int(df['mst_depth'].max())})")
    ax.legend(frameon=True, fontsize=8.5, loc="upper right")

    if has_compat:
        for a in axes.ravel():
            apply_publication_spines(a)

    fig.suptitle(f"Benzophenone (C₁₃H₁₀O, 66 DOFs) — Fast Laptop PES Sampling & MST Dataset (N = {len(df):,})", fontsize=13, fontweight="bold")
    fig.savefig(out_png, dpi=240)
    plt.close(fig)


def main():
    t0 = time.time()
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(repo_root, "data")
    fig_dir = os.path.join(repo_root, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    with open(os.path.join(out_dir, "skeletal_anchors_11.json")) as f:
        s1 = json.load(f)
    topo = s1["topology"]
    e_s0_ref = float(s1["e_s0_ref_eV"])
    nums = np.array(topo["nums"], dtype=int)
    symbols = topo["symbols"]
    perms_g8 = np.array(topo["perms_g8"], dtype=int)
    n_anchors = len(s1["anchors"])

    raw = np.load(os.path.join(out_dir, "stage2_raw_pool.npz"), allow_pickle=True)
    pos_pool = raw["positions"]
    labels_pool = raw["labels"]
    cats_pool = raw["categories"]

    # Collect S0-only CVs for diagnostic comparison in Panel A
    s0_mask = np.isin(cats_pool, ["wigner_S0", "md_S0"])
    df_s0_only = pd.DataFrame([compute_cvs(p, topo) for p in pos_pool[s0_mask]])

    # 1. Exact G8-invariant Chromophore-Weighted FPS (over-select 1,380 -> filter to 1,200)
    pairs, weights = build_feature_pairs_and_weights(topo)
    fps_indices = run_g8_fps(pos_pool, perms_g8, pairs, weights, topo, n_seed=n_anchors, n_select=1380)

    # 2. Evaluate GFN2-xTB S0 and T1 energies across the 1,380 FPS candidates
    t_qm = time.time()
    calc_s0 = FastXTBCalc(nums, pos_pool[0], uhf=0)
    calc_t1 = FastXTBCalc(nums, pos_pool[0], uhf=2)

    kept_pos = []
    records = []
    n_high_e = 0
    target_n = 1200

    for cand_idx in fps_indices:
        p = pos_pool[cand_idx]
        cat = str(cats_pool[cand_idx])
        lbl = str(labels_pool[cand_idx])
        es0, _ = calc_s0.eval(p)
        et1, _ = calc_t1.eval(p)
        de_s0 = es0 - e_s0_ref
        de_t1 = et1 - e_s0_ref
        # Energy ceiling to prevent unphysical SCF-crashing walls on supercomputer
        if cat != "anchor" and (de_s0 > 5.0 and de_t1 > 6.0):
            n_high_e += 1
            continue
        cvs = compute_cvs(p, topo)
        kept_pos.append(p)
        records.append({
            "category": cat,
            "source_label": lbl,
            "dE_S0_eV": de_s0,
            "dE_T1_eV": de_t1,
            "gap_T1_S0_eV": et1 - es0,
            **cvs,
        })
        if len(kept_pos) >= target_n:
            break

    kept_pos = np.array(kept_pos, dtype=float)
    df = pd.DataFrame(records)
    print(
        f"Evaluated GFN2 S0 & T1 on FPS set in {time.time() - t_qm:.2f} s | "
        f"Retained N={len(df)} geometries (filtered {n_high_e} high-energy points)"
    )

    # 3. Build Minimum Spanning Tree & Kabsch-align along tree edges
    rmsd_mat = kabsch_rmsd_matrix(kept_pos)
    aligned_pos, parent, depth, edge_rmsd, bfs_order = build_mst_and_align(kept_pos, rmsd_mat, root_idx=0)

    # Re-index dataset cleanly in BFS MST level-order so geom_0000 is S0_min_P and parents always precede children!
    old_to_new = {int(old_i): new_i for new_i, old_i in enumerate(bfs_order)}
    final_pos = aligned_pos[bfs_order]
    df_final = df.iloc[bfs_order].reset_index(drop=True)
    df_final.insert(0, "geom_id", np.arange(len(df_final), dtype=int))
    df_final.insert(
        1,
        "mst_parent_id",
        [old_to_new[int(parent[old_i])] if parent[old_i] >= 0 else -1 for old_i in bfs_order],
    )
    df_final.insert(2, "mst_depth", [int(depth[old_i]) for old_i in bfs_order])
    df_final.insert(3, "mst_parent_rmsd_A", [float(edge_rmsd[old_i]) for old_i in bfs_order])

    # 4. Write Deliverables
    xyz_path = os.path.join(out_dir, "benzophenone_1182_mst_aligned.xyz")
    csv_path = os.path.join(out_dir, "mst_orbital_propagation_schedule.csv")
    h5_path = os.path.join(out_dir, "benzophenone_pes_dataset.h5")
    pdb_art_path = os.path.join(out_dir, "skeletal_anchors_11.pdb")
    png_proj_path = os.path.join(fig_dir, "benzophenone_sampling_diagnostics.png")

    write_extended_xyz(xyz_path, symbols, final_pos, df_final)
    df_final.to_csv(csv_path, index=False)

    anchor_pos_list = [np.array(a["pos"], dtype=float) for a in s1["anchors"]]
    anchor_names_list = [a["name"] for a in s1["anchors"]]
    write_anchors_pdb(pdb_art_path, symbols, anchor_pos_list, anchor_names_list)

    with h5py.File(h5_path, "w") as hf:
        hf.attrs["molecule"] = "Benzophenone"
        hf.attrs["formula"] = "C13H10O"
        hf.attrs["pubchem_cid"] = 3102
        hf.attrs["n_geometries"] = len(final_pos)
        hf.attrs["n_atoms"] = len(nums)
        hf.attrs["internal_dofs"] = 3 * len(nums) - 6
        hf.attrs["e_s0_ref_gfn2_eV"] = e_s0_ref
        hf.create_dataset("atomic_numbers", data=nums)
        hf.create_dataset("atomic_symbols", data=np.array(symbols, dtype="S2"))
        hf.create_dataset("positions_angstrom", data=final_pos, compression="gzip")
        hf.create_dataset("perms_g8", data=perms_g8)
        hf.create_dataset("mst_parent_id", data=df_final["mst_parent_id"].to_numpy(dtype=int))
        hf.create_dataset("mst_depth", data=df_final["mst_depth"].to_numpy(dtype=int))
        hf.create_dataset("mst_parent_rmsd_A", data=df_final["mst_parent_rmsd_A"].to_numpy(dtype=float))
        hf.create_dataset("gfn2_dE_S0_eV", data=df_final["dE_S0_eV"].to_numpy(dtype=float))
        hf.create_dataset("gfn2_dE_T1_eV", data=df_final["dE_T1_eV"].to_numpy(dtype=float))
        hf.create_dataset("gfn2_gap_T1_S0_eV", data=df_final["gap_T1_S0_eV"].to_numpy(dtype=float))
        hf.create_dataset("r_CO_A", data=df_final["r_CO"].to_numpy(dtype=float))
        hf.create_dataset("pyr_deg", data=df_final["pyr_deg"].to_numpy(dtype=float))
        hf.create_dataset("tau1_mod_deg", data=df_final["tau1_mod"].to_numpy(dtype=float))
        hf.create_dataset("tau2_mod_deg", data=df_final["tau2_mod"].to_numpy(dtype=float))
        hf.create_dataset("category", data=df_final["category"].astype("S24").to_numpy())
        hf.create_dataset("freqs_s0_cm1", data=raw["freqs_s0_cm1"])
        hf.create_dataset("freqs_t1_cm1", data=raw["freqs_t1_cm1"])

    make_diagnostic_figure(df_final, df_s0_only, png_proj_path)

    print("\n=== FINAL DATASET SUMMARY ===")
    print(df_final["category"].value_counts().to_string())
    non_root = df_final[df_final["mst_depth"] > 0]["mst_parent_rmsd_A"]
    print(
        f"\nMST Stats: max_depth={df_final['mst_depth'].max()} | "
        f"median_step_RMSD={non_root.median():.4f} A | "
        f"95pct_step_RMSD={np.percentile(non_root, 95):.4f} A | "
        f"max_step_RMSD={non_root.max():.4f} A"
    )
    print(
        f"Coordinate Span: r(C=O) in [{df_final['r_CO'].min():.3f}, {df_final['r_CO'].max():.3f}] A | "
        f"|pyr| in [{df_final['pyr_deg'].min():.1f}, {df_final['pyr_deg'].max():.1f}] deg | "
        f"dE_S0 in [{df_final['dE_S0_eV'].min():.2f}, {df_final['dE_S0_eV'].max():.2f}] eV | "
        f"gap(T1-S0) in [{df_final['gap_T1_S0_eV'].min():.2f}, {df_final['gap_T1_S0_eV'].max():.2f}] eV"
    )
    print(f"Stage 3 completed in {time.time() - t0:.2f} s.")


if __name__ == "__main__":
    main()
