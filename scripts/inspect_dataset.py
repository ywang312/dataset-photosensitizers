"""Quick inspection & supercomputer job-array helper for the Benzophenone PES dataset."""

from pathlib import Path
import h5py
import numpy as np
import pandas as pd


def main():
    repo_root = Path(__file__).resolve().parent.parent
    data_dir = repo_root / "data"
    h5_path = data_dir / "benzophenone_pes_dataset.h5"
    csv_path = data_dir / "mst_orbital_propagation_schedule.csv"
    xyz_path = data_dir / "benzophenone_1182_mst_aligned.xyz"

    with h5py.File(h5_path, "r") as hf:
        n_geoms = int(hf.attrs["n_geometries"])
        n_atoms = int(hf.attrs["n_atoms"])
        dofs = int(hf.attrs["internal_dofs"])
        pos = hf["positions_angstrom"][:]
        perms_g8 = hf["perms_g8"][:]

    df = pd.read_csv(csv_path)
    assert len(df) == n_geoms == pos.shape[0], "Dataset count mismatch!"

    print(f"Molecule      : Benzophenone (C13H10O, PubChem CID 3102)")
    print(f"Atoms / DOFs  : {n_atoms} atoms / {dofs} internal DOFs")
    print(f"Geometries    : {n_geoms} (MST-ordered, Kabsch-aligned)")
    print(f"G8 Symmetry   : {perms_g8.shape[0]} exact nuclear permutations")
    print(f"XYZ File      : {xyz_path.name} ({xyz_path.stat().st_size / 1024:.1f} KB)")
    print(f"HDF5 File     : {h5_path.name} ({h5_path.stat().st_size / 1024:.1f} KB)")
    print("\n--- Subset Breakdown ---")
    print(df["category"].value_counts().to_string())

    non_root = df.loc[df["mst_depth"] > 0, "mst_parent_rmsd_A"]
    print("\n--- MST Orbital-Propagation Statistics ---")
    print(f"Root geometry : geom_id=0 ({df.loc[0, 'source_label']})")
    print(f"Max tree depth: {df['mst_depth'].max()} levels")
    print(f"Parent->Child : median={non_root.median():.4f} A | 95th pct={np.percentile(non_root, 95):.4f} A | max={non_root.max():.4f} A")

    print("\n--- Coordinate & GFN2-xTB Energy Ranges ---")
    print(f"r(C=O)        : {df['r_CO'].min():.3f} to {df['r_CO'].max():.3f} A")
    print(f"|theta_pyr|   : {df['pyr_deg'].min():.1f} to {df['pyr_deg'].max():.1f} deg")
    print(f"dE(S0)        : {df['dE_S0_eV'].min():.2f} to {df['dE_S0_eV'].max():.2f} eV")
    print(f"Gap(T1 - S0)  : {df['gap_T1_S0_eV'].min():.2f} to {df['gap_T1_S0_eV'].max():.2f} eV")


if __name__ == "__main__":
    main()
