"""Unified verifier & HPC SLURM wave helper across all molecules in the Photosensitizer PES Database."""

import json
from pathlib import Path
import h5py
import numpy as np
import pandas as pd


def main():
    repo_root = Path(__file__).resolve().parent.parent
    catalog_path = repo_root / "data" / "catalog.json"
    with open(catalog_path) as f:
        catalog = json.load(f)

    print("=== PHOTOSENSITIZER PES GEOMETRY DATABASE ===")
    print(f"Total Molecules     : {len(catalog['molecules'])}")
    total_unique = sum(m["n_geometries"] for m in catalog["molecules"])
    total_global = sum(m["effective_global_images"] for m in catalog["molecules"])
    print(f"Total Curated Geoms : {total_unique:,} CNPI-unique ({total_global:,} global symmetry-equivalent images)\n")

    for mol_entry in catalog["molecules"]:
        mol_dir = repo_root / mol_entry["directory"]
        h5_path = mol_dir / mol_entry["hdf5_file"]
        csv_path = mol_dir / mol_entry["mst_schedule_csv"]
        xyz_path = mol_dir / mol_entry["xyz_file"]

        with h5py.File(h5_path, "r") as hf:
            n_geoms = int(hf.attrs["n_geometries"])
            n_global = int(hf.attrs["effective_global_images"])
            n_raw = int(hf.attrs["n_raw_candidates"])
            n_atoms = int(hf.attrs["n_atoms"])
            dofs = int(hf.attrs["internal_dofs"])
            sym_grp = str(hf.attrs["symmetry_group"])
            pos = hf["positions_angstrom"][:]

        df = pd.read_csv(csv_path)
        assert len(df) == n_geoms == pos.shape[0], f"Count mismatch in {mol_entry['id']}!"
        non_root = df.loc[df["mst_depth"] > 0, "mst_parent_rmsd_A"]

        print(f"----------------------------------------------------------------------")
        print(f"[{mol_entry['id']}] {mol_entry['name']} ({mol_entry['formula']}, CID {mol_entry['pubchem_cid']})")
        print(f"  Class / Role     : {mol_entry['photophysical_class']}")
        print(f"  Atoms / DOFs     : {n_atoms} atoms / {dofs} internal DOFs")
        print(f"  Symmetry Group   : {sym_grp}")
        print(f"  Geometries       : {n_geoms:,} unique ({n_global:,} global; from {n_raw:,} candidates)")
        print(f"  Files            : {xyz_path.name} ({xyz_path.stat().st_size / (1024*1024):.2f} MB) | {h5_path.name} ({h5_path.stat().st_size / (1024*1024):.2f} MB)")
        print(f"  MST Schedule     : max_depth={df['mst_depth'].max()} waves | median_step={non_root.median():.4f} A | 95th_pct={np.percentile(non_root, 95):.4f} A")
        print("  Strata Counts    :", ", ".join(f"{k}={v}" for k, v in df["stratum"].value_counts().items()))
    print("----------------------------------------------------------------------")


if __name__ == "__main__":
    main()
