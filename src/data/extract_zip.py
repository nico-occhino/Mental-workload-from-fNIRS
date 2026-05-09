"""Extract the Tufts fNIRS2MW sliding-window archive."""

from __future__ import annotations

import zipfile
from pathlib import Path

from src.utils.io import ensure_dir


def extract_zip(zip_path: str | Path, output_dir: str | Path, overwrite: bool = False) -> Path:
    """Extract ``zip_path`` into ``output_dir``.

    Parameters
    ----------
    zip_path:
        Archive containing files such as ``sub_1.csv`` and ``sub_97.csv``.
    output_dir:
        Destination directory.
    overwrite:
        If false, existing files are left as-is by ``ZipFile.extractall``.

    Returns
    -------
    Path
        The output directory.
    """

    zip_path = Path(zip_path)
    output_dir = ensure_dir(output_dir)
    if not zip_path.exists():
        raise FileNotFoundError(f"Zip file not found: {zip_path}")
    if overwrite:
        # Keep this conservative: remove only files contained in the archive.
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.namelist():
                target = output_dir / member
                if target.exists() and target.is_file():
                    target.unlink()
    print(f"Extracting {zip_path} -> {output_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(output_dir)
    print("Extraction complete.")
    return output_dir

