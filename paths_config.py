"""Shared configurable path definitions for all EEG analysis and figure scripts.

Environment variables (all optional; defaults preserve local workspace paths or
resolve relative to ``<repo>/data`` when present):
  APER_PROJECT_DIR  Directory containing exported CSVs and output figures (default: repo root).
  BCI_DATA_ROOT     Parent directory holding raw datasets and fsaverage (default: ``<repo>/data`` if present, else ``E:\\bci_data``).
  FS_DIR            Path to ``fsaverage`` directory (default: ``<BCI_DATA_ROOT>/MNE-fsaverage-data/fsaverage``).
  SUBJECTS_DIR      Parent FreeSurfer subjects directory (default: ``dirname(FS_DIR)``).
  EEGBCI_ROOT       Path to PhysioNet EEGBCI v1.0.0 EDF root (default: ``<BCI_DATA_ROOT>/MNE-eegbci-data/files/eegmmidb/1.0.0``).
  CHANG_ROOT        Path to Chang2025 EEG dataset root (default: ``<BCI_DATA_ROOT>/MNE-chang2025-data``).
"""

import os


PROJECT_ROOT = os.path.abspath(
    os.environ.get("APER_PROJECT_DIR", os.path.dirname(os.path.abspath(__file__)))
)


def _default_bci_root():
    """Return BCI_DATA_ROOT env override, ``<repo>/data`` if present, or local fallback."""
    env = os.environ.get("BCI_DATA_ROOT")
    if env:
        return os.path.abspath(env)
    local_data = os.path.join(PROJECT_ROOT, "data")
    if os.path.isdir(local_data):
        return local_data
    return r"E:\bci_data"


BCI_DATA_ROOT = _default_bci_root()

_default_subjects_dir = os.environ.get(
    "SUBJECTS_DIR", os.path.join(BCI_DATA_ROOT, "MNE-fsaverage-data")
)
FS_DIR = os.path.abspath(
    os.environ.get("FS_DIR", os.path.join(_default_subjects_dir, "fsaverage"))
)
SUBJECTS_DIR = os.path.abspath(
    os.environ.get("SUBJECTS_DIR", os.path.dirname(FS_DIR))
)

EEGBCI_ROOT = os.path.abspath(
    os.environ.get(
        "EEGBCI_ROOT",
        os.path.join(BCI_DATA_ROOT, "MNE-eegbci-data", "files", "eegmmidb", "1.0.0"),
    )
)
CHANG_ROOT = os.path.abspath(
    os.environ.get("CHANG_ROOT", os.path.join(BCI_DATA_ROOT, "MNE-chang2025-data"))
)
CHO2017_ROOT = os.path.abspath(
    os.environ.get("CHO2017_ROOT", os.path.join(BCI_DATA_ROOT, "Cho2017"))
)


def project_path(*parts):
    """Build an absolute path inside ``PROJECT_ROOT``."""
    return os.path.join(PROJECT_ROOT, *parts)
