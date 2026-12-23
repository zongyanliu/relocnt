"""Locate the bundled release and example data in a checkout or an installed wheel."""
from pathlib import Path

HERE = Path(__file__).resolve().parent


def find_data(name):
    """Return the directory called name, as shipped inside the package or beside it.

    The wheel force-includes release/ and example/ under the package, while a source
    checkout keeps them at the repository root.
    """
    for base in (HERE, HERE.parent):
        p = base / name
        if p.is_dir():
            return p
    raise FileNotFoundError(f"{name}/ not found in {HERE} or {HERE.parent}")
