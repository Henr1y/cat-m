"""Relocate the bundled Windows environment while retaining device path literals."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


def main() -> None:
    root = Path(sys.prefix).resolve()
    path = root / 'Scripts/conda-unpack-script.py'
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location('cat_m_conda_unpack', path)
    unpack = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(unpack)

    # conda-pack 0.9.1 removes extended-length Windows path markers from
    # all pip-managed text files, even when no environment prefix matches.
    # That corrupts valid Python path literals. Replace only the old prefix.
    def text_replace(data, placeholder, new_prefix):
        return data.replace(placeholder.encode('utf-8'), new_prefix.encode('utf-8'))

    unpack.text_replace = text_replace
    for name, placeholder, mode in unpack._prefix_records:
        destination = (root / name).resolve()
        if not destination.is_relative_to(root):
            raise ValueError('Invalid relocation path in the bundled runtime.')
        unpack.update_prefix(destination.as_posix(), root.as_posix(), placeholder, mode=mode)


if __name__ == '__main__':
    main()
