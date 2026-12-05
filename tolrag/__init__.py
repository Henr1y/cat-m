"""CAT-M paired-input manufacturing research system."""

import os
import sys
from pathlib import Path

# Keep directory handles alive for Windows extension dependencies. The optional
# project-local DLL is a recorded conda-forge compatibility asset, not a system patch.
_dll_directories = []
if os.name == 'nt':
    search_dirs = (Path(sys.prefix) / 'Library' / 'bin', Path(sys.base_prefix) / 'Library' / 'bin',
                   Path(__file__).resolve().parents[1] / 'external' / 'native')
    for directory in dict.fromkeys(search_dirs):
        if directory.is_dir():
            _dll_directories.append(os.add_dll_directory(str(directory)))

__all__ = ["AP242ManufacturingPipeline", "parse_ap242"]


def __getattr__(name):
    # Static browsing and diagnostics do not require eagerly importing CAD code.
    if name == 'parse_ap242':
        from .ap242_parser import parse_ap242
        return parse_ap242
    if name == 'AP242ManufacturingPipeline':
        from .pipeline import AP242ManufacturingPipeline
        return AP242ManufacturingPipeline
    raise AttributeError(name)
