"""Prevent a new run from mixing reports with an earlier completed run."""
from pathlib import Path


def fresh_run_directory(path):
    original=Path(path);candidate=original;index=2
    # Treat incomplete runs as occupied too; never delete or silently overwrite.
    while candidate.exists() and any(candidate.iterdir()):
        candidate=original.with_name(original.name+f'_{index}');index+=1
    return candidate
