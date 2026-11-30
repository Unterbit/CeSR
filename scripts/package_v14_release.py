#!/usr/bin/env python3
"""Package the v14 project and measured evidence, excluding local caches."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_PARTS = {"__pycache__", ".pytest_cache", ".venv", ".git", ".mypy_cache", ".ruff_cache"}


def included(path):
    rel = path.relative_to(ROOT)
    return (path.is_file() and not set(rel.parts).intersection(EXCLUDED_PARTS)
            and path.suffix not in {".pyc", ".pyo"}
            and not str(rel).startswith("outputs/search_experience/")
            and not path.name.endswith(".tmp"))


def package(output):
    output = Path(output).resolve()
    if output.is_relative_to(ROOT):
        raise ValueError("Place the release ZIP outside the source tree.")
    output.parent.mkdir(parents=True, exist_ok=True)
    files = [p for p in sorted(ROOT.rglob("*")) if included(p)]
    contents = {}
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            relative = path.relative_to(ROOT).as_posix()
            if relative == "DELIVERY_SHA256.json":
                relative = "DELIVERY_SHA256_V13_HISTORICAL.json"
            data = path.read_bytes()
            contents[relative] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
            archive.writestr("CeSR_v0_14/" + relative, data)
        manifest = {
            "format": "cesr-release-1", "version": "0.14.0",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "original_v13_archive_sha256": "65c0dae2a6175c07f825b6863836a988a0b6f6b17f0db15b51422b086a8a38ae",
            "scope": "Complete project source and retained historical evidence, plus v14 validation. Environments, bytecode, caches and local routing history are excluded.",
            "files": contents,
        }
        archive.writestr("CeSR_v0_14/DELIVERY_SHA256.json", json.dumps(manifest, indent=2) + "\n")
    with zipfile.ZipFile(output) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"ZIP CRC verification failed: {bad}")
        for name, details in contents.items():
            if hashlib.sha256(archive.read("CeSR_v0_14/" + name)).hexdigest() != details["sha256"]:
                raise RuntimeError(f"Release integrity mismatch: {name}")
    receipt = {"path": str(output), "bytes": output.stat().st_size,
               "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
               "file_count": len(contents) + 1, "crc_verified": True,
               "every_file_sha256_verified": True}
    output.with_suffix(".receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    print(json.dumps(package(parser.parse_args().out), indent=2))
