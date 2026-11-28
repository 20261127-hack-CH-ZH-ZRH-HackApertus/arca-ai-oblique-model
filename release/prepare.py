# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow==12.1.1"]
# ///
"""Build Oblique fitting manifests in a private Galaxus release directory."""
import argparse
import json
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="private directory containing train.csv and dev.csv")
    args = parser.parse_args()
    os.umask(0o077)
    sys.path.insert(0, str(Path(__file__).resolve().parent / "curation"))
    from build import build

    report = build(args.dataset)
    print(json.dumps({"schema": report["schema"], "derived": report["derived"]}))


if __name__ == "__main__":
    main()
