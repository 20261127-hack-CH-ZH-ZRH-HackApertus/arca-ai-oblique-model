"""Verify an ARCA review archive against its externally supplied SHA-256."""
import argparse
import hashlib
import json
import re
import stat
import zipfile
from pathlib import Path, PurePosixPath


def verify(archive, expected):
    if not re.fullmatch(r"[a-f0-9]{64}", expected):
        raise ValueError("supply the independently received 64-character SHA-256")
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError("archive SHA-256 differs from the supplied receipt")
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        if len(set(names)) != len(names):
            raise ValueError("duplicate archive member")
        if sum(member.file_size for member in bundle.infolist()) > 32 * 1024**2:
            raise ValueError("unexpected package size")
        for member in bundle.infolist():
            path = PurePosixPath(member.filename)
            if (path.is_absolute() or ".." in path.parts or "\\" in member.filename
                    or str(path) != member.filename or not stat.S_ISREG(member.external_attr >> 16)):
                raise ValueError("unexpected member path or type")
        manifest = json.loads(bundle.read("entry-manifest.json"))
        files = manifest["files_sha256"]
        if set(files) != set(names) - {"entry-manifest.json"}:
            raise ValueError("manifest and ZIP list different members")
        for name, checksum in files.items():
            if hashlib.sha256(bundle.read(name)).hexdigest() != checksum:
                raise ValueError(f"member checksum mismatch for {name}")
    return len(names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("sha256", help="SHA-256 received separately from the ZIP")
    args = parser.parse_args()
    try:
        count = verify(args.archive, args.sha256)
    except (KeyError, ValueError, OSError, zipfile.BadZipFile) as exc:
        parser.exit(2, f"{exc}\n")
    print(f"Verified {count} members and archive SHA-256 {args.sha256}")


if __name__ == "__main__":
    main()
