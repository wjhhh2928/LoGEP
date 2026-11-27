
"""Download one or more verified GP-WAITER benchmark archives from Zenodo."""

import argparse
import hashlib
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

RECORD = "https://zenodo.org/api/records/18779208/files"
MD5 = {
    "maize244": "906e1fb148137e9e0dad5673ae1ab7a3",
    "rice529": "88352842a0b4e6ac7024fa08151ff71b",
    "soybean14460": "73ee416ae0a99271924978f5b1ac7437",
    "soybean192": "7a3d7046e0a5836470d0d674ccf0e211",
    "wheat406": "f619200879603b6f29b992b67a8ba6a9",
}


def checksum(handle, destination=None):
    # Zenodo specifies MD5 for transport integrity of these public archives.
    digest = hashlib.md5()
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(chunk)
        if destination is not None:
            destination.write(chunk)
    return digest.hexdigest()


def download(name, folder):
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / f"{name}.zip"
    if file.exists():
        with file.open("rb") as handle:
            if checksum(handle) == MD5[name]:
                return file
        raise ValueError(f"Existing archive checksum mismatch: {file}")
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=folder, suffix=".partial", delete=False) as handle:
            temp = Path(handle.name)
            with urlopen(f"{RECORD}/{name}.zip/content", timeout=60) as response:
                identity = checksum(response, handle)
        if identity != MD5[name]:
            raise ValueError(f"Download checksum mismatch for {name}")
        os.replace(temp, file)
    finally:
        if temp:
            temp.unlink(missing_ok=True)
    return file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=sorted(MD5))
    parser.add_argument("--output", type=Path, default=Path("data/archives"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for name in dict.fromkeys(args.datasets):
        try:
            print(f"{RECORD}/{name}.zip/content  md5:{MD5[name]}" if args.dry_run else download(name, args.output))
        except (OSError, ValueError) as error:
            parser.exit(2, f"Download failed: {error}\n")


if __name__ == "__main__":
    main()
