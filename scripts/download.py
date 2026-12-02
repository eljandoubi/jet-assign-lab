"""Download the Zenodo files used by the study and check their md5 sums."""

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

RECORD = "14277439"
FILES = {
    "hh_mh125_testing.h5": "dfe443ec1ac32cdb4b660fb4de3d5040",
    "hhh_mh125_testing.h5": "49870c88ffe808e83924f3c08f9cf542",
    "qcd_testing.h5": "994e2896f668f1cd07f63d2d1c8bca83",
    "qcd_training.h5": "1ba1535e995582f66bb11845813ddac0",
    "hh_mh125_training.h5": "45068f9c8a79853ea9c184a202df028e",
    "hhh_mh125_training.h5": "91471c7c2178382871496be9317c4126",
}
# Zenodo refuses the short default user agent of curl
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 Chrome/124.0 Safari/537.36"
)


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(name: str, folder: Path, noproxy: bool) -> bool:
    target = folder / name
    for attempt in range(2):
        if target.exists() and md5sum(target) == FILES[name]:
            return True
        if attempt == 1 and target.exists():
            target.unlink()
        url = f"https://zenodo.org/records/{RECORD}/files/{name}?download=1"
        cmd = ["curl", "-L", "-C", "-", "-A", USER_AGENT, "-o", str(target), url]
        if noproxy:
            cmd[1:1] = ["--noproxy", "*"]
        subprocess.run(cmd, check=False)
    return target.exists() and md5sum(target) == FILES[name]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--only", nargs="*", default=list(FILES))
    parser.add_argument("--noproxy", action="store_true", help="pass --noproxy '*'")
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    failed = []
    for name in args.only:
        ok = fetch(name, args.data, args.noproxy)
        print(f"{name}: {'md5 ok' if ok else 'md5 MISMATCH'}", flush=True)
        if not ok:
            failed.append(name)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
