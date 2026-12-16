"""Extract the per-window scores of the stored runs.

    python article_results/unpack_scores.py            # extract every scores.zip next to its runs.jsonl
    python article_results/unpack_scores.py --check    # only verify the archives against SHA256SUMS

The scores of every job are kept as one archive, article_results/runs/<group>/<job>/scores.zip, because the 4,262
score files (120 MB) are too many to store one by one. The analysis scripts read the extracted folder
article_results/runs/<group>/<job>/scores/, which Git ignores. Extraction is safe to repeat.
"""
import hashlib
import sys
import zipfile
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "runs"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(check_only=False):
    sums = {}
    sums_file = RUNS / "SHA256SUMS"
    if sums_file.exists():
        for line in sums_file.read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            sums[name.strip()] = digest
    archives = sorted(RUNS.glob("*/*/scores.zip"))
    if not archives:
        sys.exit(f"no scores.zip found under {RUNS}")
    n_files = 0
    for z in archives:
        rel = z.relative_to(RUNS).as_posix()
        if rel in sums and sha256(z) != sums[rel]:
            sys.exit(f"checksum mismatch: {rel} (download the file again)")
        with zipfile.ZipFile(z) as a:
            bad = a.testzip()
            if bad is not None:
                sys.exit(f"corrupt member {bad} in {rel}")
            n_files += len(a.namelist())
            if not check_only:
                a.extractall(z.parent / "scores")
    verb = "verified" if check_only else "extracted"
    print(f"{verb} {len(archives)} archives, {n_files} score files")


if __name__ == "__main__":
    main(check_only="--check" in sys.argv[1:])
