import argparse
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO
from zipfile import ZipFile

HANDBOOK = "https://github.com/Fraud-Detection-Handbook/simulated-data-raw.git"
ELLIPTIC = "https://github.com/git-disl/EllipticPlusPlus.git"
HANDBOOK_REV = "6e67dbd0a3bfe0d7ec33abc4bce5f37cd4ff0d6a"
ELLIPTIC_REV = "08fe6aded83afb97bf5a79a71130f542ca783c2e"
ELLIPTIC_FILES = (
    "Transactions Dataset/*.csv,Actors Dataset/wallets_features.csv,Actors Dataset/wallets_classes.csv,"
    "Actors Dataset/AddrTx_edgelist.csv,Actors Dataset/TxAddr_edgelist.csv"
)


def run(*command: str) -> None:
    subprocess.run(command, check=True)


def download(dataset: str, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    if dataset == "ieee":
        output.mkdir(parents=True, exist_ok=True)
        run("kaggle", "competitions", "download", "-c", "ieee-fraud-detection", "-p", str(output))
        return
    repository, revision = (HANDBOOK, HANDBOOK_REV) if dataset == "handbook" else (ELLIPTIC, ELLIPTIC_REV)
    if not (output / ".git").is_dir():
        run("git", "-c", "filter.lfs.smudge=", "-c", "filter.lfs.required=false", "clone", "--no-checkout",
            repository, str(output))
    run("git", "-C", str(output), "-c", "filter.lfs.smudge=", "-c", "filter.lfs.required=false",
        "checkout", "--detach", revision)
    if dataset == "elliptic":
        run("git", "-C", str(output), "lfs", "pull", f"--include={ELLIPTIC_FILES}")


@contextmanager
def csv_source(path: Path, name: str) -> Iterator[BinaryIO]:
    if path.is_file() and path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            matches = [entry for entry in archive.namelist() if Path(entry).name == name]
            if len(matches) != 1:
                raise FileNotFoundError(f"expected a unique {name} in {path}")
            with archive.open(matches[0]) as handle:
                ensure_csv(handle, name)
                yield handle
    else:
        expected = path / name
        matches = [expected] if expected.is_file() else list(path.rglob(name))
        if len(matches) != 1:
            raise FileNotFoundError(f"expected a unique {name} under {path}")
        with matches[0].open("rb") as handle:
            ensure_csv(handle, name)
            yield handle


def ensure_csv(handle: BinaryIO, name: str) -> None:
    header = handle.readline(256)
    handle.seek(0)
    if header.startswith(b"version https://git-lfs"):
        raise ValueError(f"{name} is a Git LFS pointer. Download the CSV contents with fraudshield.ingestion.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download an official benchmark dataset.")
    parser.add_argument("dataset", choices=["ieee", "handbook", "elliptic"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    download(args.dataset, args.output or Path("data/raw") / args.dataset)


if __name__ == "__main__":
    main()
