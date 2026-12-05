"""Prepare a deterministic subset of the authors' MFInstSeg data2.zip."""
import argparse
from collections import Counter
from tempfile import TemporaryDirectory
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


def records(stream):
    # The published 20 GB pretty-printed graph array indents each part by four
    # spaces. Split only between top-level records; individual records are JSON.
    boundary = b"\n    ],\n    ["
    data = stream.read(4 << 20)
    if not data.startswith(b"[\n    ["):
        raise ValueError("Expected the published MFInstSeg graph archive layout")
    rest = data[len(b"[\n    ["):]
    while True:
        parts = rest.split(boundary)
        yield from parts[:-1]
        chunk = stream.read(4 << 20)
        rest = parts[-1]
        if not chunk:
            rest = rest.rstrip()
            if not rest.endswith(b"\n    ]\n]"):
                raise ValueError("Incomplete graph archive")
            yield rest[:-len(b"\n    ]\n]")]
            return
        rest += chunk


def _build(archive, splits, destination, counts, seed):
    selected = {}
    lists = {s: (splits / f"{s}.txt").read_text().split() for s in ("train", "val", "test")}
    frequency = Counter(name for names in lists.values() for name in names)
    for split, count in zip(("train", "val", "test"), counts):
        names = [name for name in lists[split] if frequency[name] == 1]
        names.sort(key=lambda name: hashlib.sha256(f"{seed}/{name}".encode()).digest())
        if not 0 < count <= len(names):
            raise ValueError(f"Invalid sample count for {split}")
        with ZipFile(archive) as source:
            accepted = 0
            for name in names:
                label_id, _ = json.loads(source.read(f"labels/{name}.json"))[0]
                if label_id != name:
                    continue
                selected[name] = split
                accepted += 1
                if accepted == count:
                    break
            if accepted != count:
                raise ValueError(f"Insufficient identified parts in {split}")
    with ZipFile(archive) as source, ZipFile(destination, "x", ZIP_DEFLATED) as target:
        with source.open("aag/graphs.json") as stream:
            for record in records(stream):
                name = record.lstrip().split(b'"', 2)[1].decode("ascii")
                split = selected.pop(name, None)
                if split is None:
                    continue
                identifier, graph = json.loads(b"[" + record + b"]")
                label_id, labels = json.loads(source.read(f"labels/{name}.json"))[0]
                if name != identifier or label_id != name:
                    raise ValueError(f"Part identity mismatch for {name}")
                target.writestr(f"{split}/{name}.json", json.dumps([graph, labels], separators=(",", ":")))
                if not selected:
                    break
        if selected:
            raise ValueError(f"Missing {len(selected)} selected parts")



def prepare(archive, splits, destination, counts, seed):
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=destination.parent) as directory:
        staging = Path(directory) / "subset.zip"
        _build(archive, splits, staging, counts, seed)
        staging.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("split_directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--counts", type=int, nargs=3, default=(4096, 768, 1024))
    parser.add_argument("--seed", type=int, default=20261125)
    args = parser.parse_args()
    prepare(args.archive, args.split_directory, args.output, args.counts, args.seed)
