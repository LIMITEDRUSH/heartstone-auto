"""Decode the December 5 local XML delivery into a private, content-addressed cache."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from lxml import etree

from read_firestone_season15 import HOME_DATA, read_game


LOCAL = HOME_DATA / "firestone-dec05"
CACHE = LOCAL / "decoded"


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_once(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing receipt differs: {path.name}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        stream.write(data)
    try:
        temp.rename(path)
    except FileExistsError:
        if path.read_bytes() != data:
            raise ValueError("Concurrent cache writer produced different bytes")
    finally:
        temp.unlink(missing_ok=True)


def decode(path):
    digest = file_sha(path)
    target = CACHE / f"{digest}.json"
    decoder_sha = file_sha(Path(__file__).with_name("read_firestone_season15.py"))
    if target.is_file():
        record = json.loads(target.read_bytes())
        if record["xml_sha256"] != digest or record["decoder_sha256"] != decoder_sha:
            raise ValueError("Stale cached decoder or source")
    else:
        record = dict(xml_sha256=digest, decoder_sha256=decoder_sha)
        try:
            game = read_game(path)
        except (ValueError, etree.XMLSyntaxError) as exc:
            # Do not retain raw XML, filenames, player strings, or parser input excerpts.
            why = str(exc)
            record["reason"] = why if why.isidentifier() and why.isascii() else type(exc).__name__
        else:
            if game["payload_sha256"] != digest:
                raise ValueError("Source changed during decoding")
            record["game"] = game
        write_once(target, json.dumps(record, separators=(",", ":"), allow_nan=False).encode())
    return dict(xml_sha256=digest, bytes=path.stat().st_size, decoded_sha256=file_sha(target),
                status="decoded" if "game" in record else record["reason"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    paths = sorted(args.folder.rglob("*.xml"))
    if not paths:
        raise ValueError("No XML documents")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = sorted(pool.map(decode, paths), key=lambda row: row["xml_sha256"])
    summary = dict(files=len(rows), bytes=sum(r["bytes"] for r in rows), per_file=rows,
                   status_counts=dict(Counter(r["status"] for r in rows)))
    write_once(LOCAL / "decode-index.json", (json.dumps(summary, indent=2) + "\n").encode())
    print(json.dumps({k:v for k,v in summary.items() if k != "per_file"}))


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
