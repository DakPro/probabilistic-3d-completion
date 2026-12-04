"""Download only some ShapeNet categories from the Occupancy Networks ShapeNet zip (~73 GB),
using HTTP range requests, so the full zip is never downloaded.

Extracts the same files as upstream scripts/download_shapenet.sh (pointcloud.npz, points.npz, *.lst),
for the chosen categories only, into  <out>/ShapeNet/<category>/<model_id>/...

Idempotent and resumable: every file is written to <name>.part, CRC-checked, then renamed, so a file
that exists with the right size is complete and is skipped on re-runs.

  python download_shapenet_subset.py --list              # sizes only, downloads nothing
  python download_shapenet_subset.py --out data          # -> data/ShapeNet/<cat>/...
"""
import argparse
import os
import shutil
import struct
import sys
import threading
import time
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from remotezip import RemoteZip
from tqdm import tqdm

URL = "https://s3.eu-central-1.amazonaws.com/avg-projects/occupancy_networks/data/dataset_small_v1.1.zip"
CATEGORIES = {"02958343": "car", "03001627": "chair", "04379243": "table"}
DEFAULT_FILES = ("pointcloud.npz", "points.npz")
LOCAL_HEADER = struct.Struct("<4s5H3I2H")  # 30 bytes
EXTRA_PAD = 1024  # local-header extra field is fetched speculatively in the same request

_tls = threading.local()


def session():
    if not hasattr(_tls, "s"):
        _tls.s = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=4)
        _tls.s.mount("https://", adapter)
    return _tls.s


def fetch_range(url, start, end, retries=6):
    """Bytes [start, end] inclusive."""
    for attempt in range(retries):
        try:
            r = session().get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=60)
            if r.status_code != 206:
                raise IOError(f"HTTP {r.status_code} (expected 206 Partial Content)")
            return r.content
        except Exception:  # noqa: BLE001
            if attempt == retries - 1:
                raise
            time.sleep(min(30, 2 ** attempt))


def extract_member(url, info):
    """Download and decompress one zip member using a single range request (two if the extra field is huge)."""
    name_len = len(info.orig_filename.encode("utf-8" if info.flag_bits & 0x800 else "cp437"))
    start = info.header_offset
    want = LOCAL_HEADER.size + name_len + EXTRA_PAD + info.compress_size
    buf = fetch_range(url, start, start + want - 1)
    sig, _, _, method, _, _, _, _, _, n, m = LOCAL_HEADER.unpack(buf[:30])
    if sig != b"PK\x03\x04":
        raise IOError(f"bad local header signature for {info.filename}")
    data_start = 30 + n + m
    if data_start + info.compress_size > len(buf):  # extra field larger than our padding
        buf = fetch_range(url, start, start + data_start + info.compress_size - 1)
    raw = buf[data_start:data_start + info.compress_size]
    if method == 0:
        data = raw
    elif method == 8:
        data = zlib.decompress(raw, -15)
    else:
        raise IOError(f"unsupported compression method {method} for {info.filename}")
    if len(data) != info.file_size or (zlib.crc32(data) & 0xFFFFFFFF) != info.CRC:
        raise IOError(f"size/CRC mismatch for {info.filename}")
    return data


def select(infos, cats, files, splits_only):
    out = []
    for i in infos:
        if i.is_dir():
            continue
        p = i.filename.split("/")
        if len(p) < 3 or p[0] != "ShapeNet" or p[1] not in cats:
            continue
        if len(p) == 3 and p[2].endswith(".lst"):
            out.append(i)
        elif not splits_only and len(p) == 4 and p[3] in files:
            out.append(i)
    return out


def gb(x):
    return f"{x / 1e9:.2f} GB"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=URL)
    ap.add_argument("--out", default="data", help="files go to <out>/ShapeNet/... (default: data)")
    ap.add_argument("--categories", nargs="+", default=list(CATEGORIES), help="synset ids")
    ap.add_argument("--files", nargs="+", default=list(DEFAULT_FILES), help="per-object files to extract")
    ap.add_argument("--list", action="store_true", help="print sizes and exit (downloads nothing)")
    ap.add_argument("--workers", type=int, default=16, help="parallel range requests")
    args = ap.parse_args()

    out_root = os.path.abspath(args.out)
    print(f"Source: {args.url}")
    print(f"Destination: {os.path.join(out_root, 'ShapeNet')}")
    print("Reading zip directory (downloads ~100 MB of metadata)...", flush=True)
    t = time.time()
    with RemoteZip(args.url) as z:
        infos = z.infolist()
    print(f"  {len(infos):,} entries in {time.time() - t:.0f}s")

    todo = select(infos, set(args.categories), set(args.files), splits_only=False)
    if not todo:
        sys.exit("Nothing matched: check --categories / --files.")

    # ---- size table ----
    table = defaultdict(lambda: [0, 0, 0])
    for i in todo:
        p = i.filename.split("/")
        key = (p[1], p[-1] if len(p) == 4 else "*.lst")
        table[key][0] += 1
        table[key][1] += i.file_size
        table[key][2] += i.compress_size
    print(f"\n{'category':<16}{'file':<16}{'count':>8}{'on disk':>12}{'download':>12}")
    for (c, f), (n, size, csize) in sorted(table.items()):
        print(f"{CATEGORIES.get(c, c) + ' ' + c:<16}{f:<16}{n:>8,}{gb(size):>12}{gb(csize):>12}")
    total = sum(i.file_size for i in todo)
    total_c = sum(i.compress_size for i in todo)
    n_obj = len({tuple(i.filename.split("/")[1:3]) for i in todo if i.filename.count("/") == 3})
    print(f"{'TOTAL':<32}{len(todo):>8,}{gb(total):>12}{gb(total_c):>12}   ({n_obj:,} objects)")

    os.makedirs(out_root, exist_ok=True)
    free = shutil.disk_usage(out_root).free
    print(f"Free space at destination: {gb(free)}")

    # ---- what is already there ----
    def dest(i):
        return os.path.join(out_root, *i.filename.split("/"))

    pending = [i for i in todo if not (os.path.isfile(dest(i)) and os.path.getsize(dest(i)) == i.file_size)]
    need = sum(i.file_size for i in pending)
    print(f"Already complete: {len(todo) - len(pending):,} files | to download: {len(pending):,} files ({gb(need)})")
    if args.list:
        return
    if need > free * 0.95:
        sys.exit(f"Not enough free space: need {gb(need)}, have {gb(free)}.")
    if not pending:
        print("Nothing to do.")
        return

    # ---- download ----
    errors = []
    bar = tqdm(total=sum(i.compress_size for i in pending), unit="B", unit_scale=True, desc="download")

    def work(i):
        path = dest(i)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = extract_member(args.url, i)
        tmp = path + ".part"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
        return i

    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(work, i): i for i in pending}
        for fut in as_completed(futs):
            i = futs[fut]
            try:
                fut.result()
            except Exception as e:  # noqa: BLE001
                errors.append((i.filename, repr(e)))
                tqdm.write(f"FAILED {i.filename}: {e}")
            bar.update(i.compress_size)
    bar.close()

    print(f"\nDone: {len(pending) - len(errors):,} downloaded, {len(errors)} failed.")
    if errors:
        print("Re-run the same command to retry the failed files.")
        sys.exit(1)


if __name__ == "__main__":
    main()
