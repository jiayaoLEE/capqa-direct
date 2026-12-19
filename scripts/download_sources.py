"""Download the two source files the scene builder reads, and check them against the sha256 the bench sets pin.

    python scripts/download_sources.py            # both files
    python scripts/download_sources.py --check    # only check the files already there

1. data/raw/coconut_pancap.parquet: ConCor-1-Data, Hugging Face dataset UWGZQ/ConCor-1-Data at revision
   7854c217c692d449558c8431e1cbc31c61f386b7, file train/coconut_pancap.parquet (382,210,502 bytes), one HTTP GET of
   https://huggingface.co/datasets/UWGZQ/ConCor-1-Data/resolve/7854c217c692d449558c8431e1cbc31c61f386b7/train/coconut_pancap.parquet
2. data/raw/panoptic_train2017.json: the member annotations/panoptic_train2017.json (164,622,075 bytes) of the COCO
   archive http://images.cocodataset.org/annotations/panoptic_annotations_trainval2017.zip, extracted alone over HTTP
   range requests (the archive itself is not downloaded; the member's CRC32 is checked). Only its category list is
   read (the isthing flag of each category).

The COCO train2017 images are fetched later, one by one, by the scene build (http://images.cocodataset.org/train2017/).
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from capqa.scenes.pancap import PANOPTIC_MEMBER, PANOPTIC_ZIP_URL, PARQUET_URL  # noqa: E402

SHA256 = {"data/raw/coconut_pancap.parquet": "2afaaee4376ab2994b471ef8c2a8a2b0ba66e41f0731f3578429d7984bda883a",
          "data/raw/panoptic_train2017.json": "560a90a275c65b089d4944fbd8d44d04c57d2e36bf7f66597f367cc4a42bfbbb"}
CHUNK = 16 * 1024 * 1024


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _open(req: urllib.request.Request, retries: int = 40):
    for attempt in range(retries):
        try:
            return urllib.request.urlopen(req, timeout=120)  # noqa: S310 (fixed official hosts)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504):
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(min(2 + attempt, 15))
    raise RuntimeError(f"giving up on {req.full_url} after {retries} attempts")


def http_get(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    with _open(urllib.request.Request(url)) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    tmp.replace(dest)


def _range(url: str, start: int, end: int) -> bytes:
    for attempt in range(5):
        try:
            r = _open(urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"}))
            data = r.read()
        except (TimeoutError, ConnectionError, OSError):  # read timeouts / resets mid-body: retry
            time.sleep(2 + attempt)
            continue
        if r.status == 206 and len(data) == end - start + 1:
            return data
    raise RuntimeError(f"bad range response for {start}-{end}")


def zip_member(url: str, member: str):
    """-> (method, crc32, compressed, uncompressed, local header offset) of one member, from the central directory
    (zip64 supported)."""
    size = int(_open(urllib.request.Request(url, method="HEAD")).headers["Content-Length"])
    tail = _range(url, max(0, size - 65558), size - 1)
    i = tail.rfind(b"PK\x05\x06")
    n, cd_size, cd_off = struct.unpack("<HII", tail[i + 10:i + 20])
    j = tail.rfind(b"PK\x06\x06")
    if j != -1:
        n, cd_size, cd_off = struct.unpack("<QQQ", tail[j + 32:j + 56])
    cd = _range(url, cd_off, cd_off + cd_size - 1)
    p = 0
    while p < len(cd) and cd[p:p + 4] == b"PK\x01\x02":
        method, = struct.unpack("<H", cd[p + 10:p + 12])
        crc, csize, usize = struct.unpack("<III", cd[p + 16:p + 28])
        nl, el, cl = struct.unpack("<HHH", cd[p + 28:p + 34])
        lho, = struct.unpack("<I", cd[p + 42:p + 46])
        name = cd[p + 46:p + 46 + nl].decode()
        extra = cd[p + 46 + nl:p + 46 + nl + el]
        k = 0
        while k + 4 <= len(extra):
            hid, hl = struct.unpack("<HH", extra[k:k + 4])
            if hid == 1:
                vals = list(struct.unpack("<" + "Q" * (hl // 8), extra[k + 4:k + 4 + hl]))
                if usize == 0xFFFFFFFF:
                    usize = vals.pop(0)
                if csize == 0xFFFFFFFF:
                    csize = vals.pop(0)
                if lho == 0xFFFFFFFF:
                    lho = vals.pop(0)
            k += 4 + hl
        if name == member:
            return method, crc, csize, usize, lho
        p += 46 + nl + el + cl
    raise SystemExit(f"member not found: {member}")


def extract(url: str, member: str, out_path: Path) -> None:
    """Stream one member (stored or deflated) to out_path; its CRC32 and size must match the central directory."""
    method, crc32, csize, usize, lho = zip_member(url, member)
    if method not in (0, 8):
        raise SystemExit(f"unsupported compression method {method}")
    h = _range(url, lho, lho + 29)
    nl, el = struct.unpack("<HH", h[26:30])
    start = lho + 30 + nl + el
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".part")
    dec = zlib.decompressobj(-15) if method == 8 else None
    crc, written = 0, 0
    with open(tmp, "wb") as f:
        for off in range(0, csize, CHUNK):
            raw = _range(url, start + off, start + min(off + CHUNK, csize) - 1)
            data = dec.decompress(raw) if dec else raw
            f.write(data)
            crc, written = zlib.crc32(data, crc), written + len(data)
            print(f"\r{member}: {min(off + CHUNK, csize) / csize:6.1%}", end="", file=sys.stderr)
        if dec:
            tail = dec.flush()
            f.write(tail)
            crc, written = zlib.crc32(tail, crc), written + len(tail)
    print(file=sys.stderr)
    if (crc & 0xFFFFFFFF) != crc32 or written != usize:
        raise SystemExit(f"integrity check failed for {member} (crc/size mismatch); partial file kept at {tmp}")
    tmp.replace(out_path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only check the files already there")
    a = ap.parse_args(argv)
    root = Path.cwd()
    jobs = {"data/raw/coconut_pancap.parquet": lambda p: http_get(PARQUET_URL, p),
            "data/raw/panoptic_train2017.json": lambda p: extract(PANOPTIC_ZIP_URL, PANOPTIC_MEMBER, p)}
    bad = 0
    for rel, fetch in jobs.items():
        p = root / rel
        if not p.exists() and not a.check:
            print(f"downloading {rel}", file=sys.stderr)
            fetch(p)
        got = sha256_file(p) if p.exists() else None
        ok = got == SHA256[rel]
        bad += not ok
        print(f"{rel}: {'ok' if ok else 'MISSING' if got is None else 'SHA256 DIFFERS ' + got}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
