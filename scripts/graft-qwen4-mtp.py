#!/usr/bin/env python3
"""Update Qwen4-35B-A3B MTP weights in place from unsloth/Qwen4-35B-A3B-GGUF.

Zero-dependency Python 3 implementation of Unsloth's MTP/graft_mtp.py, plus
SHA-256 verified updates for standalone MTP/mtp-Qwen4-35B-A3B-*.gguf files.

For shard-1 GGUF files, only the blk.40.* MTP byte range is downloaded. Nothing
is written unless the existing file matches the pre-update release SHA-256, the
GGUF header matches Hugging Face byte-for-byte, and the resulting file matches
the current Hugging Face SHA-256 byte-for-byte.

Usage:
  python3 scripts/graft-qwen4-mtp.py [--check] FILE.gguf [FILE.gguf ...]
"""

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
import tempfile
import urllib.parse
import urllib.request

REPO = "unsloth/Qwen4-35B-A3B-GGUF"
OLD_REV = "85a51187d937d87d799be9a10fa30732ee31432c"
CHUNK = 64 << 20
HF_API = "https://huggingface.co/api/models"
HF_RESOLVE = "https://huggingface.co"
FIX = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def hf_headers(extra=None):
    hdr = {"User-Agent": "chinook-graft-qwen4-mtp/1.0"}
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        hdr["Authorization"] = f"Bearer {tok}"
    if extra:
        hdr.update(extra)
    return hdr


def hf_json(url, data=None):
    body = json.dumps(data).encode("utf-8") if data is not None else None
    hdr = hf_headers({"Content-Type": "application/json"} if body is not None else None)
    req = urllib.request.Request(url, data=body, headers=hdr)
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def list_repo_files():
    info = hf_json(f"{HF_API}/{REPO}")
    return [s["rfilename"] for s in info.get("siblings", [])]


def get_lfs_sha256(repo_path, rev):
    res = hf_json(
        f"{HF_API}/{REPO}/paths-info/{rev}",
        data={"paths": [repo_path], "expand": True},
    )
    if not res:
        return None
    lfs = res[0].get("lfs")
    return lfs.get("oid") if lfs else None


def fetch_range(repo_path, start, end, out_fh):
    quoted = urllib.parse.quote(repo_path, safe="/")
    url = f"{HF_RESOLVE}/{REPO}/resolve/main/{quoted}"
    extra = {}
    if start is not None and end is not None:
        extra["Range"] = f"bytes={start}-{end - 1}"
    req = urllib.request.Request(url, headers=hf_headers(extra))
    with urllib.request.urlopen(req, timeout=300) as r:
        while True:
            buf = r.read(CHUNK)
            if not buf:
                break
            out_fh.write(buf)


def parse_gguf_mtp_range(buf):
    def skip(p, t):
        if t in FIX:
            return p + FIX[t]
        if t == 8:
            return p + 8 + struct.unpack_from("<Q", buf, p)[0]
        et, n = struct.unpack_from("<IQ", buf, p)
        p += 12
        if et in FIX:
            return p + n * FIX[et]
        for _ in range(n):
            p = skip(p, et)
        return p

    if buf[:4] != b"GGUF":
        raise ValueError("not a GGUF file")
    _, nt, nkv = struct.unpack_from("<IQQ", buf, 4)
    p, align, offs = 24, 32, []
    for _ in range(nkv):
        kl = struct.unpack_from("<Q", buf, p)[0]
        key = buf[p + 8 : p + 8 + kl]
        t = struct.unpack_from("<I", buf, p + 8 + kl)[0]
        p += 12 + kl
        if key == b"general.alignment":
            align = struct.unpack_from("<I", buf, p)[0]
        p = skip(p, t)
    for _ in range(nt):
        nl = struct.unpack_from("<Q", buf, p)[0]
        name = buf[p + 8 : p + 8 + nl]
        p += 8 + nl
        nd = struct.unpack_from("<I", buf, p)[0]
        p += 8 + 8 * nd
        offs.append((struct.unpack_from("<Q", buf, p)[0], name.startswith(b"blk.40.")))
        p += 8
    offs.sort()
    mtp = [i for i, (_, is_mtp) in enumerate(offs) if is_mtp]
    if not mtp:
        raise ValueError("no blk.40.* MTP tensors found in GGUF header")
    data = p + (-p) % align
    lo = data + offs[mtp[0]][0]
    hi = data + offs[mtp[-1] + 1][0] if mtp[-1] + 1 < len(offs) else None
    return p, lo, hi


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(CHUNK)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def update_standalone_mtp(local_path, repo_path, new_sha, check_only):
    cur_sha = sha256_file(local_path)
    if cur_sha == new_sha:
        print(f"{repo_path}: already up to date ({new_sha})")
        return
    if check_only:
        print(f"{repo_path}: update available (local {cur_sha[:12]} -> remote {new_sha[:12]})")
        return
    parent = os.path.dirname(local_path) or "."
    fd, tmp_path = tempfile.mkstemp(prefix=".mtp-update-", dir=parent)
    try:
        with os.fdopen(fd, "wb") as tf:
            fetch_range(repo_path, None, None, tf)
            tf.flush()
            os.fsync(tf.fileno())
        dl_sha = sha256_file(tmp_path)
        if dl_sha != new_sha:
            raise SystemExit(
                f"{repo_path}: downloaded sha256 mismatch ({dl_sha} != {new_sha}), file not modified"
            )
        st = os.stat(local_path)
        os.chmod(tmp_path, st.st_mode)
        os.replace(tmp_path, local_path)
        print(f"{repo_path}: standalone MTP updated ({os.path.getsize(local_path) / 1e9:.2f} GB), sha256 {new_sha}")
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def graft_shard(local_path, repo_path, old_sha, new_sha, check_only):
    if old_sha == new_sha:
        print(f"{repo_path}: no MTP update published for this file yet")
        return
    size = os.path.getsize(local_path)
    with open(local_path, "rb") as fh:
        head = fh.read(CHUNK)
    hend, lo, hi = parse_gguf_mtp_range(head)
    hi = hi or size

    if check_only:
        cur_sha = sha256_file(local_path)
        if cur_sha == new_sha:
            print(f"{repo_path}: already up to date ({new_sha})")
        elif cur_sha == old_sha:
            print(
                f"{repo_path}: ready to graft ({(hi - lo) / 1e9:.2f} GB blk.40 range, "
                f"{old_sha[:12]} -> {new_sha[:12]})"
            )
        else:
            print(f"{repo_path}: local sha256 {cur_sha[:12]} matches neither old nor new release")
        return

    with tempfile.TemporaryFile(dir=os.path.dirname(local_path) or ".") as t:
        fetch_range(repo_path, 0, hend, t)
        t.seek(0)
        if t.read() != head[:hend]:
            raise SystemExit(f"{repo_path}: header differs from Hugging Face, re-download this file")
        t.seek(0)
        t.truncate()
        fetch_range(repo_path, lo, hi, t)
        t.seek(0)

        ho, hn, hm = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
        with open(local_path, "rb") as fh:
            for a, b, is_mtp in ((0, lo, False), (lo, hi, True), (hi, size, False)):
                while a < b:
                    c = fh.read(min(CHUNK, b - a))
                    ho.update(c)
                    d = t.read(len(c)) if is_mtp else c
                    hn.update(d)
                    a += len(c)
                    if is_mtp:
                        hm.update(d)

        if ho.hexdigest() == new_sha:
            print(f"{repo_path}: already up to date ({new_sha})")
            return
        if ho.hexdigest() != old_sha or hn.hexdigest() != new_sha:
            raise SystemExit(
                f"{repo_path}: sha256 check failed (local={ho.hexdigest()[:12]}, "
                f"expected_old={old_sha[:12]}, grafted={hn.hexdigest()[:12]}, expected_new={new_sha[:12]}), "
                "file not modified"
            )

        t.seek(0)
        with open(local_path, "r+b") as fh:
            fh.seek(lo)
            shutil.copyfileobj(t, fh, CHUNK)
            fh.flush()
            os.fsync(fh.fileno())

    with open(local_path, "rb") as fh:
        fh.seek(lo)
        h = hashlib.sha256()
        while fh.tell() < hi:
            h.update(fh.read(min(CHUNK, hi - fh.tell())))
    if h.digest() != hm.digest():
        raise SystemExit(f"{repo_path}: read-back check failed")
    print(f"{repo_path}: MTP updated ({(hi - lo) / 1e9:.2f} GB written), sha256 {new_sha}")


def main():
    ap = argparse.ArgumentParser(
        description="Graft Dec-7 official Qwen4-35B-A3B MTP weights into downloaded Unsloth GGUF files."
    )
    ap.add_argument("--check", action="store_true", help="Verify local SHA-256 and report status without writing.")
    ap.add_argument("files", nargs="+", help="Local shard-1 or standalone mtp-*.gguf files.")
    args = ap.parse_args()

    repo_files = list_repo_files()
    for raw_path in args.files:
        local_path = os.path.realpath(raw_path)
        if not os.path.isfile(local_path):
            raise SystemExit(f"{raw_path}: file not found")
        base = os.path.basename(local_path)
        matches = [x for x in repo_files if os.path.basename(x) == base]
        if not matches:
            raise SystemExit(f"{base}: not found in {REPO}")
        repo_path = matches[0]
        new_sha = get_lfs_sha256(repo_path, "main")
        if not new_sha:
            raise SystemExit(f"{repo_path}: could not resolve LFS sha256 on main")

        if base.startswith("mtp-"):
            update_standalone_mtp(local_path, repo_path, new_sha, args.check)
        else:
            old_sha = get_lfs_sha256(repo_path, OLD_REV)
            if not old_sha:
                raise SystemExit(f"{repo_path}: could not resolve LFS sha256 at {OLD_REV}")
            graft_shard(local_path, repo_path, old_sha, new_sha, args.check)


if __name__ == "__main__":
    main()
