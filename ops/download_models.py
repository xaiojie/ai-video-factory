#!/usr/bin/env python3
"""16-connection ModelScope downloader reading configs/model_manifest.yaml by hardware profile."""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import time
import urllib.request
from pathlib import Path

import yaml

HEADERS = {"User-Agent": "Mozilla/5.0"}


def resolve_info(url: str) -> tuple[str, int]:
    req = urllib.request.Request(url, headers={**HEADERS, "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        final_url = resp.geturl()
        cr = resp.headers.get("Content-Range", "")
        size = int(cr.split("/")[-1]) if "/" in cr else int(resp.headers.get("Content-Length", "0"))
        return final_url, size


def download_file(repo: str, remote_path: str, dest: Path, workers: int = 16) -> None:
    url = f"https://www.modelscope.cn/models/{repo}/resolve/master/{remote_path}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    final_url, total = resolve_info(url)
    if dest.exists() and dest.stat().st_size == total and total > 0:
        print(f"[SKIP] {dest.name} (already complete)")
        return

    if total < 2 * 1024 * 1024:
        with urllib.request.urlopen(urllib.request.Request(final_url, headers=HEADERS), timeout=30) as r:
            dest.write_bytes(r.read())
        print(f"[DONE] {dest.name} ({total} B)")
        return

    tmp = Path(str(dest) + ".part")
    fd = os.open(tmp, os.O_CREAT | os.O_RDWR, 0o644)
    os.ftruncate(fd, total)
    chunk_size = 16 * 1024 * 1024
    ranges = [(off, min(off + chunk_size - 1, total - 1)) for off in range(0, total, chunk_size)]
    t0 = time.time()

    def fetch(off: int, end: int) -> None:
        for att in range(6):
            try:
                u = final_url if att < 2 else resolve_info(url)[0]
                with urllib.request.urlopen(urllib.request.Request(u, headers={**HEADERS, "Range": f"bytes={off}-{end}"}), timeout=30) as r:
                    pos = off
                    while True:
                        buf = r.read(262144)
                        if not buf:
                            break
                        os.pwrite(fd, buf, pos)
                        pos += len(buf)
                if pos - off == end - off + 1:
                    return
                raise IOError("short read")
            except Exception:
                if att == 5:
                    raise
                time.sleep(1.5 * (att + 1))

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for fut in [ex.submit(fetch, a, b) for a, b in ranges]:
                fut.result()
    finally:
        os.close(fd)

    tmp.replace(dest)
    dt = max(time.time() - t0, 0.01)
    print(f"[DONE] {dest.name}: {total/1073741824:.2f} GB in {dt:.1f}s ({total/dt/1048576:.1f} MB/s)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["a100", "5090d"], required=True)
    parser.add_argument("--models-root", required=True, help="Path to ComfyUI/models directory")
    parser.add_argument("--manifest", default="configs/model_manifest.yaml")
    args = parser.parse_args()

    manifest = yaml.safe_load(Path(args.manifest).read_text(encoding="utf-8"))
    prof = manifest["profiles"][args.profile]
    artifacts = manifest["artifacts"]
    root = Path(args.models_root)
    print(f"Syncing profile '{args.profile}': {prof['description']}")

    for key in prof["models"]:
        spec = artifacts[key]
        if "files" in spec:
            for f in spec["files"]:
                download_file(spec["repo"], f["remote_path"], root / f["local_rel"])
        else:
            download_file(spec["repo"], spec["remote_path"], root / spec["local_rel"])


if __name__ == "__main__":
    main()
