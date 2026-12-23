# -*- coding: utf-8 -*-
"""多线程 Range 并行下载（可断点续跑）。用于 London LCL 等大文件。
用法: python download_parallel.py <url> <out_path> [connections=16] [chunk_mb=4]
"""
import json
import os
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) ajse-data-downloader"


def head_info(url):
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        size = r.headers.get("Content-Length")
        ranges = r.headers.get("Accept-Ranges")
        return (int(size) if size else None), ranges


def range_info(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        cr = r.headers.get("Content-Range")
        if cr and "/" in cr:
            return int(cr.split("/")[-1])
    return None


def fetch_chunk(url, start, end, tries=6):
    last = None
    for t in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if len(data) == (end - start + 1):
                return data
            last = RuntimeError(f"short read {len(data)} != {end - start + 1}")
        except Exception as ex:
            last = ex
        time.sleep(2 * (t + 1))
    raise last


def main():
    url, out = sys.argv[1], sys.argv[2]
    conns = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    chunk_mb = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    os.makedirs(os.path.dirname(out), exist_ok=True)

    size, ranges = head_info(url)
    if size is None:
        size = range_info(url)
    if size is None:
        print("FATAL: cannot determine total size", flush=True)
        sys.exit(2)
    chunk = chunk_mb * 1024 * 1024
    n = (size + chunk - 1) // chunk
    part = out + ".part"
    state_path = out + ".state.json"

    done = set()
    if os.path.exists(state_path) and os.path.exists(part):
        try:
            done = set(json.load(open(state_path, encoding="utf-8")).get("done", []))
        except Exception:
            done = set()
    if os.path.exists(part) and os.path.getsize(part) != size:
        # 大小不符则重建（已完成的 chunk 会重下，保守处理）
        print("part size mismatch, restarting part file", flush=True)
        done = set()
    with open(part, "ab"):
        pass
    os.truncate(part, size)

    print(f"size={size} bytes ({size/1048576:.1f} MB), chunks={n}, done={len(done)}, conns={conns}", flush=True)
    lock = threading.Lock()
    t0 = time.time()
    finished = [len(done)]

    def work(i):
        s = i * chunk
        e = min(size, (i + 1) * chunk) - 1
        data = fetch_chunk(url, s, e)
        with lock:
            with open(part, "r+b") as f:
                f.seek(s)
                f.write(data)
            done.add(i)
            finished[0] += 1
            if finished[0] % 10 == 0 or finished[0] == n:
                el = time.time() - t0
                got = finished[0] * chunk / 1048576
                print(f"progress {finished[0]}/{n} chunks (~{min(got, size/1048576):.0f} MB) in {el:.0f}s", flush=True)
            if finished[0] % 8 == 0:
                tmp = state_path + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump({"done": sorted(done)}, f)
                os.replace(tmp, state_path)

    todo = [i for i in range(n) if i not in done]
    failed = []
    with ThreadPoolExecutor(max_workers=conns) as ex:
        futs = {ex.submit(work, i): i for i in todo}
        for f in as_completed(futs):
            try:
                f.result()
            except Exception as ex:
                failed.append(futs[f])
                print("chunk failed:", futs[f], ex, flush=True)

    if failed:
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump({"done": sorted(done)}, f)
        print(f"FAILED chunks: {failed}; rerun to resume", flush=True)
        sys.exit(1)

    with open(state_path, "w", encoding="utf-8") as f:
        json.dump({"done": sorted(done)}, f)
    assert os.path.getsize(part) == size
    os.replace(part, out)
    try:
        os.remove(state_path)
    except OSError:
        pass
    print(f"DONE {out} ({size/1048576:.1f} MB) in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
