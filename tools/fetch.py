import argparse
import json
import multiprocessing as mp
import os
import threading
import time
import urllib.request
import zlib

PIECE = 32 << 20
SUB = 4 << 20
HTTP = "https://opendata.cern.ch"
XRD = "root://eospublic.cern.ch:1094/"


def _http_piece(url: str, fd: int, off: int, n: int, counter: "mp.sharedctypes.Synchronized[int]") -> None:
    req = urllib.request.Request(url, headers={"Range": f"bytes={off}-{off + n - 1}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        if r.status != 206:
            raise OSError(f"HTTP {r.status} for range at {off}")
        pos = off
        while pos < off + n:
            buf = r.read(min(SUB, off + n - pos))
            if not buf:
                raise OSError(f"short read at {pos}")
            os.pwrite(fd, buf, pos)
            pos += len(buf)
            with counter.get_lock():
                counter.value += len(buf)


def _xrd_worker(url: str, out: str, size: int, q: "mp.Queue[int | None]", done: "mp.Queue[int]",
                counter: "mp.sharedctypes.Synchronized[int]") -> None:
    from XRootD import client

    fd = os.open(out, os.O_WRONLY)
    f = client.File()
    st, _ = f.open(url, timeout=120)
    if not st.ok:
        raise OSError(f"xrootd open failed: {st.message}")
    while (i := q.get()) is not None:
        off, n = i * PIECE, min(PIECE, size - i * PIECE)
        try:
            pos = off
            while pos < off + n:
                st, buf = f.read(pos, min(SUB, off + n - pos), timeout=120)
                if not st.ok or not buf:
                    raise OSError(f"xrootd read failed at {pos}: {st.message}")
                os.pwrite(fd, buf, pos)
                pos += len(buf)
                with counter.get_lock():
                    counter.value += len(buf)
            done.put(i)
        except OSError as e:
            print(f"xrd retry piece {i}: {e}", flush=True)
            q.put(i)
            f.close()
            time.sleep(2)
            f = client.File()
            f.open(url, timeout=120)


def _http_worker(url: str, out: str, size: int, q: "mp.Queue[int | None]", done: "mp.Queue[int]",
                 counter: "mp.sharedctypes.Synchronized[int]") -> None:
    fd = os.open(out, os.O_WRONLY)
    while (i := q.get()) is not None:
        off, n = i * PIECE, min(PIECE, size - i * PIECE)
        try:
            _http_piece(url, fd, off, n, counter)
            done.put(i)
        except OSError as e:
            print(f"http retry piece {i}: {e}", flush=True)
            q.put(i)
            time.sleep(2)


def _adler32(path: str) -> str:
    a = 1
    with open(path, "rb") as f:
        while buf := f.read(64 << 20):
            a = zlib.adler32(buf, a)
    return f"{a:08x}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("size", type=int)
    ap.add_argument("adler32")
    ap.add_argument("--path", required=True, help="/eos/opendata/... path")
    # Default to xrootd only because 32 xrootd processes read 184 MB/s against 9.7 MB/s for 64 HTTPS threads on a Colab VM.
    ap.add_argument("--http", type=int, default=0)
    ap.add_argument("--xrd", type=int, default=48)
    ap.add_argument("--seconds", type=float, default=0)
    a = ap.parse_args()

    with open(a.out, "wb") as f:
        f.truncate(a.size)
    npieces = (a.size + PIECE - 1) // PIECE
    q: mp.Queue = mp.Queue()
    done: mp.Queue = mp.Queue()
    for i in range(npieces):
        q.put(i)
    counter = mp.Value("q", 0)
    procs = [mp.Process(target=_xrd_worker, args=(XRD + a.path, a.out, a.size, q, done, counter), daemon=True)
             for _ in range(a.xrd)]
    threads = [threading.Thread(target=_http_worker, args=(HTTP + a.path, a.out, a.size, q, done, counter), daemon=True)
               for _ in range(a.http)]
    for w in procs + threads:
        w.start()

    t0 = last_t = time.time()
    last_b, ndone = 0, 0
    while ndone < npieces:
        time.sleep(10)
        while not done.empty():
            done.get()
            ndone += 1
        t, b = time.time(), counter.value
        print(f"{t - t0:7.0f}s {b / 1e9:7.2f} GB  now {(b - last_b) / (t - last_t) / 1e6:6.1f} MB/s"
              f"  avg {b / (t - t0) / 1e6:6.1f} MB/s  pieces {ndone}/{npieces}", flush=True)
        last_t, last_b = t, b
        if a.seconds and t - t0 >= a.seconds:
            print(json.dumps({"mode": "rate", "http": a.http, "xrd": a.xrd, "seconds": round(t - t0),
                              "bytes": b, "MB_per_s": round(b / (t - t0) / 1e6, 2)}), flush=True)
            for p in procs:
                p.terminate()
            os._exit(0)
    for _ in procs + threads:
        q.put(None)
    for p in procs:
        p.join()
    wall = time.time() - t0
    t1 = time.time()
    got = _adler32(a.out)
    print(json.dumps({"mode": "full", "file": a.out, "bytes": a.size, "seconds": round(wall), "http": a.http,
                      "xrd": a.xrd, "MB_per_s": round(a.size / wall / 1e6, 2), "adler32": got,
                      "expected": a.adler32, "ok": got == a.adler32, "adler_seconds": round(time.time() - t1)}),
          flush=True)


if __name__ == "__main__":
    main()
