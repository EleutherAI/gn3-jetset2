import json
import queue
import shutil
import subprocess
import sys
import threading
import zlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from tagger.data import Loader

REPO = Path(__file__).resolve().parents[1]
EOS_PREFIX = "root://eospublic.cern.ch:1094/"


@dataclass(frozen=True)
class ShardSpec:
    name: str
    eos_path: str
    size: int
    adler32: str


def index_from_record(record_json: Path, exclude: tuple[str, ...] = ("pp_output_train-full_197.h5",)) -> list[ShardSpec]:
    meta = json.loads(Path(record_json).read_text())["metadata"]
    files = [f for idx in meta["_file_indices"] for f in idx["files"] if "/train/" in f["uri"]]
    specs = [ShardSpec(f["filename"], f["uri"][len(EOS_PREFIX):], int(f["size"]), f["checksum"].split(":", 1)[1])
             for f in files if not f["filename"].endswith(exclude)]
    return sorted(specs, key=lambda s: int(s.name.rsplit("_", 1)[1].split(".")[0]))


def adler32_file(path: Path) -> str:
    a = 1
    with open(path, "rb") as f:
        while buf := f.read(64 << 20):
            a = zlib.adler32(buf, a)
    return f"{a:08x}"


def _check(spec: ShardSpec, dest: Path) -> None:
    got = adler32_file(dest)
    if got != spec.adler32:
        raise OSError(f"{spec.name}: adler32 {got} != {spec.adler32}")


def fetch_xrootd(spec: ShardSpec, dest: Path) -> None:
    subprocess.run([sys.executable, str(REPO / "tools/fetch.py"), str(dest), str(spec.size), spec.adler32, "--path", spec.eos_path],
                   check=True, stdout=subprocess.DEVNULL)
    _check(spec, dest)


def fetch_local(mirror: Path) -> Callable[[ShardSpec, Path], None]:
    def fetch(spec: ShardSpec, dest: Path) -> None:
        shutil.copyfile(Path(mirror) / spec.name, dest)
        _check(spec, dest)
    return fetch


def pack_convert(src: Path, out: Path, seed: int, nproc: int = 12, resample: str = "", extra_vars: str = "", norm_extra: str = "") -> None:
    extra = (["--resample", resample] if resample else []) + (["--extra", extra_vars, "--norm_extra", norm_extra] if extra_vars else [])
    subprocess.run([sys.executable, "-m", "tagger.convert", str(src), str(out), "--permute", "--seed", str(seed), "--nproc", str(nproc), *extra],
                   check=True, stdout=subprocess.DEVNULL, cwd=REPO)


class ShardStream:
    def __init__(self, shards: list[ShardSpec], workdir: Path, fetch: Callable[[ShardSpec, Path], None] = fetch_xrootd,
                 pack: Callable[[Path, Path, int], None] = pack_convert, start: int = 0, ahead: int = 1,
                 delete_consumed: bool = True) -> None:
        self.shards, self.workdir, self.fetch, self.pack = shards, Path(workdir), fetch, pack
        self.start, self.ahead, self.delete_consumed = start, ahead, delete_consumed
        self.events: list[tuple[str, int]] = []  # Record shard events for tests and logs.

    def _prepare(self, i: int) -> Path:
        spec = self.shards[i]
        out = self.workdir / f"packed_{i:03d}"
        if (out / "meta.json").exists():
            return out
        raw = self.workdir / spec.name
        self.fetch(spec, raw)
        self.pack(raw, out, 1000 + i)
        raw.unlink()
        return out

    def __iter__(self) -> Iterator[tuple[int, Path]]:
        self.workdir.mkdir(parents=True, exist_ok=True)
        q: queue.Queue = queue.Queue()
        stop = threading.Event()
        # Cap concurrent slots at ahead + 1 so at most ahead + 1 shards occupy disk at once.
        slots = threading.Semaphore(self.ahead + 1)

        def worker() -> None:
            try:
                for i in range(self.start, len(self.shards)):
                    while not slots.acquire(timeout=1.0):
                        if stop.is_set():
                            return
                    if stop.is_set():
                        return
                    path = self._prepare(i)
                    self.events.append(("ready", i))
                    q.put((i, path))
            except BaseException as e:  # Forward worker exceptions to the queue so the consumer does not block forever.
                q.put(e)
                return
            q.put(None)

        th = threading.Thread(target=worker, daemon=True)
        th.start()
        try:
            while (item := q.get()) is not None:
                if isinstance(item, BaseException):
                    raise RuntimeError("shard preparation failed") from item
                i, path = item
                yield i, path
                self.events.append(("consumed", i))
                if self.delete_consumed:
                    shutil.rmtree(path, ignore_errors=True)
                slots.release()
        finally:
            stop.set()


class StreamLoader:
    def __init__(self, stream: ShardStream, B: int, device: object, R: int = 8, seed: int = 0, prefetch: int = 6,
                 margin: float = 1.05) -> None:
        self.stream, self.B, self.device, self.R, self.seed, self.prefetch, self.margin = stream, B, device, R, seed, prefetch, margin
        self.caps: dict[str, int] | None = None
        self.shard, self.offset, self.start_offset = stream.start, 0, 0

    def __len__(self) -> int:
        return sys.maxsize  # Streams have no fixed epoch length, so the trainer takes the schedule length from --sched_steps.

    def __iter__(self) -> Iterator[dict]:
        first = True
        for i, path in self.stream:
            ld = Loader([path], self.B, self.device, R=self.R, shuffle=True, seed=self.seed + i, prefetch=self.prefetch)
            # Fix padding capacities from the first shard so tensor shapes remain static and torch.compile does not recompile.
            if self.caps is None:
                self.caps = {k: int(v * self.margin) + 1 for k, v in ld.caps.items()}
            over = {k: (v, self.caps[k]) for k, v in ld.caps.items() if v > self.caps[k]}
            if over:
                raise ValueError(f"shard {i} ({path}) needs larger padding capacities (needed, fixed): {over}; raise --stream_cap_margin")
            ld.caps = self.caps
            skip = self.start_offset if first else 0
            ld.start, first = skip, False
            self.shard = i
            for j, b in enumerate(ld, start=skip):
                self.offset = j + 1
                yield b
