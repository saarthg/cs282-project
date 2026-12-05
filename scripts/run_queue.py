"""Run shell commands from a job file over GPU slots, in file order, retrying failures.

    python scripts/run_queue.py logs/review_jobs.txt --slots 0,0,1,1,2,2 --log-dir logs/review_q

Each non-empty, non-# line of the job file is one shell command run with CUDA_VISIBLE_DEVICES set
to its slot's GPU (a GPU listed twice runs two jobs at once). A job whose command fails is retried
up to --retries more times (shared GPUs: other users' jobs cause OOMs). Make commands idempotent
(skip finished work) so re-running the queue is safe.
"""

from __future__ import annotations

import argparse
import os
import queue
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("jobs")
    parser.add_argument("--slots", required=True)
    parser.add_argument("--log-dir", required=True)
    parser.add_argument("--retries", type=int, default=2)
    args = parser.parse_args()

    lines = [l.strip() for l in Path(args.jobs).read_text().splitlines()]
    jobs = [l for l in lines if l and not l.startswith("#")]
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    slots: queue.Queue[str] = queue.Queue()
    for s in args.slots.split(","):
        slots.put(s)

    def run(item: tuple[int, str]) -> int:
        i, command = item
        gpu = slots.get()
        try:
            for attempt in range(args.retries + 1):
                with (log_dir / f"job{i:04d}.log").open("a") as log:
                    log.write(f"# gpu {gpu} attempt {attempt} {time.ctime()}\n# {command}\n")
                    log.flush()
                    code = subprocess.call(command, shell=True, executable="/bin/bash", stdout=log,
                                           stderr=subprocess.STDOUT, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu})
                print(f"{time.ctime()} job{i:04d} gpu{gpu} attempt{attempt} exit {code}", flush=True)
                if code == 0:
                    return 0
                time.sleep(30)
            return code
        finally:
            slots.put(gpu)

    with ThreadPoolExecutor(len(args.slots.split(","))) as pool:
        codes = list(pool.map(run, enumerate(jobs)))
    failed = [i for i, c in enumerate(codes) if c]
    print(f"done: {len(jobs) - len(failed)} ok, {len(failed)} failed {failed}", flush=True)


if __name__ == "__main__":
    main()
