"""Find the minimum VRAM MatcherCuda needs per model on bus_stop and sherlock.

Each attempt runs in its own subprocess (vLLM does not free GPU memory reliably after a
crash) and leaves one JSON per (model, story, limit) in OUTPUTS_DIR, so later runs with
more models add to the same summary.

Run:     uv run scripts/minimum_vram_cuda.py
Summary: uv run scripts/minimum_vram_cuda.py --summary

AI-generated.
"""

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
from rich.table import Table

from rmatch import console  # importing rmatch also loads .env (RBENCH_DIR)
from rmatch.matchers import MatcherCuda
from rmatch.utils import atomic_write_json

OUTPUTS_DIR = Path(__file__).resolve().parents[1] / "outputs" / "minimum_vram_cuda"

# small to large; quantized 31B checkpoints are detected by vLLM from their config
MODELS = [
    "google/gemma-4-E2B-it",
    "google/gemma-4-E4B-it",
    "google/gemma-4-12B-it",
    "google/gemma-4-26B-A4B-it",
    "google/gemma-4-31B-it",
    "RedHatAI/gemma-4-31B-it-FP8-Dynamic",
    "google/gemma-4-31B-it-qat-w4a16-ct",
]

# total VRAM in GiB; up to 47 on one RTX 6000 (48 GB), above that split over two
LIMITS_GB = [12, 16, 24, 32, 47, 64, 94]
MAX_GB_PER_GPU = 47
WINDOW_SIZE = 5

# longest recall (by characters) of each story, relative to RBENCH_DIR
BUS_STOP_STORY = "data/film_medium/bus_stop/story-bus_stop-segmented.csv"
BUS_STOP_RECALL = (
    "data/film_medium/bus_stop/recalls/sub-1003-recall-bus_stop-segmented.csv"
)
BUS_STOP_MAX_MODEL_LEN = 10000
SHERLOCK_STORY = "data/film_long/sherlock/story-sherlock-segmented.csv"
SHERLOCK_RECALL = (
    "data/film_long/sherlock/recalls/sub-NN03-recall-sherlock-segmented.csv"
)
SHERLOCK_MAX_MODEL_LEN = 60000

# log substrings that mean "did not fit": CUDA OOM or vLLM's KV cache startup checks
OOM_PATTERNS = [
    "out of memory",
    "no available memory for the cache blocks",
    "available kv cache memory",
    "increasing `gpu_memory_utilization`",
    "increase `gpu_memory_utilization`",
]


def run_path(model_name: str, story: str, limit_gb: int) -> Path:
    """JSON result path of one attempt; the log sits next to it. AI-generated."""
    return OUTPUTS_DIR / model_name.replace("/", "__") / f"{story}_{limit_gb}gb.json"


def run_match(model_name: str, story: str, limit_gb: int) -> None:
    """Match the longest recall under a VRAM limit and save the result. AI-generated."""
    import torch

    rbench_dir = Path(os.environ["RBENCH_DIR"])
    if story == "bus_stop":
        story_file = rbench_dir / BUS_STOP_STORY
        recall_file = rbench_dir / BUS_STOP_RECALL
        max_model_len = BUS_STOP_MAX_MODEL_LEN
    else:
        story_file = rbench_dir / SHERLOCK_STORY
        recall_file = rbench_dir / SHERLOCK_RECALL
        max_model_len = SHERLOCK_MAX_MODEL_LEN
    story_segments = pd.read_csv(story_file)["story_segment"].tolist()
    recall_segments = pd.read_csv(recall_file)["recall_segment"].tolist()

    # gpu_memory_utilization is a fraction of each GPU's memory
    n_gpus = 1 if limit_gb <= MAX_GB_PER_GPU else 2
    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    gpu_memory_utilization = limit_gb / n_gpus / gpu_gb

    start = time.time()
    matcher = MatcherCuda(
        model_name=model_name,
        window_size=WINDOW_SIZE,
        max_model_len=max_model_len,
        tensor_parallel_size=n_gpus,
        gpu_memory_utilization=gpu_memory_utilization,
    )
    load_seconds = time.time() - start
    matches = matcher.match(
        story_segments=story_segments, recall_segments=recall_segments
    )
    match_seconds = time.time() - start - load_seconds

    import vllm  # pyright: ignore[reportMissingImports]

    result = {
        "status": "fits",
        "model_name": model_name,
        "story": story,
        "limit_gb": limit_gb,
        "n_gpus": n_gpus,
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_gb": gpu_gb,
        "gpu_memory_utilization": gpu_memory_utilization,
        "max_model_len": max_model_len,
        "max_new_tokens": matcher.max_new_tokens,
        "window_size": WINDOW_SIZE,
        "story_file": str(story_file),
        "recall_file": str(recall_file),
        "load_seconds": load_seconds,
        "match_seconds": match_seconds,
        "usage": matcher.get_usage(),
        "vllm_version": vllm.__version__,
        "git_hash": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "matches": matches,
    }
    atomic_write_json(run_path(model_name, story, limit_gb), result, indent=2)


def try_limit(model_name: str, story: str, limit_gb: int) -> str:
    """Run one attempt in a subprocess, or reuse a saved one. AI-generated."""
    path = run_path(model_name, story, limit_gb)
    if path.exists():
        status = json.loads(path.read_text())["status"]
        console.log(f"{model_name} {story} {limit_gb}GB: {status} (saved)")
        return status

    path.parent.mkdir(parents=True, exist_ok=True)
    log_path = path.with_suffix(".log")
    console.log(f"{model_name} {story} {limit_gb}GB: running, log in {log_path}")
    with open(log_path, "w") as log_file:
        returncode = subprocess.run(
            [sys.executable, __file__, "--worker", model_name, story, str(limit_gb)],
            stdout=log_file,
            stderr=subprocess.STDOUT,
        ).returncode
    if returncode == 0:
        console.log(f"{model_name} {story} {limit_gb}GB: fits")
        return "fits"

    # vLLM's engine process logs the real cause, so classify from the whole log
    log = log_path.read_text().lower()
    status = "oom" if any(p in log for p in OOM_PATTERNS) else "error"
    atomic_write_json(
        path,
        {
            "status": status,
            "model_name": model_name,
            "story": story,
            "limit_gb": limit_gb,
            "returncode": returncode,
            "log_path": str(log_path),
            "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        },
        indent=2,
    )
    console.log(f"{model_name} {story} {limit_gb}GB: {status}", style="orange1")
    return status


def find_minimum_vram(model_name: str) -> None:
    """Step up limits on bus_stop, then on sherlock. AI-generated."""
    bus_stop_min_idx = None
    for idx, limit_gb in enumerate(LIMITS_GB):
        status = try_limit(model_name, "bus_stop", limit_gb)
        if status == "error":
            return
        if status == "fits":
            bus_stop_min_idx = idx
            break
    if bus_stop_min_idx is None:
        return

    # sherlock has a longer context, so it needs at least as much as bus_stop
    for limit_gb in LIMITS_GB[bus_stop_min_idx:]:
        status = try_limit(model_name, "sherlock", limit_gb)
        if status != "oom":
            return


def summarize() -> None:
    """Print and save the minimum fitting limit per model and story. AI-generated."""
    runs = [json.loads(p.read_text()) for p in sorted(OUTPUTS_DIR.glob("*/*.json"))]
    df = pd.DataFrame(runs)
    fits = df[df["status"] == "fits"].sort_values("limit_gb")
    summary = fits.groupby(["model_name", "story"], as_index=False).first()
    summary = summary[
        [
            "model_name",
            "story",
            "limit_gb",
            "n_gpus",
            "gpu_memory_utilization",
            "max_model_len",
            "load_seconds",
            "match_seconds",
        ]
    ]
    # models or stories that never fit or errored still show up, with their last status
    tried = df.groupby(["model_name", "story"], as_index=False).agg(
        statuses=("status", lambda s: ",".join(s)), max_tried_gb=("limit_gb", "max")
    )
    summary = tried.merge(summary, on=["model_name", "story"], how="left")
    summary.to_csv(OUTPUTS_DIR / "summary.csv", index=False)

    table = Table(title="Minimum VRAM for MatcherCuda")
    columns = ["model", "story", "min GB", "GPUs", "max_model_len", "match s", "tried"]
    for column in columns:
        table.add_column(column)
    for row in summary.itertuples():
        fits_row = not pd.isna(row.limit_gb)
        table.add_row(
            row.model_name,  # type: ignore
            row.story,  # type: ignore
            f"{row.limit_gb:.0f}" if fits_row else f"> {row.max_tried_gb}",
            f"{row.n_gpus:.0f}" if fits_row else "",
            f"{row.max_model_len:.0f}" if fits_row else "",
            f"{row.match_seconds:.0f}" if fits_row else "",
            row.statuses,  # type: ignore
        )
    console.print(table)
    console.log(f"Saved summary to {OUTPUTS_DIR / 'summary.csv'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--worker",
        nargs=3,
        metavar=("MODEL", "STORY", "LIMIT_GB"),
        help="internal: run a single attempt",
    )
    parser.add_argument("--summary", action="store_true", help="only print the summary")
    parser.add_argument("--models", nargs="+", default=MODELS, help="models to test")
    args = parser.parse_args()

    if args.worker:
        model_name, story, limit_gb = args.worker
        run_match(model_name=model_name, story=story, limit_gb=int(limit_gb))
    else:
        if not args.summary:
            for model_name in args.models:
                find_minimum_vram(model_name)
        summarize()
