import os
import shlex
import subprocess
import sys

import modal

GPU = os.environ.get("GPU", "A10G")   # README: ~13 GB peak at 8x512 tokens
PROJECT = "/root/project"

app = modal.App("implant")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_pyproject("pyproject.toml")
    .pip_install("transformers>=5.20", "bitsandbytes", "flash-linear-attention",
                 "hf_transfer", "huggingface_hub")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/cache/hf", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(  # keep last; data/ and runs/ live on volumes, not in the image
        ".", remote_path=PROJECT,
        ignore=["data", "runs", ".git", ".venv", ".venv-teacher", "__pycache__", "*.pyc"],
    )
)

data_vol = modal.Volume.from_name("implant-data", create_if_missing=True)
runs_vol = modal.Volume.from_name("implant-runs", create_if_missing=True)
cache_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)
VOLS = {f"{PROJECT}/data": data_vol, f"{PROJECT}/runs": runs_vol, "/cache": cache_vol}


def _py(*args):
    cmd = [sys.executable, *args]
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=PROJECT)


@app.function(image=image, volumes=VOLS, timeout=3600)
def fetch_data():
    """One-time: pull the HF dataset into the data volume and show its layout."""
    from huggingface_hub import snapshot_download

    snapshot_download("saarthg/cs282", repo_type="dataset", local_dir=PROJECT,
                      allow_patterns=["data/**"])
    data_vol.commit()
    for root, _dirs, files in os.walk(f"{PROJECT}/data"):
        if root.count("/") - PROJECT.count("/") <= 3:
            print(root, sorted(files)[:6], flush=True)


@app.function(image=image, gpu=GPU, volumes=VOLS, timeout=60 * 60 * 6)
def run_cell(method: str, fact: str, budget: str, seed: int, extra: list[str]):
    """One grid cell: train (skipped if done) + evaluate all variants (skipped if done)."""
    os.chdir(PROJECT)
    run_dir = f"runs/{method}/fact{fact}/n{budget}/seed{seed}"
    if not os.path.exists(f"{run_dir}/summary.json"):
        _py("-m", "implant.train", f"method={method}", f"facts=[{fact}]",
            f"budget={budget}", f"seed={seed}", *extra)
        runs_vol.commit()
    needed = ["eval_nf4.json"] + (["eval_nf4_merged.json"] if method == "lora" else [])
    if not all(os.path.exists(f"{run_dir}/{f}") for f in needed):
        _py("-m", "implant.evaluate", "--run", run_dir)
        runs_vol.commit()
    return run_dir


@app.function(image=image, gpu=GPU, volumes=VOLS, timeout=60 * 60 * 6)
def run_module(module: str, args: list[str]):
    _py("-m", module, *args)
    runs_vol.commit()


@app.function(image=image, volumes=VOLS, timeout=3600)
def run_cpu(module: str, args: list[str]):
    _py("-m", module, *args)
    runs_vol.commit()


@app.local_entrypoint()
def data():
    fetch_data.remote()


@app.local_entrypoint()
def baseline(args: str = ""):
    run_module.remote("implant.evaluate", ["--baseline", *shlex.split(args)])


@app.local_entrypoint()
def cell(method: str, fact: str, budget: str = "1000", seed: int = 0, extra: str = ""):
    print(run_cell.remote(method, fact, budget, seed, shlex.split(extra)))


@app.local_entrypoint()
def sweep(methods: str = "lora", facts: str = "", budgets: str = "1000",
          seeds: str = "0", extra: str = ""):
    ex = shlex.split(extra)
    cells = [(m, f, b, int(s), ex)
             for m in methods.split(",") for f in facts.split(",")
             for b in budgets.split(",") for s in seeds.split(",")]
    print(f"{len(cells)} cells")
    for run_dir in run_cell.starmap(cells, order_outputs=False):
        print("done:", run_dir)


@app.local_entrypoint()
def collect():
    run_cpu.remote("implant.collect", [])



base = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_pyproject("pyproject.toml")
    .pip_install("transformers>=5.20", "bitsandbytes", "flash-linear-attention",
                 "hf_transfer", "huggingface_hub", "openai")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/cache/hf", "PYTHONUNBUFFERED": "1"})
)

IGNORE = ["data", "runs", ".git", ".venv", ".venv-teacher", "__pycache__", "*.pyc"]

image = base.add_local_dir(".", remote_path=PROJECT, ignore=IGNORE)

judge_image = (
    base
    .run_commands("python -m venv /opt/vllm && /opt/vllm/bin/pip install vllm")  # separate env
    .add_local_dir(".", remote_path=PROJECT, ignore=IGNORE)
)

import time
import urllib.request

JUDGE_GPU = os.environ.get("JUDGE_GPU", "A100-80GB")
DEFAULT_JUDGE_MODEL = "Qwen/Qwen3-8B"   # placeholder: match your teacher/judge model


def _serve(model: str, served_name: str, port: int = 8000):
    proc = subprocess.Popen(
        [
            "/opt/vllm/bin/vllm", "serve", model, "--port", str(port),
            "--served-model-name", served_name,
            "--max-model-len", "4096",
            "--gpu-memory-utilization", "0.85",
            "--enforce-eager",
        ],
        env={**os.environ, "VLLM_USE_FLASHINFER_SAMPLER": "0"},
    )
    for _ in range(180):                      # up to 30 min (first run downloads weights)
        if proc.poll() is not None:
            raise RuntimeError("vLLM server exited during startup")
        try:
            urllib.request.urlopen(f"http://localhost:{port}/v1/models", timeout=2)
            print("vLLM server ready", flush=True)
            return proc
        except Exception:
            time.sleep(10)
    proc.terminate()
    raise TimeoutError("vLLM server did not become ready")


@app.function(image=judge_image, gpu=JUDGE_GPU, volumes=VOLS, timeout=60 * 60 * 3)
def run_judge(model: str, served_name: str, judge_args: list[str]):
    proc = _serve(model, served_name)
    try:
        _py("-m", "implant.judge", "--base-url", "http://localhost:8000/v1", *judge_args)
    finally:
        proc.terminate()
    runs_vol.commit()
    cache_vol.commit()


@app.local_entrypoint()
def judge(model: str = DEFAULT_JUDGE_MODEL, served_name: str = "", args: str = "",
          collect_after: bool = True):
    run_judge.remote(model, served_name or model, shlex.split(args))
    if collect_after:
        run_cpu.remote("implant.collect", [])   # step 6, after labels are written