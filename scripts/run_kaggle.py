#!/usr/bin/env python3
"""
Reusable runner for launching 4-roll mill PINN runs on Kaggle GPUs via kaggle CLI.

Features:
- Bundles only the required code (train_4roll_main.py, sync_inverse_runs.py, src/) and target dataset CSV
  into a self-contained private Kaggle script (gzip+base64 embedded).
- Pushes the kernel with GPU enabled (2x Tesla T4 on Kaggle).
- Polls execution status until COMPLETE/ERROR, then downloads logs and output/ locally.
- Auto-shutdown is guaranteed by Kaggle as soon as the script finishes.

Example:
  python3 scripts/run_kaggle.py --mesh 5k --adam1 100 --lbfgs1 20
  python3 scripts/run_kaggle.py --slug pinn-4roll-test -- --mesh 12k --adam1 500 --lbfgs1 100
"""

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def resolve_target_dataset(train_args: list[str], explicit_dataset: str | None) -> Path:
    if explicit_dataset:
        p = Path(explicit_dataset)
        if not p.is_absolute():
            p = REPO_ROOT / p
        if not p.exists():
            raise FileNotFoundError(f"Explicit dataset not found: {p}")
        return p

    lam_true = 0.7
    mu_p_true = 0.5
    mu_s_true = 0.5
    alpha_true = 0.35
    eps_true = 0.0
    mesh_tag = "12k"
    ptt_form = "linear"

    from src.utils import build_dataset_tag, parse_dataset_metadata, resolve_dataset_path

    i = 0
    while i < len(train_args):
        arg = train_args[i]
        if arg == "--mesh" and i + 1 < len(train_args):
            mesh_tag = train_args[i + 1]
            i += 2
        elif arg.startswith("--mesh="):
            mesh_tag = arg.split("=", 1)[1]
            i += 1
        elif arg == "--alpha" and i + 1 < len(train_args):
            alpha_true = float(train_args[i + 1])
            i += 2
        elif arg.startswith("--alpha="):
            alpha_true = float(arg.split("=", 1)[1])
            i += 1
        elif arg == "--eps" and i + 1 < len(train_args):
            eps_true = float(train_args[i + 1])
            i += 2
        elif arg.startswith("--eps="):
            eps_true = float(arg.split("=", 1)[1])
            i += 1
        elif arg == "--ptt-form" and i + 1 < len(train_args):
            ptt_form = train_args[i + 1].lower()
            i += 2
        elif arg.startswith("--ptt-form="):
            ptt_form = arg.split("=", 1)[1].lower()
            i += 1
        elif arg == "--dataset" and i + 1 < len(train_args):
            meta = parse_dataset_metadata(train_args[i + 1])
            lam_true = meta["lam_true"]
            mu_p_true = meta["mu_p_true"]
            mu_s_true = meta["mu_s_true"]
            alpha_true = meta["alpha_true"]
            eps_true = meta["eps_true"]
            mesh_tag = meta["mesh_tag"]
            ptt_form = meta.get("ptt_form", ptt_form)
            i += 2
        elif arg.startswith("--dataset="):
            meta = parse_dataset_metadata(arg.split("=", 1)[1])
            lam_true = meta["lam_true"]
            mu_p_true = meta["mu_p_true"]
            mu_s_true = meta["mu_s_true"]
            alpha_true = meta["alpha_true"]
            eps_true = meta["eps_true"]
            mesh_tag = meta["mesh_tag"]
            ptt_form = meta.get("ptt_form", ptt_form)
            i += 1
        else:
            i += 1

    import builtins
    builtins.PTT_FORM = ptt_form
    param_tag = build_dataset_tag(lam_true, mu_p_true, mu_s_true, alpha_true, eps_true, mesh_tag)
    resolved = Path(resolve_dataset_path(REPO_ROOT / "Datasets" / "4roll" / "Datasets", param_tag))

    geom_candidates = [
        REPO_ROOT / "Datasets" / "4roll" / "Geom" / f"4_roll_mill_geom_{mesh_tag}.mphtxt",
        REPO_ROOT / "Datasets" / "4roll" / "Datasets" / "Geom" / f"4_roll_mill_geom_{mesh_tag}.mphtxt",
        REPO_ROOT / "Datasets" / "4roll" / "Geom" / "4_roll_mill_geom_125k.mphtxt",
    ]
    geom_path = next((p for p in geom_candidates if p.exists()), None)
    if geom_path is None:
        raise FileNotFoundError(f"Matching .mphtxt geometry file not found for mesh_tag={mesh_tag}")
    return resolved, geom_path


def get_kaggle_env() -> dict:
    env = os.environ.copy()
    if not env.get("KAGGLE_API_TOKEN"):
        tok_file = Path.home() / ".kaggle" / "access_token"
        if tok_file.exists():
            env["KAGGLE_API_TOKEN"] = tok_file.read_text(encoding="utf-8").strip()
    return env


def detect_username(env: dict) -> str:
    res = subprocess.run(
        ["kaggle", "kernels", "list", "--mine", "--page-size", "1"],
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    for line in res.stdout.splitlines():
        m = re.match(r"^([a-zA-Z0-9_-]+)/", line.strip())
        if m:
            return m.group(1)
    raise RuntimeError("Could not auto-detect Kaggle username; pass --username explicitly.")


def build_code_bundle_b64(script_name: str) -> tuple[str, float]:
    """Bundle only Python code (~45 KB gzipped) so Kaggle SaveKernel stays well under 1 MB."""
    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tf:
        tar_path = Path(tf.name)
    try:
        with tarfile.open(tar_path, "w:gz") as tar:
            for rel in [script_name, "sync_inverse_runs.py"]:
                src = REPO_ROOT / rel
                if src.exists():
                    tar.add(src, arcname=rel)
            src_dir = REPO_ROOT / "src"
            for py_file in sorted(src_dir.glob("*.py")):
                tar.add(py_file, arcname=f"src/{py_file.name}")
        raw = tar_path.read_bytes()
        return base64.b64encode(raw).decode("ascii"), len(raw) / 1024.0
    finally:
        tar_path.unlink(missing_ok=True)


def make_kaggle_script(
    bundle_b64: str,
    script_name: str,
    train_args: list[str],
    dataset_rel_path: str,
    dataset_url: str,
    geom_rel_path: str,
    geom_url: str,
) -> str:
    args_json = json.dumps(train_args)
    return f"""import base64
import io
import json
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
import torch

WORK_DIR = Path("/kaggle/working/pinn_work")
WORK_DIR.mkdir(parents=True, exist_ok=True)

BUNDLE_B64 = {bundle_b64!r}
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE_B64)), mode="r:gz") as tar:
    tar.extractall(WORK_DIR)

for rel_p, url in [({dataset_rel_path!r}, {dataset_url!r}), ({geom_rel_path!r}, {geom_url!r})]:
    dest = WORK_DIR / rel_p
    dest.parent.mkdir(parents=True, exist_ok=True)
    print("[KAGGLE] Downloading:", url, flush=True)
    urllib.request.urlretrieve(url, dest)
    print(f"[KAGGLE] Ready: {{dest.name}} ({{dest.stat().st_size / 1024:.1f}} KB)", flush=True)

meta = {{
    "torch_version": torch.__version__,
    "cuda_available": torch.cuda.is_available(),
    "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else [],
    "script": {script_name!r},
    "args": {args_json},
}}
if torch.cuda.is_available():
    try:
        meta["nvidia_smi"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception as e:
        meta["nvidia_smi"] = str(e)

print("[KAGGLE] Hardware:", json.dumps(meta, indent=2), flush=True)

cmd = [sys.executable, {script_name!r}] + {args_json}
print("[KAGGLE] Running:", " ".join(cmd), flush=True)

import os
t0 = time.perf_counter()
log_path = WORK_DIR / "remote_train.log"
with open(log_path, "w", encoding="utf-8") as lf:
    proc = subprocess.Popen(cmd, cwd=str(WORK_DIR), stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    rc = proc.wait()
    try:
        os.killpg(os.getpgid(proc.pid), 15)
    except Exception:
        pass
elapsed = time.perf_counter() - t0

meta["returncode"] = rc
meta["train_wall_seconds"] = round(elapsed, 3)

out_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
print(f"[KAGGLE] Finished in {{elapsed:.2f}}s (rc={{rc}}). Tail:", flush=True)
for line in out_lines[-35:]:
    print(line, flush=True)

# Package output into /kaggle/working/pinn_output.tar.gz and run_meta.json
out_tar = Path("/kaggle/working/pinn_output.tar.gz")
with tarfile.open(out_tar, "w:gz") as tar:
    out_dir = WORK_DIR / "output"
    if out_dir.exists():
        tar.add(out_dir, arcname="output")
    tar.add(log_path, arcname="remote_train.log")

Path("/kaggle/working/run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

# Clean unpacked workspace so Kaggle only archives our clean artifacts
shutil.rmtree(WORK_DIR, ignore_errors=True)
if rc != 0:
    sys.exit(rc)
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PINN training on Kaggle GPU via kaggle CLI")
    parser.add_argument("--slug", default="pinn-4roll-runner", help="Kaggle kernel slug (private)")
    parser.add_argument("--username", default=None, help="Kaggle username (auto-detected if omitted)")
    parser.add_argument("--script", default="train_4roll_main.py", help="Training script to run")
    parser.add_argument("--dataset-file", default=None, help="Optional explicit dataset CSV path")
    parser.add_argument("--poll-interval", type=int, default=10, help="Status polling interval in seconds")
    parser.add_argument("--no-wait", action="store_true", help="Push kernel and exit immediately without waiting")
    parser.add_argument("--no-gpu", action="store_true", help="Disable GPU (run on CPU)")
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "output" / "remote_runs"), help="Local directory for downloaded outputs")
    args, train_args = parser.parse_known_args()
    if train_args and train_args[0] == "--":
        train_args = train_args[1:]

    env = get_kaggle_env()
    username = args.username or detect_username(env)
    kernel_ref = f"{username}/{args.slug}"
    dataset_path, geom_path = resolve_target_dataset(train_args, args.dataset_file)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    local_out_dir = Path(args.out_dir) / f"kaggle-{args.slug}-{ts}"
    local_out_dir.mkdir(parents=True, exist_ok=True)

    rel_ds = dataset_path.relative_to(REPO_ROOT).as_posix()
    dataset_url = f"https://raw.githubusercontent.com/Eaglw/PINN-tesi/main/{rel_ds}"
    rel_geom = geom_path.relative_to(REPO_ROOT).as_posix()
    geom_url = f"https://raw.githubusercontent.com/Eaglw/PINN-tesi/main/{rel_geom}"
    bundle_b64, size_kb = build_code_bundle_b64(args.script)
    print(f"[kaggle-runner] Kernel: {kernel_ref} | GPU: {not args.no_gpu} | Code bundle: {size_kb:.1f} KB | Dataset: {dataset_path.name} + {geom_path.name}")

    with tempfile.TemporaryDirectory(prefix="kaggle_pinn_") as tmpdir:
        tmp = Path(tmpdir)
        metadata = {
            "id": kernel_ref,
            "title": args.slug.replace("-", " ").title(),
            "code_file": "run_kernel.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": "true",
            "enable_gpu": "false" if args.no_gpu else "true",
            "enable_tpu": "false",
            "enable_internet": "true",
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }
        (tmp / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        (tmp / "run_kernel.py").write_text(
            make_kaggle_script(bundle_b64, args.script, train_args, rel_ds, dataset_url, rel_geom, geom_url),
            encoding="utf-8",
        )

        t0 = time.perf_counter()
        push = subprocess.run(["kaggle", "kernels", "push", "-p", str(tmp)], env=env, text=True, capture_output=True)
        print(push.stdout.strip())
        if push.returncode != 0:
            print(push.stderr, file=sys.stderr)
            return push.returncode

        if args.no_wait:
            print(f"[kaggle-runner] Pushed. Check later with: kaggle kernels status {kernel_ref}")
            return 0

        final_status = ""
        while True:
            st = subprocess.run(["kaggle", "kernels", "status", kernel_ref], env=env, text=True, capture_output=True)
            line = (st.stdout or st.stderr).strip()
            print(f"[kaggle-runner] ({time.perf_counter() - t0:.0f}s) {line}", flush=True)
            final_status = line
            if re.search(r"COMPLETE|ERROR|CANCEL", line, re.IGNORECASE):
                break
            time.sleep(args.poll_interval)

        total_wall = time.perf_counter() - t0
        dl = subprocess.run(
            ["kaggle", "kernels", "output", kernel_ref, "-p", str(local_out_dir)],
            env=env,
            text=True,
            capture_output=True,
        )
        print(dl.stdout.strip())

        out_tar = local_out_dir / "pinn_output.tar.gz"
        if out_tar.exists():
            with tarfile.open(out_tar, "r:gz") as tar:
                tar.extractall(local_out_dir)
            out_tar.unlink()

        remote_meta = {}
        meta_path = local_out_dir / "run_meta.json"
        if meta_path.exists():
            remote_meta = json.loads(meta_path.read_text(encoding="utf-8"))

        summary = {
            "backend": "kaggle",
            "kernel_ref": kernel_ref,
            "final_status": final_status,
            "total_wall_seconds": round(total_wall, 2),
            "remote_meta": remote_meta,
            "local_out_dir": str(local_out_dir),
        }
        (local_out_dir / "runner_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("[kaggle-runner] SUMMARY:")
        print(json.dumps(summary, indent=2))
        return 0 if "COMPLETE" in final_status.upper() else 1


if __name__ == "__main__":
    raise SystemExit(main())
