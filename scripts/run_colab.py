#!/usr/bin/env python3
"""
Reusable runner for launching 4-roll mill PINN runs on Google Colab via google-colab-cli.

Features:
- Bundles only the required code (train_4roll_main.py, sync_inverse_runs.py, src/) and target dataset CSV.
- Provisions a fresh Colab runtime (T4, L4, A100, or CPU).
- Records live CCU usage rate and balance before, during, and after the run.
- Uses a high --timeout (default 43200s = 12h) to avoid the 30s jupyter-kernel-client timeout issue.
- Downloads output/ and run_meta.json back to the local machine.
- Always terminates the Colab session in a finally block (unless --keep is passed).

Example:
  python3 scripts/run_colab.py --gpu T4 --mesh 5k --adam1 100 --lbfgs1 20
  python3 scripts/run_colab.py --gpu L4 -- --mesh 12k --adam1 500 --lbfgs1 100
"""

import argparse
import json
import os
import re
import shutil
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
    """Resolve the exact dataset CSV needed by train_4roll_main.py based on CLI args."""
    if explicit_dataset:
        p = Path(explicit_dataset)
        if not p.is_absolute():
            p = REPO_ROOT / p
        if not p.exists():
            raise FileNotFoundError(f"Explicit dataset not found: {p}")
        return p

    # Defaults matching train_4roll_main.py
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

    # Resolve matching COMSOL geometry mesh (.mphtxt)
    geom_candidates = [
        REPO_ROOT / "Datasets" / "4roll" / "Geom" / f"4_roll_mill_geom_{mesh_tag}.mphtxt",
        REPO_ROOT / "Datasets" / "4roll" / "Datasets" / "Geom" / f"4_roll_mill_geom_{mesh_tag}.mphtxt",
        REPO_ROOT / "Datasets" / "4roll" / "Geom" / "4_roll_mill_geom_125k.mphtxt",
    ]
    geom_path = next((p for p in geom_candidates if p.exists()), None)
    if geom_path is None:
        raise FileNotFoundError(f"Matching .mphtxt geometry file not found for mesh_tag={mesh_tag}")
    return resolved, geom_path


def build_bundle(tar_path: Path, script_name: str, dataset_path: Path, geom_path: Path) -> None:
    """Create a minimal tar.gz containing code + target dataset + matching .mphtxt geometry."""
    with tarfile.open(tar_path, "w:gz") as tar:
        for rel in [script_name, "sync_inverse_runs.py"]:
            src = REPO_ROOT / rel
            if src.exists():
                tar.add(src, arcname=rel)
        src_dir = REPO_ROOT / "src"
        for py_file in sorted(src_dir.glob("*.py")):
            tar.add(py_file, arcname=f"src/{py_file.name}")
        tar.add(dataset_path, arcname=str(dataset_path.relative_to(REPO_ROOT)))
        tar.add(geom_path, arcname=str(geom_path.relative_to(REPO_ROOT)))


def run_cmd(cmd: list[str], capture: bool = False, check: bool = True) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    local_bin = str(Path.home() / ".local" / "bin")
    if local_bin not in env.get("PATH", ""):
        env["PATH"] = f"{local_bin}:{env.get('PATH', '')}"
    return subprocess.run(cmd, env=env, text=True, capture_output=capture, check=check)


def get_colab_usage() -> dict:
    res = run_cmd(["colab", "usage"], capture=True, check=False)
    text = (res.stdout or "") + "\n" + (res.stderr or "")
    bal = re.search(r"Current balance:\s*([0-9.]+)", text)
    rate = re.search(r"Usage rate:\s*([0-9.]+)", text)
    active = re.search(r"Active assignments:\s*(\d+)", text)
    return {
        "balance": float(bal.group(1)) if bal else None,
        "rate_per_hr": float(rate.group(1)) if rate else None,
        "active_assignments": int(active.group(1)) if active else None,
        "raw": text.strip(),
    }


def make_remote_driver(script_name: str, train_args: list[str]) -> str:
    args_json = json.dumps(train_args)
    return f"""import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
import torch

WORK_DIR = Path("/content/pinn_work")
if WORK_DIR.exists():
    shutil.rmtree(WORK_DIR)
WORK_DIR.mkdir(parents=True, exist_ok=True)

with tarfile.open("/content/pinn_bundle.tar.gz", "r:gz") as tar:
    tar.extractall(WORK_DIR)

meta = {{
    "torch_version": torch.__version__,
    "cuda_available": torch.cuda.is_available(),
    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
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

print("[REMOTE] Hardware:", json.dumps(meta, indent=2))
sys.stdout.flush()

cmd = [sys.executable, {script_name!r}] + {args_json}
print("[REMOTE] Running:", " ".join(cmd))
sys.stdout.flush()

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

full_log = log_path.read_text(encoding="utf-8", errors="replace")
out_lines = full_log.splitlines()
print(f"[REMOTE] Finished in {{elapsed:.2f}}s (rc={{rc}}). Tail of output:")
for line in out_lines[-35:]:
    print(line)

# Bundle output/ + remote_train.log
out_tar = Path("/content/pinn_output.tar.gz")
with tarfile.open(out_tar, "w:gz") as tar:
    out_dir = WORK_DIR / "output"
    if out_dir.exists():
        tar.add(out_dir, arcname="output")
    tar.add(log_path, arcname="remote_train.log")

Path("/content/run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("[REMOTE] META_JSON_START")
print(json.dumps(meta))
print("[REMOTE] META_JSON_END")
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PINN training on Google Colab via google-colab-cli")
    parser.add_argument("--gpu", default="T4", choices=["T4", "L4", "A100", "G4", "H100", "CPU"], help="Accelerator type")
    parser.add_argument("--high-mem", action="store_true", help="Request high-RAM runtime shape")
    parser.add_argument("--timeout", type=float, default=43200.0, help="colab exec timeout in seconds (default: 43200)")
    parser.add_argument("--script", default="train_4roll_main.py", help="Training script to run")
    parser.add_argument("--dataset-file", default=None, help="Optional explicit dataset CSV path")
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "output" / "remote_runs"), help="Local directory for downloaded outputs")
    parser.add_argument("--no-download", action="store_true", help="Skip downloading pinn_output.tar.gz")
    parser.add_argument("--keep", action="store_true", help="Keep Colab session running after finish (not recommended)")
    args, train_args = parser.parse_known_args()
    if train_args and train_args[0] == "--":
        train_args = train_args[1:]

    dataset_path, geom_path = resolve_target_dataset(train_args, args.dataset_file)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_name = f"pinn-{args.gpu.lower()}-{ts}"
    local_out_dir = Path(args.out_dir) / session_name
    local_out_dir.mkdir(parents=True, exist_ok=True)

    import signal
    def _handle_sigterm(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}")
    signal.signal(signal.SIGTERM, _handle_sigterm)

    with tempfile.TemporaryDirectory(prefix="colab_pinn_") as tmpdir:
        tmp = Path(tmpdir)
        bundle_path = tmp / "pinn_bundle.tar.gz"
        driver_path = tmp / "remote_driver.py"
        build_bundle(bundle_path, args.script, dataset_path, geom_path)
        driver_path.write_text(make_remote_driver(args.script, train_args), encoding="utf-8")

        size_kb = bundle_path.stat().st_size / 1024.0
        print(f"[colab-runner] Session: {session_name} | GPU: {args.gpu} | Bundle: {size_kb:.1f} KB ({dataset_path.name} + {geom_path.name})")

        usage_before = get_colab_usage()
        print(f"[colab-runner] CCU before: balance={usage_before['balance']}, rate={usage_before['rate_per_hr']}/hr")

        new_cmd = ["colab", "new", "-s", session_name]
        if args.gpu != "CPU":
            new_cmd += ["--gpu", args.gpu]
        if args.high_mem:
            new_cmd.append("--high-mem")

        t_session_start = time.perf_counter()
        session_created = False
        usage_during = None
        remote_meta = {}

        try:
            res_new = run_cmd(new_cmd, capture=True, check=False)
            if res_new.returncode != 0:
                print("[colab-runner] ERROR creating session:")
                print(res_new.stdout)
                print(res_new.stderr)
                return res_new.returncode
            session_created = True
            t_ready = time.perf_counter() - t_session_start
            print(f"[colab-runner] Session READY in {t_ready:.1f}s")

            # Check live CCU burn rate while GPU is assigned
            usage_during = get_colab_usage()
            print(f"[colab-runner] CCU during: balance={usage_during['balance']}, rate={usage_during['rate_per_hr']}/hr, active={usage_during['active_assignments']}")

            # Upload bundle
            run_cmd(["colab", "upload", "-s", session_name, str(bundle_path), "/content/pinn_bundle.tar.gz"])

            # Execute remote driver
            exec_res = run_cmd(
                ["colab", "exec", "-s", session_name, "--timeout", str(args.timeout), "-f", str(driver_path)],
                capture=True,
                check=False,
            )
            print(exec_res.stdout)
            if exec_res.stderr:
                print(exec_res.stderr, file=sys.stderr)

            # Download metadata and outputs
            meta_local = local_out_dir / "run_meta.json"
            run_cmd(["colab", "download", "-s", session_name, "/content/run_meta.json", str(meta_local)], check=False)
            if meta_local.exists():
                remote_meta = json.loads(meta_local.read_text(encoding="utf-8"))

            if not args.no_download:
                out_tar_local = local_out_dir / "pinn_output.tar.gz"
                dl = run_cmd(["colab", "download", "-s", session_name, "/content/pinn_output.tar.gz", str(out_tar_local)], check=False)
                if dl.returncode == 0 and out_tar_local.exists():
                    with tarfile.open(out_tar_local, "r:gz") as tar:
                        tar.extractall(local_out_dir)
                    out_tar_local.unlink()

        finally:
            if session_created and not args.keep:
                print(f"[colab-runner] Stopping session '{session_name}'...")
                run_cmd(["colab", "stop", "-s", session_name], check=False)

        total_session_sec = time.perf_counter() - t_session_start
        usage_after = get_colab_usage()
        summary = {
            "backend": "colab",
            "gpu_requested": args.gpu,
            "session": session_name,
            "total_wall_seconds": round(total_session_sec, 2),
            "usage_before": {k: v for k, v in usage_before.items() if k != "raw"},
            "usage_during": {k: v for k, v in (usage_during or {}).items() if k != "raw"},
            "usage_after": {k: v for k, v in usage_after.items() if k != "raw"},
            "remote_meta": remote_meta,
            "local_out_dir": str(local_out_dir),
        }
        (local_out_dir / "runner_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("[colab-runner] SUMMARY:")
        print(json.dumps(summary, indent=2))
        return int(remote_meta.get("returncode", 0))


if __name__ == "__main__":
    raise SystemExit(main())
