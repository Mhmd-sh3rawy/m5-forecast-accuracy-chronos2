from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from m5.config import DataConfig, FinetuneConfig, load_yaml
from m5.paths import Paths
from m5.utils.logging import get_logger

log = get_logger(__name__)

REMOTE_ROOT = "/content/chronos-m5"
UPLOAD_CHUNK_BYTES = 1 * 1024 * 1024    # 1 MB stays well below Colab's ~30s HTTP write timeout.
DOWNLOAD_CHUNK_BYTES = 4 * 1024 * 1024


def _run_colab(args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    cmd = ["colab"] + args
    log.info("Running: %s", " ".join(cmd))
    return subprocess.run(cmd, text=True, check=check)


def _run_colab_retry(args: list[str], retries: int = 4) -> None:
    for i in range(1, retries + 1):
        res = _run_colab(args, check=False)
        if res.returncode == 0:
            return
        if i == retries:
            raise subprocess.CalledProcessError(res.returncode, ["colab"] + args)
        time.sleep(3 * i)


def _provision_t4(session: str, max_tries: int = 5) -> None:
    delay = 10
    for attempt in range(1, max_tries + 1):
        res = _run_colab(["new", "-s", session, "--gpu", "T4"], check=False)
        if res.returncode == 0:
            return
        log.warning("T4 provision attempt %d/%d failed (exit %d).", attempt, max_tries, res.returncode)
        if attempt < max_tries:
            time.sleep(delay)
            delay *= 2
    raise RuntimeError(f"Failed to provision T4 runtime after {max_tries} attempts.")


def _exec_python(session: str, code: str) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
        tmp_py = Path(f.name)
    try:
        _run_colab(["exec", "-s", session, "-f", str(tmp_py), "--timeout", "0", "--env", f"M5_ROOT={REMOTE_ROOT}"])
    finally:
        tmp_py.unlink(missing_ok=True)


def _upload_file(session: str, local_path: Path, remote_path: str) -> None:
    size = local_path.stat().st_size
    if size <= UPLOAD_CHUNK_BYTES:
        _run_colab_retry(["upload", "-s", session, str(local_path), remote_path])
        return

    n_parts = (size + UPLOAD_CHUNK_BYTES - 1) // UPLOAD_CHUNK_BYTES
    log.info("Chunked upload (%d parts, %.2f MB): %s", n_parts, size / 1e6, local_path.name)
    _exec_python(
        session,
        "import pathlib, shutil; p = pathlib.Path('/content/_up_chunks'); shutil.rmtree(p, ignore_errors=True); p.mkdir(parents=True)",
    )
    with tempfile.TemporaryDirectory() as tmp, local_path.open("rb") as src:
        for idx in range(n_parts):
            part_local = Path(tmp) / f"part_{idx:04d}"
            part_local.write_bytes(src.read(UPLOAD_CHUNK_BYTES))
            _run_colab_retry(["upload", "-s", session, str(part_local), f"/content/_up_chunks/part_{idx:04d}"])
    _exec_python(
        session,
        f"""
import pathlib, shutil
dst = pathlib.Path({remote_path!r})
dst.parent.mkdir(parents=True, exist_ok=True)
parts = sorted(pathlib.Path('/content/_up_chunks').glob('part_*'))
with dst.open('wb') as out:
    for p in parts:
        out.write(p.read_bytes())
shutil.rmtree('/content/_up_chunks', ignore_errors=True)
assert dst.stat().st_size == {size}, f'Size mismatch: {{dst.stat().st_size}} != {size}'
print('Assembled', dst, dst.stat().st_size)
""",
    )


def _download_file(session: str, remote_path: str, local_path: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        meta_local = Path(tmp) / "dl_meta.txt"
        _exec_python(
            session,
            f"""
import pathlib, shutil
src = pathlib.Path({remote_path!r})
size = src.stat().st_size
dl_dir = pathlib.Path('/content/_dl_chunks')
shutil.rmtree(dl_dir, ignore_errors=True)
dl_dir.mkdir(parents=True)
if size <= {DOWNLOAD_CHUNK_BYTES}:
    n_parts = 1
    (dl_dir / 'part_0000').write_bytes(src.read_bytes())
else:
    n_parts = (size + {DOWNLOAD_CHUNK_BYTES} - 1) // {DOWNLOAD_CHUNK_BYTES}
    with src.open('rb') as f:
        for i in range(n_parts):
            (dl_dir / f'part_{{i:04d}}').write_bytes(f.read({DOWNLOAD_CHUNK_BYTES}))
pathlib.Path('/content/_dl_meta.txt').write_text(f'{{n_parts}}\\n{{size}}')
print('Prepared', n_parts, 'download parts for', size, 'bytes')
""",
        )
        _run_colab_retry(["download", "-s", session, "/content/_dl_meta.txt", str(meta_local)])
        n_parts, expected_size = [int(x) for x in meta_local.read_text().strip().splitlines()]
        local_path.parent.mkdir(parents=True, exist_ok=True)
        with local_path.open("wb") as out:
            for i in range(n_parts):
                part_local = Path(tmp) / f"part_{i:04d}"
                _run_colab_retry(["download", "-s", session, f"/content/_dl_chunks/part_{i:04d}", str(part_local)])
                out.write(part_local.read_bytes())
        assert local_path.stat().st_size == expected_size
    _exec_python(session, "import shutil; shutil.rmtree('/content/_dl_chunks', ignore_errors=True)")


def _zip_dirs(src_dirs: list[Path], base: Path, out_zip: Path) -> None:
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for d in src_dirs:
            if not d.exists():
                continue
            for p in d.rglob("*"):
                if p.is_file() and "__pycache__" not in p.parts:
                    zf.write(p, p.relative_to(base))


def _download_prediction(session: str, paths: Paths, model_name: str, split: str) -> None:
    remote = f"{REMOTE_ROOT}/artifacts/predictions/{model_name}__{split}.parquet"
    local = paths.predictions_dir / f"{model_name}__{split}.parquet"
    _download_file(session, remote, local)
    log.info("Downloaded predictions to %s", local)


def _upload_workspace(session: str, paths: Paths, skip_data: bool = False) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        code_zip = Path(tmp) / "code.zip"
        _zip_dirs([ROOT / "src", ROOT / "configs", ROOT / "scripts"], ROOT, code_zip)
        _upload_file(session, code_zip, "/content/code.zip")

    _exec_python(
        session,
        f"""
import pathlib, zipfile
root = pathlib.Path({REMOTE_ROOT!r})
root.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile('/content/code.zip') as zf:
    zf.extractall(root)
for sub in ['data/interim', 'data/processed', 'artifacts/checkpoints', 'artifacts/predictions', 'artifacts/metrics']:
    (root / sub).mkdir(parents=True, exist_ok=True)
print('Code extracted to', root)
""",
    )

    if skip_data:
        log.info("Skipping interim data upload (--skip-data-upload).")
        return

    for fname in ("calendar.parquet", "sell_prices.parquet", "sales.parquet"):
        local_p = paths.interim_dir / fname
        if not local_p.exists():
            raise FileNotFoundError(f"Missing {local_p}; run scripts/01_ingest.py locally first.")
        _upload_file(session, local_p, f"{REMOTE_ROOT}/data/interim/{fname}")

    _run_remote_stage(session, "scripts/02_build_long.py")

    if (paths.checkpoints_dir / "latest").exists():
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_zip = Path(tmp) / "ckpt.zip"
            _zip_dirs([paths.checkpoints_dir], paths.artifacts_dir, ckpt_zip)
            _upload_file(session, ckpt_zip, "/content/ckpt.zip")
        _exec_python(
            session,
            f"""
import zipfile
with zipfile.ZipFile('/content/ckpt.zip') as zf:
    zf.extractall({str(REMOTE_ROOT + '/artifacts')!r})
print('Restored local checkpoints')
""",
        )


def _download_artifacts(session: str, paths: Paths) -> None:
    _exec_python(
        session,
        f"""
import pathlib, zipfile
art = pathlib.Path({str(REMOTE_ROOT + '/artifacts')!r})
with zipfile.ZipFile('/content/artifacts_out.zip', 'w', compression=zipfile.ZIP_DEFLATED) as zf:
    for p in art.rglob('*'):
        if p.is_file() and not any(part.startswith('_parts_') for part in p.parts):
            zf.write(p, p.relative_to(art))
print('Packed remote artifacts:', pathlib.Path('/content/artifacts_out.zip').stat().st_size, 'bytes')
""",
    )
    with tempfile.TemporaryDirectory() as tmp:
        local_zip = Path(tmp) / "artifacts_out.zip"
        _download_file(session, "/content/artifacts_out.zip", local_zip)
        with zipfile.ZipFile(local_zip) as zf:
            zf.extractall(paths.artifacts_dir)
    log.info("Downloaded artifacts to %s", paths.artifacts_dir)


def _run_remote_stage(session: str, script_rel: str, extra_args: list[str] | None = None) -> None:
    args_list = [f"{REMOTE_ROOT}/{script_rel}"] + (extra_args or [])
    _exec_python(
        session,
        f"""
import os, runpy, sys
os.environ['M5_ROOT'] = {REMOTE_ROOT!r}
sys.path.insert(0, {str(REMOTE_ROOT + '/src')!r})
sys.argv = {args_list!r}
runpy.run_path({args_list[0]!r}, run_name='__main__')
""",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run fine-tuning and inference on Colab via the colab CLI.")
    parser.add_argument("--session", default="m5-ft")
    parser.add_argument(
        "--stage",
        default="all",
        choices=["inspect", "finetune", "val", "predict", "zeroshot", "future", "all"],
    )
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--reuse-session", action="store_true", help="Reuse an already-provisioned Colab session.")
    parser.add_argument("--keep-session", action="store_true", help="Leave the session running after success.")
    parser.add_argument("--skip-data-upload", action="store_true", help="Assume interim data/long.parquet already exist remotely.")
    parser.add_argument("--overwrite-predictions", action="store_true", help="Recompute remote predictions.")
    parser.add_argument("--stop-on-failure", action="store_true", help="Stop the session when an attempt fails (default: keep it for reuse).")
    args = parser.parse_args()

    data_cfg = load_yaml(ROOT / "configs" / "data.yaml", DataConfig)
    ft_cfg = load_yaml(ROOT / "configs" / "finetune.yaml", FinetuneConfig)
    paths = Paths.from_root(ROOT, raw_subdir=data_cfg.raw_dir)
    paths.ensure_dirs()
    logs_dir = paths.deliverables_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    def prediction_exists(model: str, split: str) -> bool:
        return (paths.predictions_dir / f"{model}__{split}.parquet").exists()

    def predict_stage(model: str, split: str, extra: list[str] | None = None) -> None:
        if prediction_exists(model, split) and not args.overwrite_predictions:
            log.info("Local %s/%s predictions already exist; skipping.", model, split)
            return
        remote_args = ["--split", split] + (extra or [])
        if args.overwrite_predictions:
            remote_args.append("--overwrite")
        _run_remote_stage(args.session, "scripts/04_predict_finetuned.py", remote_args)
        _download_prediction(args.session, paths, model, split)

    for attempt in range(1, args.max_retries + 1):
        success = False
        try:
            if not (args.reuse_session and attempt == 1):
                _provision_t4(args.session)
                _run_colab(
                    ["install", "-s", args.session, "chronos-forecasting>=3.0,<4", "peft", "polars", "pyyaml"]
                )
            _upload_workspace(args.session, paths, skip_data=args.skip_data_upload)

            if args.stage == "inspect":
                _exec_python(
                    args.session,
                    "from chronos import Chronos2Pipeline\nhelp(Chronos2Pipeline.fit)\nhelp(Chronos2Pipeline.predict_df)\n",
                )
                success = True
                break

            if args.stage in ("finetune", "all") and not (paths.checkpoints_dir / "DONE").exists():
                _run_remote_stage(args.session, "scripts/03_finetune.py")
                _download_artifacts(args.session, paths)

            if args.stage in ("val", "all"):
                predict_stage(ft_cfg.model_name, "val")

            if args.stage in ("zeroshot", "all"):
                predict_stage(
                    "chronos2_zeroshot",
                    "test",
                    ["--checkpoint", ft_cfg.model_id, "--model-name", "chronos2_zeroshot"],
                )

            if args.stage in ("future", "all"):
                predict_stage(ft_cfg.model_name, "future")

            if args.stage in ("predict", "all"):
                predict_stage(ft_cfg.model_name, "test")

            _run_colab(["log", "-s", args.session, "-o", str(logs_dir / f"{args.session}_run{attempt}.ipynb")], check=False)
            success = True
            break
        except Exception as exc:
            log.error("Remote attempt %d/%d failed: %s", attempt, args.max_retries, exc)
            _run_colab(["log", "-s", args.session, "-o", str(logs_dir / f"{args.session}_err{attempt}.ipynb")], check=False)
            if attempt == args.max_retries:
                raise
        finally:
            if success:
                if args.keep_session:
                    log.info("Keeping Colab session %s alive.", args.session)
                else:
                    _run_colab(["stop", "-s", args.session], check=False)
            elif args.stop_on_failure:
                _run_colab(["stop", "-s", args.session], check=False)
            else:
                log.warning(
                    "Leaving Colab session %s running so it can be inspected or reused "
                    "(pass --stop-on-failure to stop it).",
                    args.session,
                )


if __name__ == "__main__":
    main()
