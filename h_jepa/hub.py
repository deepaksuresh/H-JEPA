"""Push a finished run to the Hugging Face Hub: the last step of ``main_hjepa.py`` when ``hub.enabled``.

    python main_hjepa.py --config-name fourroom_hjepa_l2_strides seed=42   # pushes to hub.repo / hub.path when it ends
    python hub.py $HJEPA_HOME/ckpts/fourroom/fourroom_hjepa_l2_strides/seed42   # the same push by hand

What goes up, under ``hub.path`` of ``hub.repo``, are the files the run already writes in its run directory: the
final ``<name>_object.ckpt`` (``hub.weights: all`` adds every ``<name>_epoch_<N>_object.ckpt``), ``normalizer.pt``,
``config.yaml``, ``<name>_weights.ckpt`` if present, the result files of the end-of-training evaluations
(``planning_eval/``, ``final_probing_decoding_eval/``) and a short ``README.md``. The resume state
(``lightning_resume/``) and the Hydra logs are not uploaded. The repo is created if it is missing and belongs to the
token's owner. The token comes from ``HF_TOKEN`` or a saved ``hf auth login``.

A run must not die at its last step, so nothing here raises: a failed push is reported with its reason and the
command that retries it, and the files stay on disk. :func:`preflight` runs the same path at the start of training
(it writes a one-line ``.push_check`` file, which the final push removes), so a missing token or a repo without
write access shows up in the first minute instead of after the last epoch. Nothing else in the repo is touched.
"""

import contextlib
import os
import re
import sys
from pathlib import Path

from lightning.pytorch.callbacks import Callback

KEEP = ("normalizer.pt", "config.yaml", "README.md")
EVAL_DIRS = ("planning_eval", "final_probing_decoding_eval", "orig")
EVAL_SUFFIXES = (".yaml", ".yml", ".json", ".csv", ".txt")
EVAL_MAX_BYTES = 5 * 1024 * 1024  # result tables and metrics, not artifacts
CHECK = ".push_check"  # preflight's marker file under hub.path; removed by the final push


def model_files(run_dir: Path, name: str, weights: str = "latest") -> list[Path]:
    """The run's model objects: the final ``<name>_object.ckpt``, preceded by the per-epoch ones for ``all``."""
    assert weights in ("latest", "all"), weights
    run_dir = Path(run_dir)
    final = run_dir / f"{name}_object.ckpt"
    epochs = sorted(
        run_dir.glob(f"{name}_epoch_*_object.ckpt"),
        key=lambda p: int(re.search(r"_epoch_(\d+)_object", p.name).group(1)),
    )
    files = epochs if weights == "all" else []
    return files + ([final] if final.exists() else [])


def run_files(run_dir: Path, name: str, weights: str = "latest") -> list[Path]:
    """What :func:`upload_run` sends, as paths under ``run_dir``."""
    run_dir = Path(run_dir)
    files = model_files(run_dir, name, weights)
    files += [run_dir / k for k in (*KEEP, f"{name}_weights.ckpt") if (run_dir / k).exists()]
    for sub in EVAL_DIRS:
        files += sorted(
            p for p in (run_dir / sub).rglob("*")
            if p.is_file() and p.suffix in EVAL_SUFFIXES and p.stat().st_size <= EVAL_MAX_BYTES
        )
    return files


@contextlib.contextmanager
def _online():
    """The Hub client with ``HF_HUB_OFFLINE`` lifted for the duration (cluster jobs export it to keep model loading
    offline; an upload has to reach the Hub regardless)."""
    import huggingface_hub
    import huggingface_hub.utils as hub_utils  # a submodule: not loaded by `import huggingface_hub` alone
    from huggingface_hub import constants

    was = constants.HF_HUB_OFFLINE
    reset = getattr(hub_utils, "reset_sessions", lambda: None)
    constants.HF_HUB_OFFLINE = False
    reset()
    try:
        yield huggingface_hub.HfApi
    finally:
        constants.HF_HUB_OFFLINE = was
        reset()


def _why(e: Exception) -> str:
    line = next((ln.strip() for ln in str(e).splitlines() if ln.strip() and not ln.startswith("(Request ID")), "")
    return f"{type(e).__name__}: {line[:200]}" if line else type(e).__name__


def _ensure_repo(api, repo: str, private: bool) -> None:
    """Create ``repo`` when it is missing and its namespace is the token owner's (user or one of their orgs)."""
    if api.repo_exists(repo, repo_type="model"):
        return
    me = api.whoami()
    mine = {me.get("name")} | {o.get("name") for o in me.get("orgs", [])}
    namespace = repo.split("/")[0]
    if namespace not in mine:
        raise PermissionError(
            f"{repo} does not exist and {namespace!r} is not {me.get('name')!r}'s namespace: create it first or set hub.repo"
        )
    api.create_repo(repo, repo_type="model", private=private, exist_ok=True)
    print(f"[hub] created {'private ' if private else ''}repo {repo}")


def retry_command(run_dir, repo: str, path: str, weights: str) -> str:
    return f"python hub.py {run_dir} --repo {repo} --path {path} --weights {weights}"


def upload_run(run_dir, repo: str, path: str, name: str, *, readme: str | None = None, dry_run: bool = False,
               token: str | None = None, weights: str = "latest", private: bool = True):
    """Upload ``run_dir``'s final files to ``repo`` under ``path``. Returns the repo URL of the folder, the file
    list on ``dry_run``, or ``None`` when the push did not complete (the reason and the retry command are printed)."""
    run_dir = Path(run_dir)
    if readme is not None:
        (run_dir / "README.md").write_text(readme)
    models = model_files(run_dir, name, weights)
    if not models:
        print(f"[hub] no {name}_object.ckpt in {run_dir}: nothing to upload")
        return None
    files = run_files(run_dir, name, weights)
    names = [f.relative_to(run_dir).as_posix() for f in files]
    if dry_run:
        print(f"[hub] dry run: would upload {len(names)} files -> {repo}/{path}: {names}")
        return names
    done = 0
    try:
        with _online() as HfApi:
            api = HfApi(token=token or os.environ.get("HF_TOKEN"))
            _ensure_repo(api, repo, private)
            large = [f.name for f in models] + [f"{name}_weights.ckpt"]
            small = [n for n in names if n not in large]
            # The small files first, then one commit per checkpoint: a dropped connection costs one file.
            groups = ([small] if small else []) + [[n] for n in names if n in large]
            for i, group in enumerate(groups):
                api.upload_folder(
                    repo_id=repo, repo_type="model", folder_path=str(run_dir), path_in_repo=path, allow_patterns=group,
                    delete_patterns=[CHECK] if i == 0 else None,
                    commit_message=f"{path}: {group[0]}" + (f" .. {group[-1]}" if len(group) > 1 else ""),
                )
                done += len(group)
    except Exception as e:  # no token, no write access, no network: keep the run, say how to finish the push
        print(
            f"[hub] upload to {repo}/{path} FAILED after {done}/{len(names)} files ({_why(e)}).\n"
            f"[hub] the run is safe in {run_dir}. To push it (from a machine that reaches the Hub, with HF_TOKEN set):\n"
            f"[hub]   {retry_command(run_dir, repo, path, weights)}"
        )
        return None
    url = f"https://huggingface.co/{repo}/tree/main/{path}"
    print(f"[hub] uploaded {len(names)} files ({len(models)} model files) -> {url}")
    return url


def preflight(cfg, run_dir) -> bool:
    """Before training: check that the final push can work, by doing a small one (create the repo if needed and
    write the one-line marker ``<hub.path>/.push_check``, which the final push removes). Existing files are left
    alone. Prints a loud warning on failure; never raises."""
    if cfg.hub.get("dry_run", False):
        return True
    note = f"{cfg.output_model_name}: run in progress (python {' '.join(sys.argv)}); it is pushed here when it ends.\n"
    try:
        with _online() as HfApi:
            api = HfApi(token=os.environ.get("HF_TOKEN"))
            _ensure_repo(api, cfg.hub.repo, cfg.hub.get("private", True))
            api.upload_file(
                path_or_fileobj=note.encode(), path_in_repo=f"{cfg.hub.path}/{CHECK}", repo_id=cfg.hub.repo,
                repo_type="model", commit_message=f"{cfg.hub.path}: run started",
            )
    except Exception as e:
        bar = "!" * 100
        print(
            f"{bar}\n[hub] WARNING: the push to {cfg.hub.repo}/{cfg.hub.path} will not work as things stand ({_why(e)}).\n"
            f"[hub] Training continues and the run is kept on disk. Fix: export HF_TOKEN with write access to {cfg.hub.repo}\n"
            f"[hub] (or `hf auth login`), or set hub.repo=<your repo>; if this node has no network, push afterwards with\n"
            f"[hub]   {retry_command(run_dir, cfg.hub.repo, cfg.hub.path, cfg.hub.get('weights', 'latest'))}\n{bar}"
        )
        return False
    print(f"[hub] push check passed: {cfg.hub.repo}/{cfg.hub.path} is writable; the run goes there when it ends")
    return True


def upload_final(cfg, trainer, run_dir):
    """The last step of training when ``hub.enabled``: write a README next to the run's files and push them to
    ``hub.repo`` / ``hub.path``."""
    weights = cfg.hub.get("weights", "latest")
    losses = {k: round(float(v), 5) for k, v in trainer.callback_metrics.items() if "loss" in k}
    readme = "\n".join([
        "---", "tags: [world-model, jepa]", "---",
        f"# {cfg.output_model_name}, seed {cfg.seed}",
        "",
        "Trained by `main_hjepa.py` in H-JEPA. Load `" + f"{cfg.output_model_name}_object.ckpt" + "` with the planning",
        "eval (`python eval.py ... policy=<path to the .ckpt>`); `config.yaml` and `normalizer.pt` belong beside it.",
        "",
        f"- levels: {int(cfg.num_levels)}",
        f"- epochs: {trainer.current_epoch} (step {trainer.global_step})",
        f"- data: `{cfg.data.dataset.name}`",
        f"- final losses: {losses}",
        f"- command: `python {' '.join(sys.argv)}`",
        "",
    ])
    return upload_run(
        run_dir, cfg.hub.repo, cfg.hub.path, cfg.output_model_name, dry_run=cfg.hub.get("dry_run", False),
        readme=readme, weights=weights, private=cfg.hub.get("private", True),
    )


class HubUploadCallback(Callback):
    """Check the push when training starts and push the run when it ends (after the callbacks listed before it,
    so the final model object and the end-of-training evaluations are on disk). Rank 0 only; never raises."""

    def __init__(self, cfg, run_dir):
        super().__init__()
        self.cfg, self.run_dir = cfg, Path(run_dir)

    def on_fit_start(self, trainer, pl_module):
        if trainer.is_global_zero:
            preflight(self.cfg, self.run_dir)

    def on_train_end(self, trainer, pl_module):
        if trainer.is_global_zero:
            upload_final(self.cfg, trainer, self.run_dir)


def main(argv=None):
    """``python hub.py <run dir>``: push a finished run by hand, with the repo and path its config.yaml holds."""
    import argparse

    from omegaconf import OmegaConf

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("run_dir", type=Path, help="the run directory ($HJEPA_HOME/ckpts/<env>/<name>/seed<N>)")
    ap.add_argument("--repo")
    ap.add_argument("--path")
    ap.add_argument("--weights", choices=["all", "latest"])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if not a.run_dir.is_dir():
        ap.error(f"no run directory {a.run_dir}")
    hub, name = {}, None
    if (a.run_dir / "config.yaml").exists():  # only hub.*, output_model_name and seed are read, so no resolver is needed
        saved = OmegaConf.load(a.run_dir / "config.yaml")
        name = saved.get("output_model_name")
        if saved.get("hub") is not None:
            hub = OmegaConf.to_container(saved.hub, resolve=True)
    if name is None:
        finals = [p for p in a.run_dir.glob("*_object.ckpt") if "_epoch_" not in p.name]
        if len(finals) != 1:
            ap.error(f"cannot tell the model name: {len(finals)} final *_object.ckpt files in {a.run_dir}")
        name = finals[0].name[: -len("_object.ckpt")]
    repo, path = a.repo or hub.get("repo"), a.path or hub.get("path")
    if not repo or not path:
        ap.error(f"pass --repo and --path (the run's config.yaml gives repo={repo!r}, path={path!r})")
    url = upload_run(
        a.run_dir, repo, path, name, dry_run=a.dry_run, weights=a.weights or hub.get("weights", "latest"),
        private=hub.get("private", True),
    )
    return 0 if url else 1


if __name__ == "__main__":
    sys.exit(main())
