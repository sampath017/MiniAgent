"""Shared MLflow tracking and phase-versioned HuggingFace / Azure Blob checkpoint sync utilities."""

from __future__ import annotations

import importlib.util
import inspect
import os
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from typing import Any

from src.settings import AZURE_CONTAINER_NAME, MLFLOW_EXPERIMENT_PATH, load_env

_ROOT_DELETE_PATTERNS = [
    "*.safetensors",
    "*.bin",
    "*.json",
    "*.jinja",
    "*.model",
    "*.py",
]


def _has_package(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def configure_mlflow(
    run_name: str,
    *,
    experiment_path: str = MLFLOW_EXPERIMENT_PATH,
    tags: Mapping[str, str] | None = None,
) -> bool:
    """Configure Databricks MLflow tracking when credentials exist; never crash training on missing creds."""
    env = load_env()
    host = env.get("DATABRICKS_HOST", "").strip()
    token = env.get("DATABRICKS_TOKEN", "").strip()
    if not host or not token or "<workspace>" in host or not _has_package("mlflow"):
        return False

    try:
        import mlflow

        os.environ["DATABRICKS_HOST"] = host
        os.environ["DATABRICKS_TOKEN"] = token
        mlflow.set_tracking_uri("databricks")
        mlflow.set_experiment(experiment_path)
        if mlflow.active_run() is None:
            mlflow.start_run(run_name=run_name, tags=dict(tags or {}))
        return True
    except Exception as exc:  # noqa: BLE001 — cloud telemetry must never abort a GPU training job
        print(f"[MLflow] Warning: Databricks logging disabled ({type(exc).__name__}: {exc})", flush=True)
        return False


def log_mlflow_metrics(
    *,
    params: Mapping[str, Any] | None = None,
    metrics: Mapping[str, float | int] | None = None,
    step: int | None = None,
    artifact_paths: Sequence[Path] = (),
) -> None:
    """Log params, metrics, and small manifest files if an MLflow run is active."""
    if not _has_package("mlflow"):
        return
    try:
        import mlflow

        if mlflow.active_run() is None:
            return
        if params:
            clean_params = {k: str(v)[:250] for k, v in params.items()}
            mlflow.log_params(clean_params)
        if metrics:
            numeric_metrics = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
            if numeric_metrics:
                if step is not None:
                    mlflow.log_metrics(numeric_metrics, step=step)
                else:
                    mlflow.log_metrics(numeric_metrics)
        for path in artifact_paths:
            if path.is_file():
                mlflow.log_artifact(str(path))
    except Exception as exc:  # noqa: BLE001
        print(f"[MLflow] Warning: metric log skipped ({type(exc).__name__}: {exc})", flush=True)


def end_mlflow_run() -> None:
    if not _has_package("mlflow"):
        return
    try:
        import mlflow

        if mlflow.active_run() is not None:
            mlflow.end_run()
    except Exception as exc:  # noqa: BLE001
        print(f"[MLflow] Warning: end_run skipped ({type(exc).__name__}: {exc})", flush=True)


def resolve_hf_repo_id(env: Mapping[str, str]) -> str:
    """Return the single canonical HF model repository (e.g. `sampath017/MiniAgent`)."""
    raw = (env.get("HF_REPO_ID") or env.get("HF_REPO_PREFIX") or "").strip().rstrip("/")
    if not raw or "<hf-username>" in raw:
        return ""
    return raw


def resolve_model_source(
    model_ref: str,
    *,
    revision: str | None = None,
    env: Mapping[str, str] | None = None,
) -> str:
    """Return a local model directory path, downloading/caching from HF Hub if `model_ref` is a repo ID."""
    local_candidate = Path(model_ref)
    if local_candidate.exists():
        return str(local_candidate)
    resolved_env = env if env is not None else load_env()
    hf_token = resolved_env.get("HF_TOKEN", "").strip() or None
    if not _has_package("huggingface_hub"):
        return model_ref
    try:
        from huggingface_hub import snapshot_download

        snap_kwargs: dict[str, Any] = {"repo_id": model_ref, "token": hf_token}
        if revision:
            snap_kwargs["revision"] = revision
        return str(snapshot_download(**snap_kwargs))
    except Exception as exc:  # noqa: BLE001
        print(f"[HF Hub] Note: direct model resolution fallback for '{model_ref}' ({type(exc).__name__}: {exc})", flush=True)
        return model_ref


def _get_azure_container_client(
    env: Mapping[str, str],
    *,
    container_name: str = AZURE_CONTAINER_NAME,
) -> Any | None:
    """Build an Azure `ContainerClient` from either a SAS URL or connection string."""
    raw = (env.get("AZURE_STORAGE_SAS_URL") or env.get("AZURE_STORAGE_CONNECTION_STRING") or "").strip()
    if not raw or not _has_package("azure.storage.blob"):
        return None

    from azure.storage.blob import BlobServiceClient, ContainerClient

    if raw.startswith(("https://", "http://")):
        base_url = raw.split("?", 1)[0].rstrip("/")
        if base_url.endswith(f"/{container_name}"):
            return ContainerClient.from_container_url(raw)
        return BlobServiceClient(account_url=raw).get_container_client(container_name)
    return BlobServiceClient.from_connection_string(raw).get_container_client(container_name)


def _upload_blob_fast(container: Any, blob_name: str, file_path: Path, *, max_concurrency: int = 16) -> None:
    """Upload a local file to Azure Blob with parallel block concurrency when supported."""
    sig = inspect.signature(container.upload_blob).parameters
    kwargs: dict[str, Any] = {"name": blob_name, "overwrite": True}
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.values())
    if "max_concurrency" in sig or has_var_kw:
        kwargs["max_concurrency"] = max_concurrency
    with file_path.open("rb") as data:
        container.upload_blob(data=data, **kwargs)


def sync_file_to_azure(
    local_path: Path,
    *,
    phase: str = "phase-2-sft",
    blob_name: str | None = None,
    azure_client_factory: Callable[[Mapping[str, str]], Any] | None = None,
) -> str | None:
    """Upload one manifest or metadata file into Azure `<container>/<phase>/<blob_name>`."""
    if not local_path.is_file():
        return None
    env = load_env()
    try:
        container = (
            azure_client_factory(env)
            if azure_client_factory is not None
            else _get_azure_container_client(env)
        )
        if container is None:
            return None
        target_name = f"{phase.strip('/')}/{(blob_name or local_path.name).lstrip('/')}"
        _upload_blob_fast(container, target_name, local_path)
        return f"azure://{AZURE_CONTAINER_NAME}/{target_name}"
    except Exception as exc:  # noqa: BLE001
        print(f"[Azure Blob] Warning: file upload skipped ({type(exc).__name__}: {exc})", flush=True)
        return None


def _sync_dir_to_hf(
    local_dir: Path,
    *,
    env: Mapping[str, str],
    phase_clean: str,
    tag_clean: str,
    hf_tag: str | None,
    update_hf_main: bool,
    hf_api_cls: Any | None,
) -> dict[str, str]:
    hf_token = env.get("HF_TOKEN", "").strip()
    repo_id = resolve_hf_repo_id(env)
    if not hf_token or not repo_id or (hf_api_cls is None and not _has_package("huggingface_hub")):
        return {}

    uploaded: dict[str, str] = {}
    try:
        if hf_api_cls is None:
            from huggingface_hub import HfApi

            api = HfApi(token=hf_token)
        else:
            api = hf_api_cls(token=hf_token)

        api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
        if phase_clean != "main":
            api.create_branch(repo_id=repo_id, branch=phase_clean, repo_type="model", exist_ok=True)

        commit_msg = f"Release {phase_clean} ({tag_clean})"
        api.upload_folder(
            folder_path=str(local_dir),
            repo_id=repo_id,
            repo_type="model",
            revision=phase_clean,
            ignore_patterns=[".git*", "*.lock"],
            delete_patterns=_ROOT_DELETE_PATTERNS,
            commit_message=commit_msg,
        )
        uploaded["hf"] = f"https://huggingface.co/{repo_id}/tree/{phase_clean}"

        if hf_tag:
            if hasattr(api, "delete_tag"):
                with suppress(Exception):
                    api.delete_tag(repo_id=repo_id, tag=hf_tag, repo_type="model")
            api.create_tag(
                repo_id=repo_id,
                tag=hf_tag,
                revision=phase_clean,
                tag_message=commit_msg,
                repo_type="model",
                exist_ok=True,
            )
            uploaded["hf_tag"] = hf_tag

        if update_hf_main and phase_clean != "main":
            api.upload_folder(
                folder_path=str(local_dir),
                repo_id=repo_id,
                repo_type="model",
                revision="main",
                ignore_patterns=[".git*", "*.lock"],
                delete_patterns=_ROOT_DELETE_PATTERNS,
                commit_message=f"Promote {phase_clean} to main",
            )
            uploaded["hf_main"] = f"https://huggingface.co/{repo_id}/tree/main"
    except Exception as exc:  # noqa: BLE001
        print(f"[HF Hub] Warning: upload skipped ({type(exc).__name__}: {exc})", flush=True)
    return uploaded


def _sync_dir_to_azure(
    local_dir: Path,
    *,
    env: Mapping[str, str],
    phase_clean: str,
    tag_clean: str,
    azure_client_factory: Callable[[Mapping[str, str]], Any] | None,
) -> dict[str, str]:
    try:
        container = (
            azure_client_factory(env)
            if azure_client_factory is not None
            else _get_azure_container_client(env)
        )
        if container is None:
            return {}
        files = [p for p in sorted(local_dir.rglob("*")) if p.is_file()]
        if not files:
            return {}
        pairs = [
            (f"{phase_clean}/{tag_clean}/{fp.relative_to(local_dir).as_posix()}", fp)
            for fp in files
        ]
        if azure_client_factory is not None or len(pairs) == 1:
            for blob_name, fp in pairs:
                _upload_blob_fast(container, blob_name, fp)
        else:
            with ThreadPoolExecutor(max_workers=min(4, len(pairs))) as pool:
                futures = [pool.submit(_upload_blob_fast, container, b, fp) for b, fp in pairs]
                for fut in futures:
                    fut.result()
        return {"azure": f"azure://{AZURE_CONTAINER_NAME}/{phase_clean}/{tag_clean} ({len(pairs)} files)"}
    except Exception as exc:  # noqa: BLE001
        print(f"[Azure Blob] Warning: upload skipped ({type(exc).__name__}: {exc})", flush=True)
        return {}


def sync_checkpoint_to_cloud(
    local_dir: Path,
    *,
    phase: str = "phase-2-sft",
    tag: str = "final",
    hf_tag: str | None = None,
    update_hf_main: bool = True,
    push_hf: bool | None = None,
    push_azure: bool = True,
    hf_api_cls: Any | None = None,
    azure_client_factory: Callable[[Mapping[str, str]], Any] | None = None,
) -> dict[str, str]:
    """Sync checkpoints versioned by phase: Azure stores all epochs/steps; HF stores one final model per phase branch."""
    if not local_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {local_dir}")

    env = load_env()
    phase_clean = phase.strip("/")
    tag_clean = tag.strip("/")
    should_push_hf = (tag_clean in {"final", "promoted"}) if push_hf is None else bool(push_hf)
    uploaded: dict[str, str] = {}

    if should_push_hf and push_azure:
        with ThreadPoolExecutor(max_workers=2) as pool:
            hf_fut = pool.submit(
                _sync_dir_to_hf,
                local_dir,
                env=env,
                phase_clean=phase_clean,
                tag_clean=tag_clean,
                hf_tag=hf_tag,
                update_hf_main=update_hf_main,
                hf_api_cls=hf_api_cls,
            )
            az_fut = pool.submit(
                _sync_dir_to_azure,
                local_dir,
                env=env,
                phase_clean=phase_clean,
                tag_clean=tag_clean,
                azure_client_factory=azure_client_factory,
            )
            uploaded.update(hf_fut.result())
            uploaded.update(az_fut.result())
    elif should_push_hf:
        uploaded.update(
            _sync_dir_to_hf(
                local_dir,
                env=env,
                phase_clean=phase_clean,
                tag_clean=tag_clean,
                hf_tag=hf_tag,
                update_hf_main=update_hf_main,
                hf_api_cls=hf_api_cls,
            )
        )
    elif push_azure:
        uploaded.update(
            _sync_dir_to_azure(
                local_dir,
                env=env,
                phase_clean=phase_clean,
                tag_clean=tag_clean,
                azure_client_factory=azure_client_factory,
            )
        )

    return uploaded
