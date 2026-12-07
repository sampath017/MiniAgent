"""CPU unit tests for single-repo HF phase versioning and Azure Blob checkpoint archiving."""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

from src.training.artifacts import (
    log_mlflow_metrics,
    resolve_hf_repo_id,
    sync_checkpoint_to_cloud,
    sync_file_to_azure,
)


class _FakeHfApi:
    instances: ClassVar[list[_FakeHfApi]] = []

    def __init__(self, *, token: str) -> None:
        self.token = token
        self.repos: list[tuple[str, str | None, bool]] = []
        self.branches: list[tuple[str, str]] = []
        self.tags: list[tuple[str, str, str | None]] = []
        self.uploads: list[dict[str, Any]] = []
        _FakeHfApi.instances.append(self)

    def create_repo(
        self, repo_id: str, *, repo_type: str | None = None, private: bool | None = None, exist_ok: bool = False
    ) -> None:
        self.repos.append((repo_id, repo_type, bool(private)))

    def create_branch(
        self, repo_id: str, *, branch: str, repo_type: str | None = None, exist_ok: bool = False
    ) -> None:
        del repo_type, exist_ok
        self.branches.append((repo_id, branch))

    def upload_folder(self, **kwargs: Any) -> None:
        self.uploads.append(kwargs)

    def create_tag(
        self,
        repo_id: str,
        *,
        tag: str,
        revision: str | None = None,
        tag_message: str | None = None,
        repo_type: str | None = None,
        exist_ok: bool = False,
    ) -> None:
        del tag_message, repo_type, exist_ok
        self.tags.append((repo_id, tag, revision))


class _FakeContainerClient:
    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}

    def upload_blob(self, *, name: str, data: Any, overwrite: bool = False) -> None:
        del overwrite
        self.blobs[name] = data.read()


def test_resolve_hf_repo_id() -> None:
    assert resolve_hf_repo_id({"HF_REPO_PREFIX": "sampath017/MiniAgent/"}) == "sampath017/MiniAgent"
    assert resolve_hf_repo_id({"HF_REPO_ID": "sampath017/MiniAgent", "HF_REPO_PREFIX": "other"}) == "sampath017/MiniAgent"
    assert resolve_hf_repo_id({"HF_REPO_PREFIX": "<hf-username>/MiniAgent"}) == ""


def test_sync_intermediate_vs_final_checkpoint(tmp_path: Path, monkeypatch: Any) -> None:
    _FakeHfApi.instances.clear()
    monkeypatch.delenv("HF_REPO_ID", raising=False)
    monkeypatch.setenv("HF_TOKEN", "hf_test_tok")
    monkeypatch.setenv("HF_REPO_PREFIX", "sampath017/MiniAgent")

    ckpt_dir = tmp_path / "epoch-1"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text("{}", encoding="utf-8")
    (ckpt_dir / "model.safetensors").write_bytes(b"weights")

    azure_client = _FakeContainerClient()
    res_epoch = sync_checkpoint_to_cloud(
        ckpt_dir,
        phase="phase-2-sft",
        tag="epoch-1",
        hf_api_cls=_FakeHfApi,
        azure_client_factory=lambda _env: azure_client,
    )
    assert "hf" not in res_epoch
    assert res_epoch["azure"].startswith("azure://miniagent/phase-2-sft/epoch-1 (2 files)")
    assert sorted(azure_client.blobs.keys()) == [
        "phase-2-sft/epoch-1/config.json",
        "phase-2-sft/epoch-1/model.safetensors",
    ]
    assert not _FakeHfApi.instances

    res_final = sync_checkpoint_to_cloud(
        ckpt_dir,
        phase="phase-2-sft",
        tag="final",
        hf_tag="v0.2-sft",
        update_hf_main=True,
        hf_api_cls=_FakeHfApi,
        azure_client_factory=lambda _env: azure_client,
    )
    assert res_final["hf"] == "https://huggingface.co/sampath017/MiniAgent/tree/phase-2-sft"
    assert res_final["hf_tag"] == "v0.2-sft"
    assert res_final["hf_main"] == "https://huggingface.co/sampath017/MiniAgent/tree/main"
    assert "azure://miniagent/phase-2-sft/final (2 files)" == res_final["azure"]

    api = _FakeHfApi.instances[0]
    assert api.repos == [("sampath017/MiniAgent", "model", True)]
    assert api.branches == [("sampath017/MiniAgent", "phase-2-sft")]
    assert api.tags == [("sampath017/MiniAgent", "v0.2-sft", "phase-2-sft")]
    assert [u["revision"] for u in api.uploads] == ["phase-2-sft", "main"]
    assert all("path_in_repo" not in u for u in api.uploads)

    manifest = tmp_path / "sft_full.json"
    manifest.write_text('{"ok": true}\n', encoding="utf-8")
    blob_uri = sync_file_to_azure(
        manifest,
        phase="phase-2-sft",
        azure_client_factory=lambda _env: azure_client,
    )
    assert blob_uri == "azure://miniagent/phase-2-sft/sft_full.json"
    assert "phase-2-sft/sft_full.json" in azure_client.blobs


def test_log_mlflow_metrics_supports_step(monkeypatch: Any) -> None:
    import sys
    import types

    calls: list[tuple[dict[str, float], int | None]] = []

    fake_mlflow = types.SimpleNamespace(
        active_run=lambda: object(),
        log_params=lambda _p: None,
        log_metrics=lambda m, step=None: calls.append((dict(m), step)),
        log_artifact=lambda _p: None,
    )
    monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
    monkeypatch.setattr("src.training.artifacts._has_package", lambda name: name == "mlflow")

    log_mlflow_metrics(metrics={"probe_sp_acc": 1.0, "probe_sp_loss": 0.0003}, step=20)
    assert calls == [({"probe_sp_acc": 1.0, "probe_sp_loss": 0.0003}, 20)]
