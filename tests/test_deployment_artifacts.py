"""Guardrails for the container and Kubernetes deployment artifacts.

These tests read the deployment files as text so they run without Docker or PyYAML.
They protect the hardening defaults (non-root, health probes, no baked-in secrets).
"""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def test_dockerfile_is_multi_stage_and_runs_as_non_root():
    dockerfile = _read("Dockerfile")
    assert dockerfile.count("FROM ") >= 2, "se espera build multi-stage"
    assert "USER app:app" in dockerfile
    assert "USER root" not in dockerfile
    assert "HEALTHCHECK" in dockerfile and "/healthz" in dockerfile


def test_dockerfile_does_not_bake_secrets_or_env_files():
    dockerfile = _read("Dockerfile")
    for forbidden in ("API_KEY=", "COPY .env", "ADD .env"):
        assert forbidden not in dockerfile
    dockerignore = _read(".dockerignore").splitlines()
    assert ".env" in dockerignore
    assert "!.env.example" in dockerignore


def test_compose_uses_env_interpolation_not_literal_secrets():
    compose = _read("docker-compose.yml")
    assert "env_file:" in compose
    for line in compose.splitlines():
        stripped = line.strip()
        if stripped.endswith("_API_KEY:") or "_API_KEY:" in stripped:
            assert "${" in stripped or stripped.endswith("''"), f"secreto literal en compose: {stripped}"
    assert "read_only: true" in compose
    assert "no-new-privileges:true" in compose


@pytest.mark.parametrize("probe", ["livenessProbe", "readinessProbe", "startupProbe"])
def test_kubernetes_deployment_defines_probes(probe: str):
    manifest = _read("deploy/kubernetes/deployment.yaml")
    assert probe in manifest


def test_kubernetes_deployment_hardening():
    manifest = _read("deploy/kubernetes/deployment.yaml")
    assert "runAsNonRoot: true" in manifest
    assert "readOnlyRootFilesystem: true" in manifest
    assert 'drop: ["ALL"]' in manifest
    assert "allowPrivilegeEscalation: false" in manifest
    assert "kind: PodDisruptionBudget" in manifest


def test_kubernetes_secret_file_contains_no_real_keys():
    secret = _read("deploy/kubernetes/secret.example.yaml")
    assert "REPLACE_ME" in secret
