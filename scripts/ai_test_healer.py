import json
import os
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Literal
import abacusai
from pydantic import BaseModel, Field


class TestDiagnosis(BaseModel):
    classification: Literal["code_bug", "outdated_test", "environment_issue"] = Field(
        description="Si el fallo viene de un bug en el código fuente, un test obsoleto tras refactor, o entorno/dependencias."
    )
    issue_title: str = Field(
        description="Título corto y técnico (máx 70 caracteres) para un GitHub Issue."
    )
    root_cause: str = Field(description="Explicación técnica breve de la causa raíz.")
    target_test_file: str | None = Field(
        default=None, description="Ruta relativa del archivo de test afectado."
    )
    suggested_patch: str | None = Field(
        default=None,
        description="Bloque de código Python corregido si classification == 'outdated_test'.",
    )
    confidence: Literal["high", "medium", "low"]


def set_github_output(name: str, value: str) -> None:
    output_file = os.environ.get("GITHUB_OUTPUT")
    if output_file:
        with open(output_file, "a", encoding="utf-8") as f:
            f.write(f"{name}={value}\n")


def get_failed_tests(junit_path: str) -> str:
    if not Path(junit_path).exists():
        return ""
    tree = ET.parse(junit_path)
    failures = []
    for testcase in tree.findall(".//testcase"):
        failure = testcase.find("failure")
        error = testcase.find("error")
        node = failure if failure is not None else error
        if node is not None:
            failures.append(
                f"Test: {testcase.attrib.get('classname')}.{testcase.attrib.get('name')}\n"
                f"File: {testcase.attrib.get('file', 'unknown')}\n"
                f"Traceback:\n{(node.text or '')[:3000]}"
            )
    return "\n---\n".join(failures[:5])


def get_git_diff() -> str:
    event_name = os.environ.get("GITHUB_EVENT_NAME", "")
    if event_name == "pull_request":
        base_ref = os.environ.get("GITHUB_BASE_REF", "main")
        cmd = ["git", "diff", f"origin/{base_ref}...HEAD", "--", "src/", "tests/"]
    else:
        # En push a main, comparar contra el commit anterior
        cmd = ["git", "diff", "HEAD~1..HEAD", "--", "src/", "tests/"]

    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return result.stdout[:8000]


def clean_json_response(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
        text = "\n".join(lines).strip()
    return text


def call_abacus_with_retries(
    api_key: str, model: str, system_prompt: str, user_prompt: str, retries: int = 3
) -> TestDiagnosis:
    client = abacusai.ApiClient(api_key=api_key)
    last_error: Exception | None = None

    for attempt in range(1, retries + 1):
        try:
            response = client.evaluate_prompt(
                prompt=user_prompt,
                system_message=system_prompt,
                llm_name=model,
                temperature=0.1,
            )
            cleaned = clean_json_response(response.content)
            return TestDiagnosis.model_validate_json(cleaned)
        except Exception as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(2**attempt)  # Backoff: 2s, 4s

    raise RuntimeError(f"AbacusAI falló tras {retries} intentos: {last_error}")


def main() -> None:
    failures_text = get_failed_tests("pytest-report.xml")
    if not failures_text:
        return

    api_key = os.environ.get("ABACUS_API_KEY", "")
    test_model = os.environ.get("TEST_MODEL", "ROUTE_LLM")
    diff_text = get_git_diff()

    system_prompt = (
        "Eres un Ingeniero Senior de QA y Arquitectura en Python. "
        "Responde ÚNICAMENTE con un objeto JSON válido que cumpla este esquema exacto, sin texto adicional:\n"
        f"{json.dumps(TestDiagnosis.model_json_schema())}"
    )

    user_prompt = f"""
    Analiza el fallo de pytest en este repositorio.

    Reglas críticas:
    1. Si el cambio en `src/` introdujo un bug real (ej. romper contratos clínicos FHIR, métricas RAG incorrectas, excepciones no manejadas), clasifica como `code_bug` y NO propongas cambiar el test.
    2. Solo clasifica como `outdated_test` si el `git diff` muestra un refactor intencional de firma, nombre de campo o contrato donde el test anterior quedó desactualizado.

    ### GIT DIFF:
    ```diff
    {diff_text}
    ```

    ### FALLOS DE PYTEST:
    {failures_text}
    """

    try:
        diagnosis = call_abacus_with_retries(api_key, test_model, system_prompt, user_prompt)
    except Exception as exc:
        # Fallback seguro: no rompe el pipeline, genera reporte básico
        md_fallback = (
            "### ⚠️ Fallo en Tests (Análisis IA no disponible)\n"
            f"No se pudo obtener diagnóstico de Abacus.AI (`{test_model}`): `{exc}`\n\n"
            f"```text\n{failures_text[:2500]}\n```"
        )
        Path("healer-report.md").write_text(md_fallback, encoding="utf-8")
        set_github_output("classification", "unknown")
        set_github_output("issue_title", "CI Failure: Pytest failed on main")
        return

    badge = {
        "code_bug": "🚨 Posible Bug en Código Fuente",
        "outdated_test": "🩹 Test Desactualizado (Self-Healing disponible)",
        "environment_issue": "⚙️ Problema de Entorno / Dependencias",
    }[diagnosis.classification]

    md = [
        f"### {badge}",
        f"**Modelo:** `{test_model}` | **Confianza:** `{diagnosis.confidence}`",
        f"\n**Causa raíz:** {diagnosis.root_cause}\n",
    ]

    if diagnosis.classification == "outdated_test" and diagnosis.suggested_patch:
        md.append(f"**Archivo afectado:** `{diagnosis.target_test_file}`")
        md.append("```python\n" + diagnosis.suggested_patch + "\n```")

    Path("healer-report.md").write_text("\n".join(md), encoding="utf-8")
    set_github_output("classification", diagnosis.classification)
    set_github_output("confidence", diagnosis.confidence)
    set_github_output("issue_title", f"[AI Triage] {diagnosis.issue_title}")


if __name__ == "__main__":
    main()