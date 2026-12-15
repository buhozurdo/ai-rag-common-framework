import json

from common_framework.governance.audit import GENESIS_HASH, AuditLedger, sha256_hex


def test_first_entry_links_to_genesis_and_chain_verifies():
    ledger = AuditLedger()
    first = ledger.record("tool_call", "agent-1", {"tool": "search"})
    second = ledger.record("tool_call", "agent-1", {"tool": "fetch"})

    assert first.prev_hash == GENESIS_HASH
    assert second.prev_hash == first.entry_hash
    assert ledger.verify() is True


def test_prompt_is_stored_only_as_digest():
    ledger = AuditLedger()
    entry = ledger.record("llm_call", "agent-1", prompt="secret prompt")

    assert "secret prompt" not in entry.model_dump_json()
    assert entry.details["prompt_sha256"] == sha256_hex("secret prompt")


def test_tampering_with_entry_is_detected():
    ledger = AuditLedger()
    ledger.record("tool_call", "agent-1", {"tool": "search"})
    ledger.record("tool_call", "agent-1", {"tool": "fetch"})

    ledger._entries[0] = ledger._entries[0].model_copy(
        update={"details": {"tool": "delete_everything"}}
    )
    assert ledger.verify() is False


def test_deleting_entry_is_detected():
    ledger = AuditLedger()
    for name in ("a", "b", "c"):
        ledger.record("tool_call", "agent-1", {"tool": name})

    del ledger._entries[1]
    assert ledger.verify() is False


def test_persisted_ledger_reloads_and_verifies(tmp_path):
    path = tmp_path / "audit" / "ledger.jsonl"
    ledger = AuditLedger(path)
    ledger.record("tool_call", "agent-1", {"tool": "search"})
    ledger.record("tool_call", "agent-2", {"tool": "fetch"})

    reloaded = AuditLedger(path)
    assert len(reloaded) == 2
    assert reloaded.verify() is True


def test_tampered_file_is_rejected_on_load(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger = AuditLedger(path)
    ledger.record("tool_call", "agent-1", {"tool": "search"})
    ledger.record("tool_call", "agent-1", {"tool": "fetch"})

    lines = path.read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[0])
    record["details"]["tool"] = "tampered"
    lines[0] = json.dumps(record)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    try:
        AuditLedger(path)
    except ValueError:
        return
    raise AssertionError("tampered ledger file was accepted")
