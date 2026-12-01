"""Tests for StateGraph HITL interrupt sentinels (FEAT-51)."""

from __future__ import annotations

import pytest

from common_framework.agents.checkpoints import SQLiteCheckpointSaver
from common_framework.agents.workflow import END, START, StateGraph


def _graph(**kw) -> tuple[StateGraph, list[str]]:
    calls: list[str] = []

    def mk(name: str):
        def fn(state):
            calls.append(name)
            return {name: True, "trail": state.get("trail", []) + [name]}
        return fn

    g = StateGraph(**kw)
    for n in ("a", "b", "c"):
        g.add_node(n, mk(n))
    g.add_edge(START, "a").add_edge("a", "b").add_edge("b", "c").add_edge("c", END)
    return g, calls


@pytest.mark.asyncio
async def test_interrupt_before_pauses_and_resumes():
    g, calls = _graph(interrupt_before=["b"])
    saver = SQLiteCheckpointSaver()
    r1 = await g.run(checkpointer=saver, thread_id="t1")
    assert r1.interrupted and r1.interrupt_type == "before" and r1.interrupted_at == "b"
    assert not r1.completed and calls == ["a"]
    assert "__interrupt__" not in r1.state

    r2 = await g.run(checkpointer=saver, thread_id="t1")
    assert r2.completed and not r2.interrupted
    assert calls == ["a", "b", "c"]  # 'a' is not re-executed, 'b' not re-interrupted
    assert r2.state["trail"] == ["a", "b", "c"]
    assert "__interrupt__" not in r2.state


@pytest.mark.asyncio
async def test_interrupt_after_pauses_and_resumes_with_state_edit():
    g, calls = _graph(interrupt_after=["a"])
    saver = SQLiteCheckpointSaver()
    r1 = await g.run(checkpointer=saver, thread_id="t2")
    assert r1.interrupted and r1.interrupt_type == "after" and r1.interrupted_at == "a"
    assert calls == ["a"]

    r2 = await g.run(initial_state={"approved": True}, checkpointer=saver, thread_id="t2")
    assert r2.completed and calls == ["a", "b", "c"]
    assert r2.state["approved"] is True


@pytest.mark.asyncio
async def test_resume_from_new_instance_and_step_ordering():
    saver = SQLiteCheckpointSaver()
    g1, _ = _graph(interrupt_before=["b", "c"])
    r1 = await g1.run(checkpointer=saver, thread_id="t3")
    assert r1.interrupted_at == "b"
    r2 = await g1.run(checkpointer=saver, thread_id="t3")
    assert r2.interrupted_at == "c"
    r3 = await g1.run(checkpointer=saver, thread_id="t3")
    assert r3.completed
    steps = [c.step for c in saver.list("t3")]
    assert steps == sorted(steps)
    assert saver.get("t3").node == "c" and "__interrupt__" not in saver.get("t3").state


@pytest.mark.asyncio
async def test_generated_thread_id_returned():
    g, _ = _graph(interrupt_before=["c"])
    saver = SQLiteCheckpointSaver()
    r1 = await g.run(checkpointer=saver)
    assert r1.thread_id
    r2 = await g.run(checkpointer=saver, thread_id=r1.thread_id)
    assert r2.completed


@pytest.mark.asyncio
async def test_interrupt_after_last_node_completes():
    g, _ = _graph(interrupt_after=["c"])
    r = await g.run(checkpointer=SQLiteCheckpointSaver(), thread_id="t4")
    assert r.completed and not r.interrupted


@pytest.mark.asyncio
async def test_requires_checkpointer_and_valid_nodes():
    g, _ = _graph(interrupt_before=["b"])
    with pytest.raises(ValueError, match="checkpointer"):
        await g.run()
    g2, _ = _graph(interrupt_after=["nope"])
    with pytest.raises(ValueError, match="nope"):
        await g2.run(checkpointer=SQLiteCheckpointSaver())


def test_run_sync_interrupt():
    g, calls = _graph(interrupt_before=["b"])
    saver = SQLiteCheckpointSaver()
    assert g.run_sync(checkpointer=saver, thread_id="t5").interrupted
    assert g.run_sync(checkpointer=saver, thread_id="t5").completed
    assert calls == ["a", "b", "c"]
