"""Comprehensive pytest suite for Noema's CI-clean ML & Neuro-Symbolic upgrades."""

from __future__ import annotations

import ast
import importlib
import itertools
import json
import math
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import pytest

from noema.llm.router_bandit import BudgetExceededError, LinUCBModelRouter, ModelArm, TaskContext
from noema.memory.hybrid_retriever import (
    FailurePattern,
    HybridCognitiveMemory,
    MemoryRecord,
    epoch_to_utc,
)
from noema.memory.store import MemoryStore, SemanticMemory
from noema.neurosymbolic.cegis_mutator import (
    Z3_AVAILABLE,
    ASTContractMutator,
    VerifierGuidedMCTS,
    Z3CEGISVerifier,
    run_static_ast_gate,
)
from noema.training.rlvr_pipeline import (
    JudgeCalibrator,
    RLVRDatasetBuilder,
    TraceRollout,
    compute_verifiable_reward,
)

if TYPE_CHECKING:
    from pathlib import Path


def _ast_has_positive_divisor_guard(code: str) -> tuple[bool, str]:
    """Pure AST test helper (zero exec) validating safe_ratio guards."""
    st = run_static_ast_gate(code)
    if not st.ok:
        return False, "AST_FAIL"
    tree = ast.parse(code)
    has_guard = any(
        isinstance(node, ast.If)
        and isinstance(node.test, ast.Compare)
        and isinstance(node.test.left, ast.Name)
        and node.test.left.id == "b"
        and len(node.test.ops) == 1
        and isinstance(node.test.ops[0], ast.LtE)
        and len(node.test.comparators) == 1
        and isinstance(node.test.comparators[0], ast.Constant)
        and node.test.comparators[0].value == 0
        for node in ast.walk(tree)
    )
    has_div = any(
        isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div) for node in ast.walk(tree)
    )
    if not has_guard:
        return False, "UNSAT: divisor=0 not guarded"
    if not has_div:
        return False, "UNSAT: division operator missing"
    return True, "SAT"


def test_static_ast_gate_allows_valid_python_and_blocks_indirect_exec() -> None:
    valid = (
        "def parse_items(items):\n"
        "    fn = lambda v: v + 1\n"
        "    out = [fn(x) for x in items]\n"
        "    try:\n"
        "        match out:\n"
        "            case [first, *rest]:\n"
        "                return first + len(rest)\n"
        "    except ValueError as err:\n"
        "        return len(str(err))\n"
        "    return 0\n"
    )
    assert run_static_ast_gate(valid).ok

    for bad in (
        "def f(x):\n    return eval(unknown_var)\n",
        "import builtins\ndef f(s):\n    return builtins.exec(s)\n",
        "import os\ndef f(c):\n    return os.system(c)\n",
        "import subprocess\ndef f(c):\n    return subprocess.run(c, shell=True)\n",
        "import builtins\ndef f():\n    return getattr(builtins, 'exec')\n",
    ):
        assert not run_static_ast_gate(bad).ok


def test_ast_mutator_rejects_broken_and_weak_verifiers() -> None:
    src = (
        "def safe_ratio(a: int, b: int) -> float:\n"
        "    if b <= 0:\n"
        "        raise ValueError('b must be > 0')\n"
        "    return a / b\n"
    )
    mutator = ASTContractMutator()

    weak = mutator.evaluate_contract_strength(src, lambda _code: True, min_kill_score=0.80)
    assert weak.baseline_passed
    assert weak.mutation_kill_score == 0.0
    assert not weak.passed

    always_false = mutator.evaluate_contract_strength(src, lambda _code: False, min_kill_score=0.80)
    assert not always_false.baseline_passed
    assert always_false.mutation_kill_score == 0.0
    assert not always_false.passed

    def broken_verifier(_code: str) -> bool:
        raise RuntimeError("broken solver")

    broken = mutator.evaluate_contract_strength(src, broken_verifier, min_kill_score=0.80)
    assert not broken.baseline_passed
    assert broken.verifier_errors >= 1
    assert broken.mutation_kill_score == 0.0
    assert not broken.passed

    strong = mutator.evaluate_contract_strength(
        src,
        lambda c: _ast_has_positive_divisor_guard(c)[0],
        min_kill_score=0.80,
    )
    assert strong.baseline_passed
    assert strong.verifier_errors == 0
    assert strong.passed
    assert strong.mutation_kill_score == 1.0


def test_mcts_cegis_repairs_buggy_seed_and_verifies_mks() -> None:
    buggy = "def ratio(a, b):\n    return a / b\n"
    fixed = "def ratio(a, b):\n    if b <= 0:\n        raise ValueError('b<=0')\n    return a / b\n"

    engine = VerifierGuidedMCTS(min_mks=0.80)
    result = engine.search(
        task="safe ratio",
        initial_code=buggy,
        propose_fn=lambda _t, _c, _fb: [fixed],
        verify_fn=_ast_has_positive_divisor_guard,
        max_rollouts=5,
    )
    assert result.verified
    assert result.cegis_repairs >= 1
    assert result.mutation_kill_score >= 0.80


def test_z3_cegis_fail_closed_or_unsat_core() -> None:
    verifier = Z3CEGISVerifier(fail_closed=True)
    if not Z3_AVAILABLE:
        fb = verifier.verify_named_constraints({"c1": object()})
        assert fb.verdict == "FAIL_CLOSED"
        assert not fb.is_sat
    else:
        z3 = importlib.import_module("z3")
        x = z3.Int("x")
        fb = verifier.verify_named_constraints({"c_pos": x > 10, "c_neg": x < 0})
        assert fb.verdict == "UNSAT"
        assert set(fb.unsat_core) == {"c_pos", "c_neg"}


def test_z3_cegis_counterexample_not_shadowed_by_tracking_literal() -> None:
    """SAT counterexample must report the variable's value, not the assert_and_track
    tracking literal sharing its name (regression: model.decls()-by-name shadowing)."""
    if not Z3_AVAILABLE:
        pytest.skip("z3-solver not installed")
    z3 = importlib.import_module("z3")
    x = z3.Int("x")
    verifier = Z3CEGISVerifier(fail_closed=True)
    # Label "x" collides with the Int variable name "x".
    fb = verifier.verify_named_constraints({"x": x > 5, "upper": x < 100})
    assert fb.verdict == "SAT"
    value = fb.counterexample["x"]
    assert value not in ("True", "False"), (
        f"tracking literal shadowed variable: {fb.counterexample}"
    )
    assert value.lstrip("-").isdigit(), f"expected integer assignment, got {value!r}"
    assert 5 < int(value) < 100


def test_linucb_cost_sensitivity_budget_fail_closed_and_load_validation(tmp_path: Path) -> None:
    arms = (
        ModelArm("local-lora", "ollama", "qwen-7b-lora", 0.0002, 0.7, is_local=True),
        ModelArm("frontier-expensive", "openai", "gpt-4o", 0.0500, 0.7, is_local=False),
    )
    ctx = TaskContext(
        prompt_tokens=1000,
        tag_count=2,
        domain_modules_count=1,
        complexity_level="simple",
    )

    router = LinUCBModelRouter(arms, alpha=0.0, cost_weight=15.0, latency_weight=0.0)
    for _ in range(10):
        router.record_outcome("local-lora", ctx, verified_pass=True, actual_cost_usd=0.0004)
        router.record_outcome("frontier-expensive", ctx, verified_pass=True, actual_cost_usd=0.1)
    assert router.select_arm(ctx).arm.arm_id == "local-lora"

    zero_cost_router = LinUCBModelRouter(arms, alpha=0.0, cost_weight=0.0, latency_weight=0.0)
    assert zero_cost_router.select_arm(ctx).arm.arm_id == "frontier-expensive"

    with pytest.raises(BudgetExceededError):
        router.select_arm(ctx, budget_remaining_usd=0.00001)

    save_path = tmp_path / "router_state.json"
    router.save(save_path)
    restored = LinUCBModelRouter.load(save_path)
    assert restored.select_arm(ctx).arm.arm_id == "local-lora"

    corrupted = json.loads(save_path.read_text(encoding="utf-8"))
    corrupted["states"]["local-lora"]["b"] = [1.0, 2.0]
    bad_path = tmp_path / "bad_state.json"
    bad_path.write_text(json.dumps(corrupted), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid b vector"):
        LinUCBModelRouter.load(bad_path)


def test_hybrid_bitemporal_memory_strict_supersede_and_non_destructive_retention() -> None:
    mem = HybridCognitiveMemory()
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    t1 = t0 + timedelta(days=5)
    t_far = t0 + timedelta(days=365)

    mem.add(
        MemoryRecord(
            record_id="cfg_old",
            content="PaymentGateway timeout is 5 seconds",
            valid_from=t0,
        )
    )
    mem.supersede(
        "cfg_old",
        MemoryRecord(
            record_id="cfg_new",
            content="PaymentGateway timeout is 30 seconds after retry storm fix",
        ),
        at_time=t1,
    )

    with pytest.raises(KeyError, match="nonexistent_id"):
        mem.supersede(
            "nonexistent_id",
            MemoryRecord(record_id="cfg_x", content="orphan"),
            at_time=t1,
        )

    # Even 1 year later, valid semantic facts are NOT silently erased (default min_retention=0.0)
    hits = mem.retrieve("PaymentGateway timeout seconds", top_k=5, at_time=t_far)
    hit_ids = [h.record.record_id for h in hits]
    assert "cfg_new" in hit_ids
    assert "cfg_old" not in hit_ids

    mem.index_failure_fix(
        FailurePattern(
            pattern_id="fix_div0",
            error_signature="ZeroDivisionError in quota_router.py",
            unsat_core=("c_nonzero_divisor",),
            verified_patch_diff="if divisor <= 0: raise ValueError()",
            z3_contract="(assert (> divisor 0))",
        )
    )
    found = mem.lookup_similar_failures("ZeroDivisionError quota_router", ("c_nonzero_divisor",))
    assert len(found) == 1
    assert found[0][0].pattern_id == "fix_div0"


def _hit_ids(hits) -> set[str]:
    return {hit.record.record_id for hit in hits}


def _view_state(store, suffix: str) -> str:
    """Why a row is missing, in the units the validity filter actually uses.

    The rebuild is deterministic (list-ordered ids, stable sorts), so a missing row is either
    absent from the view or filtered by ``is_valid_at`` — two different defects that a bare id
    list cannot separate. The filter runs at the instant the retrieval takes, not the instant this
    message is built, and those two instants are the same order as the effect being diagnosed, so
    the verdict is bracketed instead of pinned to one clock reading. Measured on Windows with the
    retrieval clock monkeypatched: the stamp-to-read gap in these tests is 1.5-2.5 ms, a clock 5 ms
    behind still finds the row and a clock 50 ms behind drops it — which is what a backward
    wall-clock step between write and read does.
    """
    now = datetime.now(UTC)
    record = next(
        (rec for rid, rec in store.hybrid_memory()._records.items() if rid.endswith(suffix)),  # noqa: SLF001
        None,
    )
    if record is None:
        return f"row *{suffix} is not in the view"
    probes = {
        "now-50ms": now - timedelta(milliseconds=50),
        "now": now,
        "now+50ms": now + timedelta(milliseconds=50),
    }
    bracket = " ".join(f"valid_at({k})={record.is_valid_at(v)}" for k, v in probes.items())
    return (
        f"row {record.record_id} valid_from={record.valid_from.isoformat()} "
        f"read_now={now.isoformat()} "
        f"age_ms={(now - record.valid_from).total_seconds() * 1000:.3f} {bracket} "
        "— absent from the view means a stale cache, present with a false bracket means the "
        "retrieval clock read at or before valid_from"
    )


def test_store_hybrid_view_follows_tier_mutations(tmp_path) -> None:
    store = MemoryStore(persist_dir=str(tmp_path / "mem"), auto_save=False)
    fact = store.learn_fact(topic="billing", fact="Idempotency keys are mandatory for payments")
    assert any(
        rid.endswith(fact.id)
        for rid in _hit_ids(store.search_hybrid("idempotency payments", top_k=5))
    ), f"the view never picked up a fact added after it was built; {_view_state(store, fact.id)}"

    episode = store.record_episode(
        task_description="Rotate the signing key",
        solution_summary="vault rotation",
        outcome="success",
    )
    assert any(
        rid.endswith(episode.id)
        for rid in _hit_ids(store.search_hybrid("signing key rotation", top_k=5))
    ), f"a cached view survived a tier mutation; {_view_state(store, episode.id)}"

    procedure = store.store_procedure(
        procedure_name="canary rollout", steps=["bake", "promote", "verify"]
    )
    assert any(
        rid.endswith(procedure.id)
        for rid in _hit_ids(store.search_hybrid("canary bake promote", top_k=5))
    ), f"a cached view survived a procedure mutation; {_view_state(store, procedure.id)}"


def test_write_clock_ahead_of_read_clock_keeps_new_rows_visible(tmp_path, monkeypatch) -> None:
    """A row must not be judged "not yet valid" by a clock that reads behind its own stamp.

    ``_hybrid_records`` derives ``valid_from`` from the store's epoch stamps while
    ``retrieve`` samples ``datetime.now(UTC)``. ``time.time()`` on Windows moves in 15.625 ms
    ticks (``time.get_clock_info("time").resolution == 0.015625``) and is not ordered against
    ``datetime.now(UTC)``: 50 000 back-to-back pairs of ``epoch_to_utc(time.time())`` then
    ``datetime.now(UTC)`` left the stamp ahead of the later read in 1 290 of them, by exactly
    1 us — the same 1 us as ``age_ms=-0.001`` in run 47373522692, where a fact written two
    lines earlier was filtered out by ``is_valid_at``. One clock must serve both sides.
    """
    store = MemoryStore(persist_dir=str(tmp_path / "mem"), auto_save=False)
    leading = datetime.now(UTC).timestamp() + 0.015625
    monkeypatch.setattr("noema.memory.store.time.time", lambda: leading)
    fact = store.learn_fact(topic="billing", fact="Retry budgets are capped at three attempts")
    episode = store.record_episode(
        task_description="Flush the write queue",
        solution_summary="drain and ack",
        outcome="success",
    )
    replacement = store.supersede_fact(fact.id, topic="billing", fact="Retry budgets are capped")
    monkeypatch.undo()

    fact_hits = _hit_ids(store.search_hybrid("retry budget capped", top_k=5))
    assert any(rid.endswith(replacement.id) for rid in fact_hits), (
        f"the write clock led the read clock by one tick; {_view_state(store, replacement.id)}"
    )
    episode_hits = _hit_ids(store.search_hybrid("write queue drain ack", top_k=5))
    assert any(rid.endswith(episode.id) for rid in episode_hits), (
        f"an episode stamped ahead of the read clock vanished; {_view_state(store, episode.id)}"
    )


def test_store_hybrid_view_drops_what_a_mutation_removed(tmp_path) -> None:
    store = MemoryStore(persist_dir=str(tmp_path / "mem"), auto_save=False)
    gone = store.learn_fact(topic="cache", fact="Redis evicts under memory pressure")
    assert store.search_hybrid("redis eviction cache", top_k=5)
    store.semantic = []

    assert store.search_hybrid("redis eviction cache", top_k=5) == []
    assert not any(rid.endswith(gone.id) for rid in _hit_ids(store.search_hybrid("redis", top_k=5)))


_COARSE_TICK = 1_795_186_342.0368645


class _CoarseClock(datetime):
    """A clock whose next reading is still the tick the fact was written on."""

    @classmethod
    def now(cls, tz=None):  # type: ignore[override]
        return datetime.fromtimestamp(math.floor(_COARSE_TICK * 1_000_000) / 1_000_000, tz)


def test_epoch_to_utc_floors_the_sub_microsecond_tail() -> None:
    # A projection must never be later than the reading it came from: rounding the
    # tail up would put valid_from one microsecond ahead of the next clock read.
    assert epoch_to_utc(_COARSE_TICK).microsecond == 36864
    for raw in (_COARSE_TICK, 1.9999999, 0.0000005, 1_795_186_342.0368650):
        assert epoch_to_utc(raw) <= datetime.fromtimestamp(raw, UTC)


def test_fact_written_on_a_coarse_tick_is_retrievable(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("noema.memory.hybrid_retriever.datetime", _CoarseClock)
    store = MemoryStore(persist_dir=str(tmp_path / "mem"), auto_save=False)
    store.semantic.append(
        SemanticMemory(
            topic="cache", fact="Redis evicts under memory pressure", valid_from=_COARSE_TICK
        )
    )
    # The clock has not moved off the tick the fact was written on. Rounding the
    # sub-microsecond tail of that reading up made valid_from one microsecond ahead
    # of now, so the fact was projected as not yet valid and retrieval returned [].
    assert store.search_hybrid("redis eviction cache", top_k=5), (
        "a fact written on the current tick was projected as not yet valid"
    )


def test_search_hybrid_honours_bitemporal_validity(tmp_path, monkeypatch) -> None:
    store = MemoryStore(persist_dir=str(tmp_path / "mem"), auto_save=False)
    now = 1_000_000.0
    # A clock that cannot return the same reading twice. Windows' clock can be
    # ~0.5-15 ms coarse, so two real reads inside one call often land on the same
    # tick — and a second, accidental reading would then satisfy the assertion.
    ticks = iter(itertools.count(now))
    monkeypatch.setattr("noema.memory.store.time.time", lambda: next(ticks))
    old = store.learn_fact(topic="rate limit", fact="Rate limit is 100 requests per minute")
    old.valid_from = now - 3600
    new = store.supersede_fact(
        old.id, topic="rate limit", fact="Rate limit is 500 requests per minute"
    )
    # Exact, not approx: at epoch magnitude pytest.approx's default relative
    # tolerance is minutes wide, which would not notice two separate clock reads.
    assert new.valid_from == old.superseded_at
    assert new.supersedes == old.id

    current = _hit_ids(store.search_hybrid("rate limit requests minute", top_k=10))
    assert any(rid.endswith(new.id) for rid in current)
    assert not any(rid.endswith(old.id) for rid in current), "a superseded fact is still current"

    historical = _hit_ids(
        store.search_hybrid(
            "rate limit requests minute",
            top_k=10,
            at_time=datetime.fromtimestamp(now - 1800, UTC),
        )
    )
    assert any(rid.endswith(old.id) for rid in historical), "history lost the fact it replaced"
    assert not any(rid.endswith(new.id) for rid in historical), (
        "a fact that starts later is visible in the past"
    )


def test_index_failure_fix_persists_and_answers_similar_signatures(tmp_path) -> None:
    store = MemoryStore(persist_dir=str(tmp_path / "mem"), auto_save=False)
    pattern = FailurePattern(
        pattern_id="div0",
        error_signature="ZeroDivisionError in quota_router.py",
        unsat_core=("c_nonzero_divisor",),
        verified_patch_diff="if divisor <= 0: raise ValueError()",
        z3_contract="(assert (> divisor 0))",
    )
    store.index_failure_fix(pattern)
    store.save()

    reopened = MemoryStore(persist_dir=str(tmp_path / "mem"), auto_save=False)
    assert [fix.pattern_id for fix in reopened.failures] == ["div0"]
    found = reopened.lookup_similar_failures(
        "ZeroDivisionError quota_router", ("c_nonzero_divisor",)
    )
    assert found and found[0][0].pattern_id == "div0"
    assert reopened.stats()["failure_fix_count"] == 1

    reopened.index_failure_fix(replace(pattern, verified_patch_diff="if divisor < 1: raise()"))
    live = reopened.lookup_similar_failures(
        "ZeroDivisionError quota_router", ("c_nonzero_divisor",)
    )
    assert live[0][0].verified_patch_diff == "if divisor < 1: raise()", (
        "the cached view kept answering with the patch it had already replaced"
    )
    reopened.save()
    again = MemoryStore(persist_dir=str(tmp_path / "mem"), auto_save=False)
    assert len(again.failures) == 1, "re-indexing one pattern duplicated it"
    assert again.failures[0].verified_patch_diff == "if divisor < 1: raise()"


def test_hybrid_view_follows_content_reloaded_under_the_same_ids(tmp_path) -> None:
    """A pod that edits a row in place keeps its id: only the content changed."""
    store = MemoryStore(persist_dir=str(tmp_path / "mem"), auto_save=False)
    store.learn_fact(topic="rate limit", fact="Rate limit is 100 requests per minute")
    store.save()
    assert any("100 requests" in hit.record.content for hit in store.search_hybrid("rate limit"))

    other = MemoryStore(persist_dir=str(tmp_path / "mem"), auto_save=False)
    other.semantic[0].fact = "Rate limit is 5000 requests per minute"
    other.save()

    store._load()
    contents = [hit.record.content for hit in store.search_hybrid("rate limit", top_k=10)]
    assert any("5000 requests" in text for text in contents)
    assert not any("100 requests" in text for text in contents), (
        "the view was rebuilt from ids that never changed, not from content"
    )


def test_supersede_fact_strictness_and_corrupt_failure_rows(tmp_path) -> None:
    store = MemoryStore(persist_dir=str(tmp_path / "mem"), auto_save=False)
    with pytest.raises(KeyError, match="unknown semantic id"):
        store.supersede_fact("missing", topic="cache", fact="Redis TTL is 60 seconds")
    assert len(store.semantic) == 0, "a rejected supersede still wrote a fact"

    orphan = store.supersede_fact(
        "missing", topic="cache", fact="Redis TTL is 60 seconds", strict=False
    )
    assert len(store.semantic) == 1
    assert orphan.supersedes == ""

    store.index_failure_fix(
        FailurePattern(
            pattern_id="good",
            error_signature="KeyError in tenant.py",
            unsat_core=("c_tenant_present",),
            verified_patch_diff="if tenant is None: raise()",
            z3_contract="(assert tenant_ok)",
        )
    )
    store.save()
    failures_file = tmp_path / "mem" / "failures.json"
    rows = json.loads(failures_file.read_text(encoding="utf-8"))
    rows.append({"created_at": "not-a-timestamp"})
    rows.append("not-an-object")
    failures_file.write_text(json.dumps(rows), encoding="utf-8")

    reopened = MemoryStore(persist_dir=str(tmp_path / "mem"), auto_save=False)
    assert [mem.fact for mem in reopened.semantic] == ["Redis TTL is 60 seconds"]
    assert reopened.semantic[0].supersedes == ""
    assert [fix.pattern_id for fix in reopened.failures] == ["good"], (
        "unreadable failure rows poisoned the whole failure tier"
    )


def test_rlvr_dataset_builder_and_honest_out_of_sample_calibration(tmp_path: Path) -> None:
    rollouts = [
        TraceRollout("t1", "quota guard", "good_code", True, True, 0.95, 1.0, 0.05, 0.95),
        TraceRollout("t1", "quota guard", "bad_code", True, False, 0.0, 0.0, 0.10, 0.80),
        TraceRollout("t1", "quota guard", "syntax_err", False, False, 0.0, 0.0, 0.02, 0.20),
    ]
    assert compute_verifiable_reward(rollouts[0]) > 0.9
    assert compute_verifiable_reward(rollouts[1]) < 0.2

    builder = RLVRDatasetBuilder(min_reward_margin=0.30)
    dpo = builder.build_dpo_pairs(rollouts)
    grpo = builder.build_grpo_groups(rollouts)
    assert len(dpo) == 2
    assert len(grpo) == 1
    completions = grpo[0]["completions"]
    assert isinstance(completions, list)
    first_comp = completions[0]
    assert isinstance(first_comp, dict)
    assert float(first_comp["advantage"]) > 0

    out_file = builder.export_jsonl(dpo, tmp_path / "dpo.jsonl")
    assert out_file.exists()

    train_scores = [0.98, 0.95, 0.91, 0.89, 0.86, 0.84, 0.80, 0.76, 0.72, 0.65, 0.55, 0.45]
    train_y = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    val_scores = [0.97, 0.93, 0.88, 0.85, 0.81, 0.74, 0.62, 0.50]
    val_y = [1, 1, 1, 0, 0, 0, 0, 0]

    raw_val_metrics = JudgeCalibrator.evaluate(val_scores, val_y)
    cal = JudgeCalibrator()
    cal.fit(train_scores, train_y, lr=0.4, epochs=600)
    cal_val_probs = [cal.calibrate(s) for s in val_scores]
    cal_val_metrics = JudgeCalibrator.evaluate(cal_val_probs, val_y)

    assert cal_val_metrics.brier_score < raw_val_metrics.brier_score

    all_scores = train_scores + val_scores
    all_y = train_y + val_y
    cv_metrics = JudgeCalibrator.cross_validate(all_scores, all_y, k_folds=5)
    assert cv_metrics.samples == 20
    assert cv_metrics.brier_score < JudgeCalibrator.evaluate(all_scores, all_y).brier_score


# ---------------------------------------------------------------------------
# Mutation-battery gap closers: each test makes one previously-surviving
# mutation of the 15-mutation battery fail (kill), proving the gate bites.
# ---------------------------------------------------------------------------


def test_static_ast_gate_blocks_direct_dangerous_builtins_by_name() -> None:
    """Kill: removing the ast.Name (node.func.id) forbidden ban would let these pass.

    Every sample calls a forbidden builtin directly while all names are defined,
    so the ONLY rejection mechanism is the direct-name ban, not undefined_names
    and not the attribute ban.
    """
    for bad in (
        "def f(s):\n    return eval(s)\n",
        "def f(s):\n    return exec(s)\n",
        "def f(s):\n    return compile(s, '<s>', 'exec')\n",
        "def f(m):\n    return __import__(m)\n",
    ):
        st = run_static_ast_gate(bad)
        assert not st.ok
        assert st.forbidden_calls
        assert not st.undefined_names


def test_mutation_strength_never_counts_verifier_exceptions_as_kills() -> None:
    """Kill: counting verifier crashes as kills would inflate killed_mutants."""
    src = (
        "def safe_ratio(a: int, b: int) -> float:\n"
        "    if b <= 0:\n"
        "        raise ValueError('b must be > 0')\n"
        "    return a / b\n"
    )
    mutator = ASTContractMutator()

    def raises_on_mutants(code: str) -> bool:
        if code == src:
            return True
        raise RuntimeError("solver crashed on mutant")

    rep = mutator.evaluate_contract_strength(src, raises_on_mutants, min_kill_score=0.80)
    assert rep.baseline_passed
    assert rep.total_mutants > 0
    assert rep.verifier_errors == rep.total_mutants
    assert rep.killed_mutants == 0
    assert rep.mutation_kill_score == 0.0
    assert not rep.passed


def test_router_load_rejects_non_list_a_inv_matrix(tmp_path: Path) -> None:
    """Kill: disabling isinstance(a_inv, list) would raise TypeError instead of ValueError."""
    arms = (
        ModelArm("local-lora", "ollama", "qwen-7b-lora", 0.0002, 0.7, is_local=True),
        ModelArm("frontier-expensive", "openai", "gpt-4o", 0.0500, 0.7, is_local=False),
    )
    router = LinUCBModelRouter(arms, alpha=0.0, cost_weight=15.0, latency_weight=0.0)
    save_path = tmp_path / "router_state.json"
    router.save(save_path)

    corrupted = json.loads(save_path.read_text(encoding="utf-8"))
    corrupted["states"]["local-lora"]["a_inv"] = 12345
    bad_path = tmp_path / "bad_ainv.json"
    bad_path.write_text(json.dumps(corrupted), encoding="utf-8")

    with pytest.raises(ValueError, match="a_inv"):
        LinUCBModelRouter.load(bad_path)


def test_router_load_rejects_non_finite_or_negative_hyperparameters(tmp_path: Path) -> None:
    """Kill: disabling the finiteness check would silently load a corrupt router."""
    arms = (ModelArm("local-lora", "ollama", "qwen-7b-lora", 0.0002, 0.7, is_local=True),)
    router = LinUCBModelRouter(arms, alpha=0.0, cost_weight=15.0, latency_weight=0.0)
    save_path = tmp_path / "hp_state.json"
    router.save(save_path)

    for field, bad_value in (
        ("alpha", float("nan")),
        ("cost_weight", float("inf")),
        ("latency_weight", -3.0),
    ):
        corrupted = json.loads(save_path.read_text(encoding="utf-8"))
        corrupted[field] = bad_value
        bad_path = tmp_path / f"bad_{field}.json"
        bad_path.write_text(json.dumps(corrupted), encoding="utf-8")
        with pytest.raises(ValueError, match="hyperparameters"):
            LinUCBModelRouter.load(bad_path)


def test_cross_validate_never_fits_a_fold_on_the_full_dataset() -> None:
    """Kill: the train+val leakage mutation would make every fold train on all n points."""

    class _FoldSpy(JudgeCalibrator):
        seen_train_sizes: list[int] = []

        def fit(self, raw_scores, docker_outcomes, *args, **kwargs):
            _FoldSpy.seen_train_sizes.append(len(raw_scores))
            return super().fit(raw_scores, docker_outcomes, *args, **kwargs)

    scores = [0.95, 0.40, 0.88, 0.30, 0.78, 0.22, 0.65, 0.12]
    outcomes = [1, 0, 1, 0, 1, 0, 1, 0]
    n = len(scores)

    _FoldSpy.seen_train_sizes = []
    metrics = _FoldSpy.cross_validate(scores, outcomes, k_folds=4)

    assert metrics.samples == n
    assert len(_FoldSpy.seen_train_sizes) == 4
    assert all(size < n for size in _FoldSpy.seen_train_sizes)


def test_task_context_rejects_negative_prompt_tokens() -> None:
    with pytest.raises(ValueError, match="prompt_tokens"):
        TaskContext(
            prompt_tokens=-1,
            tag_count=1,
            domain_modules_count=0,
            complexity_level="simple",
        )


def test_router_budget_validation_and_zero_fail_closed() -> None:
    arms = (ModelArm("local", "ollama", "qwen", 0.0, 0.7, is_local=True),)
    router = LinUCBModelRouter(arms, alpha=0.0, cost_weight=1.0, latency_weight=0.0)
    ctx = TaskContext(
        prompt_tokens=1000,
        tag_count=1,
        domain_modules_count=1,
        complexity_level="simple",
    )

    with pytest.raises(ValueError, match="budget_remaining_usd must be >= 0"):
        router.select_arm(ctx, budget_remaining_usd=-0.5)

    with pytest.raises(BudgetExceededError):
        router.select_arm(ctx, budget_remaining_usd=0.0)

    decision = router.select_arm(
        ctx,
        budget_remaining_usd=0.0,
        allow_free_local_when_exhausted=True,
    )
    assert decision.arm.arm_id == "local"


def test_memory_add_refuses_silent_overwrite() -> None:
    mem = HybridCognitiveMemory()
    t = datetime(2026, 1, 1, tzinfo=UTC)

    mem.add(MemoryRecord(record_id="dup", content="alpha", valid_from=t))
    assert mem.record_count == 1

    with pytest.raises(ValueError, match="already exists"):
        mem.add(MemoryRecord(record_id="dup", content="beta", valid_from=t))
    assert mem.record_count == 1

    mem.add(MemoryRecord(record_id="dup", content="gamma", valid_from=t), overwrite=True)
    assert mem.record_count == 1


def test_dpo_builder_caps_pairs_per_task() -> None:
    rollouts = [
        TraceRollout("t1", "p", "good", True, True, 1.0, 1.0, 0.0, 0.95),
        TraceRollout("t1", "p", "b1", True, False, 0.0, 0.0, 0.5, 0.10),
        TraceRollout("t1", "p", "b2", True, False, 0.0, 0.0, 0.5, 0.10),
        TraceRollout("t1", "p", "b3", False, False, 0.0, 0.0, 0.5, 0.10),
    ]
    builder = RLVRDatasetBuilder(min_reward_margin=0.25)

    uncapped = builder.build_dpo_pairs(rollouts)
    assert len(uncapped) == 3

    capped = builder.build_dpo_pairs(rollouts, max_pairs_per_task=2)
    assert len(capped) == 2


def test_retrieve_rejects_non_positive_top_k() -> None:
    """``top_k=-1`` would slice ``shortlist[:-1]`` and return nearly the whole corpus."""
    t = datetime(2026, 1, 1, tzinfo=UTC)
    mem = HybridCognitiveMemory()
    for i in range(4):
        mem.add(
            MemoryRecord(
                record_id=f"fact_{i}",
                content=f"payment gateway timeout retry budget variant {i}",
                valid_from=t,
            )
        )

    for bad in (0, -1, -100):
        with pytest.raises(ValueError, match="top_k must be >= 1"):
            mem.retrieve("payment gateway timeout", top_k=bad)
        with pytest.raises(ValueError, match="top_k must be >= 1"):
            mem.lookup_similar_failures("ZeroDivisionError", top_k=bad)

    assert len(mem.retrieve("payment gateway timeout", top_k=2)) == 2
    assert len(mem.retrieve("payment gateway timeout", top_k=10)) == 4


def test_router_rejects_duplicate_arm_id() -> None:
    """``{a.arm_id: a for a in arms}`` used to keep the last arm and drop the rest silently."""

    def arm(arm_id: str, *, cost: float = 0.01, local: bool = True) -> ModelArm:
        return ModelArm(
            arm_id=arm_id,
            provider="openai",
            model="gpt-test",
            cost_per_1k_tokens_usd=cost,
            avg_latency_sec=1.0,
            is_local=local,
        )

    with pytest.raises(ValueError, match=r"Duplicate arm_id\(s\) \['x'\]"):
        LinUCBModelRouter([arm("x"), arm("x", cost=0.5)])

    router = LinUCBModelRouter([arm("x"), arm("y", cost=0.5, local=False)])
    assert set(router.arms) == {"x", "y"}
    assert set(router.arms) == set(router._states)


def test_export_jsonl_refuses_new_dirs_and_root_escapes(tmp_path: Path) -> None:
    builder = RLVRDatasetBuilder(min_reward_margin=0.25)
    records: list[dict[str, object]] = [{"chosen": "a", "rejected": "b"}]

    assert builder.export_jsonl(records, tmp_path / "flat.jsonl").exists()

    with pytest.raises(FileNotFoundError, match="create_parents=True"):
        builder.export_jsonl(records, tmp_path / "nested" / "deep.jsonl")
    assert not (tmp_path / "nested").exists(), "refused export must not leave a directory behind"

    deep = builder.export_jsonl(records, tmp_path / "nested" / "deep.jsonl", create_parents=True)
    assert deep.exists()

    inside = tmp_path / "nested" / "inside.jsonl"
    assert builder.export_jsonl(records, inside, allowed_root=tmp_path) == inside
    with pytest.raises(ValueError, match="escapes allowed_root"):
        builder.export_jsonl(records, inside, allowed_root=tmp_path / "nested" / "sibling")
    dot_dot = tmp_path / "nested" / ".." / "sneak.jsonl"
    with pytest.raises(ValueError, match="escapes allowed_root"):
        builder.export_jsonl(records, dot_dot, allowed_root=tmp_path / "nested")


def test_static_ast_gate_blocks_shell_helpers_bound_by_import() -> None:
    """``from os import system`` rebinds the call to a bare Name the old gate let through."""
    for source in (
        "from os import system\nsystem('ls')\n",
        "from subprocess import run\nrun('ls', shell=True)\n",
        "from subprocess import Popen\nPopen('ls')\n",
        "from os import popen\npopen('ls')\n",
        "from builtins import eval\neval('1+1')\n",
    ):
        result = run_static_ast_gate(source)
        assert not result.ok, f"must be rejected: {source!r}"
        assert result.forbidden_calls, f"rejection must name the construct: {source!r}"

    benign = run_static_ast_gate("from os import sep\nprint(sep.join(['a', 'b']))\n")
    assert benign.ok, f"benign import blocked: {benign.forbidden_calls}"

    own_helper = run_static_ast_gate(
        "def system(x: str) -> str:\n    return x\nprint(system('ok'))\n"
    )
    assert own_helper.ok, f"locally defined helper blocked: {own_helper.forbidden_calls}"


def test_supersede_persists_complete_lineage_and_current_lookup(tmp_path):
    directory = str(tmp_path / "memory")
    store = MemoryStore(persist_dir=directory)
    old = store.learn_fact("redis", "redis cache timeout 10")
    new = store.supersede_fact(old.id, "redis", "redis cache timeout 30")
    reopened = MemoryStore(persist_dir=directory, auto_save=False)
    assert [row.id for row in reopened.get_facts_by_topic("redis")] == [new.id]
    assert [row.id for row in reopened.search_knowledge("redis cache timeout")] == [new.id]
    saved_new = next(row for row in reopened.semantic if row.id == new.id)
    saved_old = next(row for row in reopened.semantic if row.id == old.id)
    assert saved_new.supersedes == old.id
    assert saved_new.valid_from == saved_old.superseded_at


def test_failed_supersession_preserves_old_fact():
    mem = HybridCognitiveMemory()
    old = MemoryRecord("old", "current fact")
    mem.add(old)
    mem.add(MemoryRecord("duplicate", "another fact"))
    with pytest.raises(ValueError, match="already exists"):
        mem.supersede("old", MemoryRecord("duplicate", "replacement"))
    assert old.superseded_at is None


def test_hybrid_retrieval_filters_zero_evidence_and_future_records():
    from noema.memory.hybrid_retriever import tokenize

    assert tokenize("Память Redis") == ["память", "redis"]
    now = datetime.now(UTC)
    mem = HybridCognitiveMemory(embed_fn=lambda _: [0.0])
    mem.add(MemoryRecord("match", "память", valid_from=now))
    mem.add(MemoryRecord("irrelevant", "unrelated", valid_from=now))
    mem.add(MemoryRecord("future", "память", valid_from=now + timedelta(days=1)))
    hits = mem.retrieve("память", at_time=now, include_superseded=True)
    assert [hit.record.record_id for hit in hits] == ["match"]
    assert mem.retrieve(" ", at_time=now) == []


def test_failure_lookup_ranks_only_failure_records():
    mem = HybridCognitiveMemory(embed_fn=lambda _: [0.0])
    for i in range(20):
        mem.add(MemoryRecord(str(i), "ZeroDivisionError quota router"))
    mem.index_failure_fix(
        FailurePattern("fix", "ZeroDivisionError quota router", (), "patch", "contract")
    )
    hits = mem.lookup_similar_failures("ZeroDivisionError quota router", top_k=1)
    assert [pattern.pattern_id for pattern, _ in hits] == ["fix"]


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -1.0])
def test_router_rejects_invalid_cost_and_budget(invalid):
    with pytest.raises(ValueError, match="finite"):
        ModelArm("bad", "openai", "model", invalid, 1.0)
    router = LinUCBModelRouter([ModelArm("ok", "openai", "model", 1.0, 1.0)])
    context = TaskContext(100, 1, 1, "simple")
    with pytest.raises(ValueError, match="finite"):
        router.select_arm(context, budget_remaining_usd=invalid)
    with pytest.raises(ValueError, match="finite"):
        router.record_outcome("ok", context, True, invalid)
    assert router.pareto_summary()[0]["pulls"] == 0
