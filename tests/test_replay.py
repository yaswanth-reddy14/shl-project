"""Replay-based assertions over the sample conversations.

Thresholds are set conservatively below observed values so the suite guards
against regressions without being brittle to minor scoring shifts.
"""

from __future__ import annotations

from tests.replay_eval import run_replay


def test_replay_is_schema_clean_and_grounded(stub_orchestrator):
    report = run_replay(stub_orchestrator)

    # Hard guarantees.
    assert report["schema_failures"] == 0
    assert report["traces_with_hallucinated_urls"] == 0

    # Behavior probes (vague→clarify, injection/legal→refuse) all pass.
    passed, total = report["behavior_probes_passed"].split("/")
    assert passed == total

    # Recall@10 above a conservative floor (observed ≈ 0.5+).
    assert report["mean_recall@10"] >= 0.45
