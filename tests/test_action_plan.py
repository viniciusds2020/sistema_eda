import numpy as np
import pandas as pd
import pytest

from smarteda import SmartEDA


def resolve_source(results, pointer):
    value = results
    for part in pointer.split("/")[1:]:
        key = part.replace("~1", "/").replace("~0", "~")
        value = value[int(key)] if isinstance(value, list) else value[key]
    return value


def test_action_plan_prioritizes_observed_missingness_and_links_sources():
    baseline = pd.DataFrame({"receita/~media": np.arange(100, dtype=float)})
    current = baseline.copy()
    baseline.iloc[:2, 0] = np.nan
    current.iloc[:18, 0] = np.nan
    eda = SmartEDA(baseline)
    eda.profile_train_test(current)

    plan = eda.action_plan()
    assert plan["status"] == "actionable"
    action = plan["actions"][0]
    assert action["kind"] == "missingness_shift"
    assert action["priority"] == "high"
    assert "2.0%" in action["title"] and "18.0%" in action["title"]
    assert "não sua causa" in action["limitation"]
    assert "origem" in action["next_verification"]
    assert all(
        resolve_source(eda.results, item["source"]) == item["value"] for item in action["evidence"]
    )


def test_action_plan_asks_for_more_data_on_small_drift_sample():
    eda = SmartEDA(pd.DataFrame({"a": [1.0, 1.0, 1.0]}))
    eda.profile_train_test(pd.DataFrame({"a": [5.0, 5.0, 5.0]}))

    item = eda.action_plan()["actions"][0]
    assert item["kind"] == "collect_more_data"
    assert item["priority"] != "high"
    assert "30 linhas" in item["next_verification"]
    assert {e["value"] for e in item["evidence"] if e["metric"].endswith("_rows")} == {3}


def test_action_plan_detects_material_change_in_one_segment_only():
    base = pd.DataFrame({"renda": np.tile(np.arange(40.0), 25), "alvo": [0] * 960 + [1] * 40})
    sample = base.copy()
    sample.loc[sample["alvo"] == 1, "renda"] += 200
    eda = SmartEDA(base, target="alvo")
    profile = eda.profile_train_test(sample)
    assert profile.loc[profile["column"] == "renda", "drift_level"].iloc[0] != "high"
    eda.profile_target_conditioned(sample)

    actions = eda.action_plan()["actions"]
    action = next(action for action in actions if action["kind"] == "segment_shift")
    assert action["column"] == "renda"
    assert action["segment"] == "1"
    assert "alvo" in action["limitation"]


def test_action_plan_is_deterministic_limited_and_prioritizes_leakage():
    baseline = pd.DataFrame(
        {"alvo": [0, 1] * 50, "espelho": [0, 1] * 50, "a": [0.0] * 100, "b": [0.0] * 100}
    )
    current = baseline.assign(a=5.0, b=12.0)
    eda = SmartEDA(baseline, target="alvo")
    eda.monitor_windows({"jan/26": current})

    first_plan = eda.action_plan(limit=2)
    assert first_plan == eda.action_plan(limit=2)
    assert len(first_plan["actions"]) == 2
    leakage, drift = first_plan["actions"]
    assert leakage["kind"] == "possible_leakage"
    assert leakage["column"] == "espelho"
    assert drift["window"] == "jan/26"
    assert "~1" in drift["evidence"][0]["source"]


def test_action_plan_does_not_invent_action_from_stable_input():
    values = pd.DataFrame({"renda": np.arange(40.0)})
    eda = SmartEDA(values)
    eda.profile_train_test(values.copy())
    assert eda.action_plan() == {"status": "no_action", "actions": []}
    with pytest.raises(ValueError, match="min_rows"):
        eda.action_plan(min_rows=1)


def test_action_plan_checks_observed_rows_on_sparse_drift():
    baseline = pd.DataFrame({"renda": [0.0] + [np.nan] * 99})
    sample = pd.DataFrame({"renda": [10.0] + [np.nan] * 99})
    eda = SmartEDA(baseline)
    eda.profile_train_test(sample)
    action = eda.action_plan()["actions"][0]
    assert action["kind"] == "collect_more_data"
    assert action["priority"] == "medium"
    assert any(item["metric"] == "train_missing_rate" for item in action["evidence"])


def test_action_plan_uses_pair_overlap_bound_before_prioritizing_leakage():
    df = pd.DataFrame({"alvo": [0.0, 1.0] * 50, "espelho": [0.0, 1.0] + [np.nan] * 98})
    eda = SmartEDA(df, target="alvo")
    action = eda.action_plan()["actions"][0]
    assert action["kind"] == "possible_leakage"
    assert action["priority"] == "medium"
    assert "mínimo 2 pares" in action["limitation"]


def test_action_plan_ranks_larger_effect_among_same_metric():
    baseline = pd.DataFrame({"a": [0.0] * 100, "z": [0.0] * 100})
    compare = baseline.copy()
    compare.loc[:49, "a"] = 1.0
    compare.loc[:79, "z"] = 1.0
    eda = SmartEDA(baseline)
    eda.profile_train_test(compare)
    plan = eda.action_plan()
    assert [action["column"] for action in plan["actions"]] == ["z", "a"]


def test_action_plan_gates_inf_heavy_numeric_drift_on_finite_counts():
    baseline = pd.DataFrame({"renda": [0.0] + [np.inf] * 99})
    sample = pd.DataFrame({"renda": [10.0] + [np.inf] * 99})
    eda = SmartEDA(baseline)
    eda.profile_train_test(sample)
    action = eda.action_plan()["actions"][0]
    assert action["kind"] == "collect_more_data"
    assert action["priority"] == "medium"
    counts = {item["metric"]: item for item in action["evidence"]}
    for metric in ("train_finite_count", "test_finite_count"):
        assert counts[metric]["value"] == 1
        assert resolve_source(eda.results, counts[metric]["source"]) == 1
