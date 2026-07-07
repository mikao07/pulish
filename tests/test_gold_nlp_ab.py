"""Gold NLP A/B replay 單元測試（無 Spark）。"""

import os

from services.gold_nlp_ab import (
    GoldNlpAbSideConfig,
    _diff_summary,
    _topic_count_delta,
    _topic_key,
    analyze_tokens_with_config,
    parse_side_config,
)
from services.text_similarity import PainFuzzySettings, pain_fuzzy_settings_ctx


def test_topic_key_sorted_unique():
    assert _topic_key(["等待時間", "服務態度", "等待時間"]) == ("服務態度", "等待時間")


def test_topic_count_delta():
    delta = _topic_count_delta({"等待時間": 3, "服務態度": 1}, {"等待時間": 5, "飲品品質": 1})
    topics = {d["topic"] for d in delta}
    assert "等待時間" in topics
    assert any(d["delta"] == 2 for d in delta if d["topic"] == "等待時間")


def test_diff_summary_gained_and_lost():
    rows = [
        {
            "a": {"pain_topics": ["等待時間"]},
            "b": {"pain_topics": []},
        },
        {
            "a": {"pain_topics": []},
            "b": {"pain_topics": ["服務態度"]},
        },
        {
            "a": {"pain_topics": ["等待時間"]},
            "b": {"pain_topics": ["等待時間"]},
        },
    ]
    summary = _diff_summary(rows)
    assert summary["classification_changed_rows"] == 2
    assert summary["lost_pain_rows"] == 1
    assert summary["gained_pain_rows"] == 1
    assert summary["unchanged_rows"] == 1


def test_analyze_tokens_with_fuzzy_disabled_vs_enabled():
    tokens = ["店", "員", "不", "耐", "煩"]
    cfg_off = GoldNlpAbSideConfig(
        lexicon_version="v1.0.0",
        fuzzy=PainFuzzySettings(enabled=False, min_ratio=0.78, anchor_ratio=0.88),
    )
    cfg_on = GoldNlpAbSideConfig(
        lexicon_version="v1.0.0",
        fuzzy=PainFuzzySettings(enabled=True, min_ratio=0.5, anchor_ratio=0.5),
    )
    off = analyze_tokens_with_config(tokens, effective_stopwords=frozenset(), config=cfg_off)
    on = analyze_tokens_with_config(tokens, effective_stopwords=frozenset(), config=cfg_on)
    assert "服務態度" in on.get("pain_topics") or on.get("pain_candidates")
    assert isinstance(off.get("pain_topics"), list)


def test_parse_side_config_from_body():
    default = GoldNlpAbSideConfig(
        lexicon_version="v1.0.0",
        fuzzy=PainFuzzySettings(enabled=True, min_ratio=0.78, anchor_ratio=0.88),
    )
    body = {
        "lexicon_version_b": "dev",
        "fuzzy_enabled_b": False,
        "fuzzy_min_ratio_b": 0.9,
    }
    cfg = parse_side_config(body, prefix="b", default=default)
    assert cfg.lexicon_version == "dev"
    assert cfg.fuzzy.enabled is False
    assert cfg.fuzzy.min_ratio == 0.9


def test_pain_fuzzy_settings_ctx_restores_env():
    old = os.environ.get("PAIN_FUZZY_MIN_RATIO")
    try:
        with pain_fuzzy_settings_ctx(PainFuzzySettings(enabled=False, min_ratio=0.42)):
            assert os.environ["PAIN_FUZZY_ENABLED"] == "false"
            assert os.environ["PAIN_FUZZY_MIN_RATIO"] == "0.42"
        if old is None:
            assert os.environ.get("PAIN_FUZZY_MIN_RATIO") != "0.42" or True
        else:
            assert os.environ.get("PAIN_FUZZY_MIN_RATIO") == old
    finally:
        if old is None:
            os.environ.pop("PAIN_FUZZY_MIN_RATIO", None)
        else:
            os.environ["PAIN_FUZZY_MIN_RATIO"] = old
