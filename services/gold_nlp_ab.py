"""
Gold NLP A/B：自 Silver tokens replay 痛點漏斗，不寫正式 Gold Delta。

固定語料、雙組 config（詞表版 + fuzzy 門檻）並跑 analyze_pain_review，
結果寫入 test/gold_nlp_ab/ 供調參；滿意後再跑正式 Gold ETL。
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Sequence, Set, Tuple

from pyspark.sql import SparkSession

from config import (
    BUCKET_NAME,
    GOLD_NLP_AB_MAX_SAMPLE_SIZE,
    GOLD_NLP_AB_RESULTS_PATH,
    GOLD_NLP_AB_SAMPLE_SIZE,
    PAIN_FUZZY_ANCHOR_RATIO,
    PAIN_FUZZY_ENABLED,
    PAIN_FUZZY_MIN_RATIO,
    SILVER_OCR_TABLE_PATH,
    STOPWORDS_EXPLORATION_LEXICON_VERSION,
    STOPWORDS_LEXICON_VERSION,
)
from services.lexicon import collect_gold_lexicon, filter_tokens_for_analytics
from services.ocr_psm_ab import get_json_s3a, put_json_s3a
from services.pain_funnel import PainReviewAnalysis, analyze_pain_review
from services.pain_topic_rules import TOPIC_RULE_VERSION
from services.spark_service import (
    _filter_df_by_dataset_id,
    _order_df_by_time_if_present,
    delta_table_exists,
    read_delta_table,
)
from services.text_similarity import PainFuzzySettings, pain_fuzzy_settings_ctx


@dataclass(frozen=True)
class GoldNlpAbSideConfig:
    """單側 Gold NLP replay 設定。"""

    lexicon_version: str
    fuzzy: PainFuzzySettings

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "lexicon_version": self.lexicon_version,
            "fuzzy_enabled": self.fuzzy.enabled,
            "fuzzy_min_ratio": self.fuzzy.min_ratio,
            "fuzzy_anchor_ratio": self.fuzzy.anchor_ratio,
            "fuzzy_min_chars": self.fuzzy.min_chars,
        }


def default_side_a() -> GoldNlpAbSideConfig:
    """A 側：黃金發行詞表 + 目前 fuzzy 預設（貼近正式 Gold）。"""
    return GoldNlpAbSideConfig(
        lexicon_version=str(STOPWORDS_LEXICON_VERSION or "v1.0.0").strip(),
        fuzzy=PainFuzzySettings(
            enabled=str(PAIN_FUZZY_ENABLED).strip().lower() in ("1", "true", "yes", "on"),
            min_ratio=float(PAIN_FUZZY_MIN_RATIO or 0.78),
            anchor_ratio=float(PAIN_FUZZY_ANCHOR_RATIO or 0.88),
        ),
    )


def default_side_b() -> GoldNlpAbSideConfig:
    """B 側：同詞表、較嚴 fuzzy 門檻（常見調參起點）。"""
    base = default_side_a()
    return GoldNlpAbSideConfig(
        lexicon_version=base.lexicon_version,
        fuzzy=PainFuzzySettings(
            enabled=base.fuzzy.enabled,
            min_ratio=min(0.95, base.fuzzy.min_ratio + 0.07),
            anchor_ratio=base.fuzzy.anchor_ratio,
            min_chars=base.fuzzy.min_chars,
        ),
    )


def lexicon_version_options() -> List[str]:
    release = str(STOPWORDS_LEXICON_VERSION or "v1.0.0").strip()
    explore = str(STOPWORDS_EXPLORATION_LEXICON_VERSION or "dev").strip()
    out: List[str] = []
    for v in (release, explore):
        if v and v not in out:
            out.append(v)
    return out


def _clamp_sample_size(n: int | None) -> int:
    default = max(1, int(GOLD_NLP_AB_SAMPLE_SIZE or 50))
    cap = max(default, int(GOLD_NLP_AB_MAX_SAMPLE_SIZE or 200))
    if n is None:
        return default
    try:
        val = int(n)
    except (TypeError, ValueError):
        return default
    return max(1, min(val, cap))


def _parse_s3a_base() -> Tuple[str, str]:
    base = GOLD_NLP_AB_RESULTS_PATH.rstrip("/") + "/"
    if not base.startswith("s3a://"):
        base = f"s3a://{BUCKET_NAME}/{base.lstrip('/')}"
    from urllib.parse import urlparse

    u = urlparse(base)
    bucket = (u.netloc or "").strip()
    prefix = (u.path or "").lstrip("/")
    if not bucket:
        raise ValueError("GOLD_NLP_AB_RESULTS_PATH 缺少 bucket。")
    return bucket, prefix


def results_json_key(dataset_id: str, *, filename: str = "latest.json") -> str:
    _, prefix = _parse_s3a_base()
    ds = str(dataset_id).strip().lower()
    return f"{prefix}{ds}/{filename}"


def results_json_s3a(dataset_id: str, *, filename: str = "latest.json") -> str:
    bucket, _ = _parse_s3a_base()
    return f"s3a://{bucket}/{results_json_key(dataset_id, filename=filename)}"


def delete_test_results_prefix(*, dataset_id: str | None = None) -> Dict[str, Any]:
    """刪除 test/gold_nlp_ab/ 下指定 dataset 或全部 JSON。"""
    from minio.deleteobjects import DeleteObject
    from minio.error import S3Error

    from services.minio_upload import get_minio_client

    bucket, prefix = _parse_s3a_base()
    if dataset_id:
        prefix = f"{prefix}{str(dataset_id).strip().lower()}/"
    client = get_minio_client()
    deleted = 0
    try:
        objects = [
            DeleteObject(obj.object_name)
            for obj in client.list_objects(bucket, prefix=prefix, recursive=True)
        ]
        if objects:
            errs = list(client.remove_objects(bucket, objects))
            for err in errs:
                raise RuntimeError(f"刪除失敗：{err}")
            deleted = len(objects)
    except S3Error as e:
        raise RuntimeError(f"刪除 test 結果失敗：{e}") from e
    return {"deleted_objects": deleted, "prefix": f"s3a://{bucket}/{prefix}"}


def _coerce_tokens(raw: Any) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        return [str(x).strip() for x in raw if str(x).strip()]
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return []
        if s.startswith("["):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed if str(x).strip()]
            except json.JSONDecodeError:
                pass
        return [ln.strip() for ln in s.splitlines() if ln.strip()]
    return []


def list_silver_token_samples(
    spark: SparkSession,
    *,
    dataset_id: str,
    limit: int = 50,
) -> List[Dict[str, Any]]:
    """讀 Silver OCR 表，依時間排序取前 N 筆含 tokens。"""
    if not delta_table_exists(spark, SILVER_OCR_TABLE_PATH):
        return []
    lim = _clamp_sample_size(limit)
    df = read_delta_table(spark, SILVER_OCR_TABLE_PATH)
    df = _filter_df_by_dataset_id(df, str(dataset_id).strip().lower())
    if "tokens" not in df.columns:
        return []
    select_cols = ["image_path", "tokens"]
    for optional in ("cleaned_text", "dataset_id", "ingestion_timestamp"):
        if optional in df.columns:
            select_cols.append(optional)
    df = _order_df_by_time_if_present(df, newest_first=False).select(*select_cols).limit(lim)
    rows: List[Dict[str, Any]] = []
    for row in df.collect():
        d = row.asDict(recursive=True)
        tokens = _coerce_tokens(d.get("tokens"))
        if not tokens:
            continue
        image_path = str(d.get("image_path") or "")
        rows.append(
            {
                "image_path": image_path,
                "short_name": image_path.rsplit("/", 1)[-1] if image_path else "",
                "tokens": tokens,
                "token_count": len(tokens),
                "cleaned_text_preview": _preview_text(d.get("cleaned_text"), tokens),
            }
        )
    return rows


def _preview_text(cleaned_text: Any, tokens: Sequence[str], max_len: int = 120) -> str:
    if cleaned_text is not None and str(cleaned_text).strip():
        text = str(cleaned_text).strip()
    else:
        text = " ".join(tokens)
    if len(text) <= max_len:
        return text
    return text[: max_len - 1] + "…"


def _analysis_to_dict(
    analysis: PainReviewAnalysis,
    *,
    analytics_tokens: Sequence[str],
    config: GoldNlpAbSideConfig,
) -> Dict[str, Any]:
    return {
        **config.to_public_dict(),
        "analytics_tokens_count": len(analytics_tokens),
        "sentiment": analysis.sentiment,
        "pain_topics": list(analysis.pain_topics),
        "pain_candidates": list(analysis.pain_candidates),
        "filtered_out": list(analysis.filtered_out),
    }


def analyze_tokens_with_config(
    tokens: Sequence[str] | None,
    *,
    effective_stopwords: Set[str] | frozenset[str],
    config: GoldNlpAbSideConfig,
) -> Dict[str, Any]:
    analytics = filter_tokens_for_analytics(tokens, effective_stopwords)
    with pain_fuzzy_settings_ctx(config.fuzzy):
        analysis = analyze_pain_review(analytics)
    return _analysis_to_dict(analysis, analytics_tokens=analytics, config=config)


def _topic_key(topics: Sequence[str]) -> Tuple[str, ...]:
    return tuple(sorted({str(t).strip() for t in topics if str(t).strip()}))


def _aggregate_side(rows: Sequence[Dict[str, Any]], side_key: str) -> Dict[str, Any]:
    topic_counter: Counter[str] = Counter()
    sentiment_counter: Counter[str] = Counter()
    pain_rows = 0
    for row in rows:
        side = row.get(side_key) or {}
        topics = side.get("pain_topics") or []
        if topics:
            pain_rows += 1
        for t in topics:
            topic_counter[str(t)] += 1
        sentiment_counter[str(side.get("sentiment") or "neutral")] += 1
    n = len(rows) or 1
    return {
        "rows": len(rows),
        "pain_hit_rows": pain_rows,
        "pain_hit_rate": round(pain_rows / n, 4),
        "topic_counts": dict(topic_counter),
        "sentiment_counts": dict(sentiment_counter),
    }


def _topic_count_delta(
    counts_a: Dict[str, int],
    counts_b: Dict[str, int],
) -> List[Dict[str, Any]]:
    keys = sorted(set(counts_a) | set(counts_b))
    delta: List[Dict[str, Any]] = []
    for k in keys:
        a = int(counts_a.get(k, 0))
        b = int(counts_b.get(k, 0))
        if a != b:
            delta.append({"topic": k, "a": a, "b": b, "delta": b - a})
    delta.sort(key=lambda x: abs(x["delta"]), reverse=True)
    return delta


def _diff_summary(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    changed = 0
    gained_pain = 0
    lost_pain = 0
    topic_changed = 0
    for row in rows:
        a_topics = _topic_key((row.get("a") or {}).get("pain_topics") or [])
        b_topics = _topic_key((row.get("b") or {}).get("pain_topics") or [])
        a_pain = bool(a_topics)
        b_pain = bool(b_topics)
        if a_topics != b_topics:
            changed += 1
        if a_topics != b_topics and (a_topics or b_topics):
            topic_changed += 1
        if not a_pain and b_pain:
            gained_pain += 1
        if a_pain and not b_pain:
            lost_pain += 1
    n = len(rows) or 1
    return {
        "rows": len(rows),
        "classification_changed_rows": changed,
        "topic_set_changed_rows": topic_changed,
        "gained_pain_rows": gained_pain,
        "lost_pain_rows": lost_pain,
        "unchanged_rows": len(rows) - changed,
        "change_rate": round(changed / n, 4),
    }


def parse_side_config(
    body: Dict[str, Any],
    *,
    prefix: str,
    default: GoldNlpAbSideConfig,
) -> GoldNlpAbSideConfig:
    """從 API body 解析 A/B 單側設定（欄位如 lexicon_version_a、fuzzy_enabled_b）。"""
    lex_key = f"lexicon_version_{prefix}"
    raw_lex = body.get(lex_key)
    lexicon_version = (
        str(raw_lex).strip()
        if raw_lex is not None and str(raw_lex).strip()
        else default.lexicon_version
    )

    def _body_bool(key: str, fallback: bool) -> bool:
        if key not in body or body.get(key) is None:
            return fallback
        raw = body.get(key)
        if isinstance(raw, bool):
            return raw
        return str(raw).strip().lower() in ("1", "true", "yes", "on")

    def _body_float(key: str, fallback: float) -> float:
        if key not in body or body.get(key) is None:
            return fallback
        try:
            return float(body.get(key))
        except (TypeError, ValueError):
            return fallback

    fuzzy = PainFuzzySettings(
        enabled=_body_bool(f"fuzzy_enabled_{prefix}", default.fuzzy.enabled),
        min_ratio=_body_float(f"fuzzy_min_ratio_{prefix}", default.fuzzy.min_ratio),
        anchor_ratio=_body_float(f"fuzzy_anchor_ratio_{prefix}", default.fuzzy.anchor_ratio),
        min_chars=int(default.fuzzy.min_chars),
    )
    return GoldNlpAbSideConfig(lexicon_version=lexicon_version, fuzzy=fuzzy)


def run_gold_nlp_ab(
    spark: SparkSession,
    *,
    dataset_id: str,
    config_a: GoldNlpAbSideConfig | None = None,
    config_b: GoldNlpAbSideConfig | None = None,
    sample_size: int | None = None,
    save_results: bool = True,
) -> Dict[str, Any]:
    ds = str(dataset_id).strip().lower()
    if not ds:
        raise ValueError("dataset_id 必填。")
    side_a = config_a or default_side_a()
    side_b = config_b or default_side_b()
    lim = _clamp_sample_size(sample_size)

    lex_a = collect_gold_lexicon(spark, ds, lexicon_version=side_a.lexicon_version)
    lex_b = collect_gold_lexicon(spark, ds, lexicon_version=side_b.lexicon_version)
    stop_a = lex_a.get("effective_stopwords") or frozenset()
    stop_b = lex_b.get("effective_stopwords") or frozenset()

    samples = list_silver_token_samples(spark, dataset_id=ds, limit=lim)
    started = datetime.now(timezone.utc)
    rows_out: List[Dict[str, Any]] = []

    for sample in samples:
        tokens = sample.get("tokens") or []
        result_a = analyze_tokens_with_config(tokens, effective_stopwords=stop_a, config=side_a)
        result_b = analyze_tokens_with_config(tokens, effective_stopwords=stop_b, config=side_b)
        a_topics = _topic_key(result_a.get("pain_topics") or [])
        b_topics = _topic_key(result_b.get("pain_topics") or [])
        rows_out.append(
            {
                "image_path": sample.get("image_path"),
                "short_name": sample.get("short_name"),
                "token_count": sample.get("token_count"),
                "text_preview": sample.get("cleaned_text_preview"),
                "changed": a_topics != b_topics,
                "a": result_a,
                "b": result_b,
            }
        )

    finished = datetime.now(timezone.utc)
    summary_a = _aggregate_side(rows_out, "a")
    summary_b = _aggregate_side(rows_out, "b")
    diff = _diff_summary(rows_out)

    payload: Dict[str, Any] = {
        "dataset_id": ds,
        "silver_table_path": SILVER_OCR_TABLE_PATH,
        "topic_rule_version": TOPIC_RULE_VERSION,
        "sample_size_requested": lim,
        "sample_size_actual": len(rows_out),
        "config_a": side_a.to_public_dict(),
        "config_b": side_b.to_public_dict(),
        "lexicon_a": {
            "lexicon_version": lex_a.get("lexicon_version"),
            "lexicon_content_hash": lex_a.get("lexicon_content_hash"),
            "stopwords_path": lex_a.get("stopwords_path"),
            "effective_stopwords_count": lex_a.get("effective_stopwords_count"),
        },
        "lexicon_b": {
            "lexicon_version": lex_b.get("lexicon_version"),
            "lexicon_content_hash": lex_b.get("lexicon_content_hash"),
            "stopwords_path": lex_b.get("stopwords_path"),
            "effective_stopwords_count": lex_b.get("effective_stopwords_count"),
        },
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "duration_ms": int((finished - started).total_seconds() * 1000),
        "summary": {
            "a": summary_a,
            "b": summary_b,
            "diff": diff,
            "topic_count_delta": _topic_count_delta(
                summary_a.get("topic_counts") or {},
                summary_b.get("topic_counts") or {},
            ),
        },
        "rows": rows_out,
        "results_path": results_json_s3a(ds),
    }

    if save_results and rows_out:
        latest_path = results_json_s3a(ds)
        put_json_s3a(latest_path, payload)
        ts_name = started.strftime("%Y%m%dT%H%M%SZ") + ".json"
        archive_path = results_json_s3a(ds, filename=ts_name)
        put_json_s3a(archive_path, payload)
        payload["results_archive_path"] = archive_path

    return payload


def load_latest_ab_results(dataset_id: str) -> Dict[str, Any] | None:
    return get_json_s3a(results_json_s3a(str(dataset_id).strip().lower()))
