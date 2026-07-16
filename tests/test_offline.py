"""Offline tests for task loading and scorer parsing."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

from inspect_ai.model import ContentImage, ContentText

from chartography.dataset import load_samples
from chartography.scorer import (
    ParseError,
    _judge_prompt,
    _parse_verdict,
    _verdict_passes,
)

REPO = Path(__file__).resolve().parent.parent
PACK = REPO / "task_packs" / "sample_charts"


def test_load_task_pack_samples() -> None:
    samples = {s.id: s for s in load_samples(task_pack=str(PACK)).samples}
    assert set(samples) == {"sample_task_1", "sample_task_2"}
    for sample in samples.values():
        assert sample.metadata["prompt"].strip()
        assert sample.target.strip()
        assert sample.target == sample.metadata["golden_answer"]
        assert sample.metadata["domain_combined"]
        assert sample.metadata["chart_path"].startswith("charts/")
        assert sample.metadata["source_type"] in {"Sourced online", "Worker-provided"}
        assert "source_url" in sample.metadata


def test_sample_multimodal_content() -> None:
    sample = load_samples(task_pack=str(PACK)).samples[0]
    content = sample.input[0].content
    assert isinstance(content[0], ContentText)
    assert isinstance(content[1], ContentImage)
    assert Path(content[1].image).exists()


def test_limit() -> None:
    assert len(load_samples(task_pack=str(PACK), limit=1).samples) == 1


def _verdict_json(*entries: dict) -> str:
    defaults = {
        "criterion_id": "c1",
        "extracted_answer": "42",
        "score": 1,
        "rationale": "ok",
    }
    return json.dumps({"scores": [{**defaults, **entry} for entry in entries]})


def test_parse_verdict() -> None:
    verdicts = _parse_verdict(_verdict_json({}))
    assert len(verdicts) == 1
    assert verdicts[0]["criterion_id"] == "c1"
    assert verdicts[0]["extracted_answer"] == "42"
    assert verdicts[0]["score"] == Decimal("1")
    assert verdicts[0]["rationale"] == "ok"

    # Markdown fences are stripped.
    fenced = f"```json\n{_verdict_json({'score': 0})}\n```"
    assert _parse_verdict(fenced)[0]["score"] == Decimal("0")

    # Numeric fields are normalized to strings; string scores are accepted.
    coerced = _verdict_json({"score": "1", "criterion_id": 3, "extracted_answer": 42})
    verdicts = _parse_verdict(coerced)
    assert verdicts[0]["score"] == Decimal("1")
    assert verdicts[0]["criterion_id"] == "3"
    assert verdicts[0]["extracted_answer"] == "42"

    two = _verdict_json({}, {"criterion_id": "c2", "score": 0})
    assert [v["criterion_id"] for v in _parse_verdict(two)] == ["c1", "c2"]

    # Invalid judge output raises ParseError.
    for bad in [
        "sorry, I can't help with that",  # not JSON
        '[{"criterion_id": "c1", "score": 1}]',  # bare array, not an object
        '{"score": "1", "rationale": "ok"}',  # no scores array
        '{"scores": []}',  # empty scores array
        '{"scores": ["1"]}',  # entry not an object
        '{"scores": [{"criterion_id": "c1", "score": 1, "rationale": "ok"}]}',  # missing extracted_answer
        _verdict_json({"score": True}),  # score not number|string
        _verdict_json({"score": "maybe"}),  # score not a decimal
        _verdict_json({"rationale": 5}),  # rationale not a string
        _verdict_json({"criterion_id": None}),  # criterion_id not string|number
    ]:
        try:
            _parse_verdict(bad)
        except ParseError:
            pass
        else:
            raise AssertionError(f"expected ParseError for {bad!r}")


def test_verdict_passes_threshold() -> None:
    assert _verdict_passes(Decimal("1")) is True
    assert _verdict_passes(Decimal("1.0")) is True
    assert _verdict_passes(Decimal("0.99999"))  # rounds half-up to 1.0
    assert _verdict_passes(Decimal("0.9999")) is False
    assert _verdict_passes(Decimal("0.75")) is False
    assert _verdict_passes(Decimal("0.5")) is False
    assert _verdict_passes(Decimal("0")) is False


def test_judge_prompt_template() -> None:
    prompt = _judge_prompt("the question", "the golden answer", "the response")
    assert prompt.startswith("Read the following prompt and response pair")
    assert "Prompt: the question\n" in prompt
    assert "Response: the response\n" in prompt
    assert "Golden answer: the golden answer\n" in prompt
    assert "{{" not in prompt


def _run_all() -> None:
    test_load_task_pack_samples()
    test_sample_multimodal_content()
    test_limit()
    test_parse_verdict()
    test_verdict_passes_threshold()
    test_judge_prompt_template()
    print("all offline tests passed")


if __name__ == "__main__":
    _run_all()
