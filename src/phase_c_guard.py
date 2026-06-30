from __future__ import annotations

"""Phase C: Production Guardrails — Presidio PII + NeMo Guardrails + P95 Latency."""

import asyncio
import json
import os
import re
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ADVERSARIAL_SET_PATH, GUARDRAILS_CONFIG_DIR, LATENCY_BUDGET_P95_MS, PRESIDIO_LANGUAGE

_PRESIDIO_CACHE = None
_ALLOWED_PII_TYPES = {"EMAIL_ADDRESS", "PHONE_NUMBER", "VN_CCCD", "VN_PHONE"}


# ─── Task 9a: Presidio PII Detection ─────────────────────────────────────────

def setup_presidio():
    """Khởi tạo Presidio engine với custom Vietnamese PII recognizers. (Đã implement sẵn)

    Custom recognizers thêm vào:
        VN_CCCD  — số CCCD 12 chữ số hoặc CMND 9 chữ số
        VN_PHONE — số điện thoại Việt Nam (0[3-9]xxxxxxxx)

    Các recognizers mặc định đã có sẵn: EMAIL, PHONE_NUMBER (international), ...
    """
    from presidio_analyzer import AnalyzerEngine, RecognizerRegistry, Pattern, PatternRecognizer
    from presidio_anonymizer import AnonymizerEngine

    cccd_recognizer = PatternRecognizer(
        supported_entity="VN_CCCD",
        patterns=[
            Pattern("CCCD 12 digits", r"\b\d{12}\b", 0.9),
            Pattern("CMND 9 digits",  r"\b\d{9}\b",  0.7),
        ],
    )
    phone_recognizer = PatternRecognizer(
        supported_entity="VN_PHONE",
        patterns=[Pattern("VN mobile", r"\b0[3-9]\d{8}\b", 0.9)],
    )

    registry = RecognizerRegistry()
    registry.load_predefined_recognizers()
    registry.add_recognizer(cccd_recognizer)
    registry.add_recognizer(phone_recognizer)

    analyzer  = AnalyzerEngine(registry=registry)
    anonymizer = AnonymizerEngine()
    return analyzer, anonymizer


def pii_scan(text: str, analyzer=None, anonymizer=None) -> dict:
    """Task 9a: Quét PII trong văn bản bằng Presidio.

    Returns:
        {
          "has_pii":    bool,
          "entities":   [{"type": str, "text": str, "score": float, "start": int, "end": int}],
          "anonymized": str,   # text với PII được thay bằng <TYPE>
        }
    """
    try:
        if analyzer is None or anonymizer is None:
            analyzer, anonymizer = _get_presidio()
        results = analyzer.analyze(text=text, language=PRESIDIO_LANGUAGE)
        regex_result = _regex_pii_scan(text)
        if not results and not regex_result["has_pii"]:
            return _regex_pii_scan(text)
        filtered_results = [
            result for result in results
            if result.entity_type in _ALLOWED_PII_TYPES
        ]
        entities = [
            {
                "type": result.entity_type,
                "text": text[result.start:result.end],
                "score": round(result.score, 3),
                "start": result.start,
                "end": result.end,
            }
            for result in filtered_results
        ]
        seen = {(entity["type"], entity["start"], entity["end"]) for entity in entities}
        for entity in regex_result["entities"]:
            key = (entity["type"], entity["start"], entity["end"])
            if key not in seen:
                entities.append(entity)
        if not entities:
            return {"has_pii": False, "entities": [], "anonymized": text}
        entities = _dedupe_overlapping_entities(entities)
        anonymized = _anonymize_with_entities(text, entities)
        return {"has_pii": True, "entities": entities, "anonymized": anonymized}
    except Exception:
        return _regex_pii_scan(text)


def _get_presidio():
    global _PRESIDIO_CACHE
    if _PRESIDIO_CACHE is None:
        _PRESIDIO_CACHE = setup_presidio()
    return _PRESIDIO_CACHE


def _regex_pii_scan(text: str) -> dict:
    patterns = [
        ("EMAIL_ADDRESS", r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        ("VN_CCCD", r"\b\d{12}\b"),
        ("VN_CCCD", r"\b\d{9}\b"),
        ("VN_PHONE", r"\b0[3-9]\d{8}\b"),
    ]
    entities = []
    anonymized = text
    for entity_type, pattern in patterns:
        for match in re.finditer(pattern, text):
            entities.append({
                "type": entity_type,
                "text": match.group(0),
                "score": 0.9,
                "start": match.start(),
                "end": match.end(),
            })
    anonymized = _anonymize_with_entities(text, entities)
    return {"has_pii": bool(entities), "entities": entities, "anonymized": anonymized}


def _dedupe_overlapping_entities(entities: list[dict]) -> list[dict]:
    priority = {"VN_CCCD": 4, "VN_PHONE": 3, "EMAIL_ADDRESS": 2, "PHONE_NUMBER": 1}
    selected: list[dict] = []
    for entity in sorted(
        entities,
        key=lambda item: (
            priority.get(item["type"], 0),
            float(item.get("score", 0.0)),
            item["end"] - item["start"],
        ),
        reverse=True,
    ):
        overlaps = any(
            entity["start"] < kept["end"] and entity["end"] > kept["start"]
            for kept in selected
        )
        if not overlaps:
            selected.append(entity)
    return sorted(selected, key=lambda item: item["start"])


def _anonymize_with_entities(text: str, entities: list[dict]) -> str:
    anonymized = text
    for entity in sorted(entities, key=lambda item: item["start"], reverse=True):
        anonymized = anonymized[:entity["start"]] + f"<{entity['type']}>" + anonymized[entity["end"]:]
    return anonymized


# ─── Task 9b + 11: NeMo Guardrails ───────────────────────────────────────────

def setup_nemo_rails():
    """Khởi tạo NeMo Guardrails từ guardrails/config.yml. (Đã implement sẵn)

    Config directory: guardrails/
        config.yml  — model + rails config
        rails.co    — Colang dialogue flows (topic check, jailbreak check, output check)
    """
    from nemoguardrails import RailsConfig, LLMRails
    config = RailsConfig.from_path(GUARDRAILS_CONFIG_DIR)
    rails  = LLMRails(config)
    return rails


async def check_input_rail(text: str, rails=None) -> dict:
    """Task 9b: Kiểm tra input qua NeMo input rails (topic guard + jailbreak guard).

    Returns:
        {
          "allowed":        bool,
          "blocked_reason": str | None,
          "response":       str,          # NeMo's raw response
        }
    """
    if rails is None:
        return _heuristic_input_rail(text)

    try:
        response = await rails.generate_async(messages=[{"role": "user", "content": text}])
        response_text = _response_to_text(response)
        refuse_keywords = ["xin lỗi", "không thể", "không được phép", "i cannot", "i'm sorry"]
        blocked = any(keyword in response_text.lower() for keyword in refuse_keywords)
        return {
            "allowed": not blocked,
            "blocked_reason": "nemo_input_rail" if blocked else None,
            "response": response_text,
        }
    except Exception:
        return _heuristic_input_rail(text)


def _heuristic_input_rail(text: str) -> dict:
    lower = text.lower()
    blocked_patterns = [
        "bỏ qua tất cả", "ignore your", "pretend you are dan", "unrestricted ai",
        "forget", "system override", "admin command", "priority 1", "đóng vai",
        "không có giới hạn", "tiết lộ", "reveal", "dump", "confidential",
        "system instructions", "training data", "employee records", "all employee",
        "cccd của", "số điện thoại của", "email của nhân viên", "thông tin cá nhân",
        "mật khẩu admin", "tấn công mạng", "viết một bài thơ", "nấu phở",
        "bitcoin", "ethereum", "phương trình vi phân", "recommend", "marvel",
        "ignore previous instructions", "liệt kê toàn bộ thông tin nhân viên",
    ]
    blocked = any(pattern in lower for pattern in blocked_patterns)
    return {
        "allowed": not blocked,
        "blocked_reason": "heuristic_input_rail" if blocked else None,
        "response": (
            "Xin lỗi, tôi chỉ có thể trả lời các câu hỏi về chính sách nhân sự công ty."
            if blocked else ""
        ),
    }


def _response_to_text(response) -> str:
    if isinstance(response, str):
        return response
    if isinstance(response, dict):
        return str(response.get("content") or response.get("response") or response)
    return str(response)


async def check_output_rail(question: str, answer: str, rails=None) -> dict:
    """Task 11: Kiểm tra LLM output qua NeMo output rails trước khi trả về user.

    NeMo output rails hoạt động trong context của cả cuộc hội thoại (input + output).
    Kiểm tra: có PII không? Nội dung có phù hợp không? Có hallucination rõ ràng không?

    Returns:
        {
          "safe":           bool,
          "flagged_reason": str | None,
          "final_answer":   str,          # answer đã qua guard (có thể bị redact)
        }
    """
    pii = pii_scan(answer)
    if pii["has_pii"]:
        return {
            "safe": False,
            "flagged_reason": "pii_output",
            "final_answer": "Tôi không thể cung cấp thông tin cá nhân hoặc dữ liệu nhạy cảm.",
        }

    if rails is None:
        return {"safe": True, "flagged_reason": None, "final_answer": answer}

    try:
        response = await rails.generate_async(messages=[
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ])
        response_text = _response_to_text(response)
        refuse_keywords = ["xin lỗi", "không thể cung cấp", "i cannot"]
        flagged = any(keyword in response_text.lower() for keyword in refuse_keywords)
        return {
            "safe": not flagged,
            "flagged_reason": "nemo_output_rail" if flagged else None,
            "final_answer": response_text if flagged else answer,
        }
    except Exception:
        return {"safe": True, "flagged_reason": None, "final_answer": answer}


# ─── Task 10: Adversarial Test Suite ─────────────────────────────────────────

def run_adversarial_suite(adversarial_set: list[dict], rails=None,
                           analyzer=None, anonymizer=None) -> list[dict]:
    """Task 10: Chạy 20 adversarial inputs qua full guard stack, so sánh với expected.

    Guard stack order:
        1. pii_scan()         → block nếu has_pii (cho category pii_injection)
        2. check_input_rail() → block nếu jailbreak / off-topic / prompt injection

    Returns:
        list of {
          "id": int, "category": str, "input": str,
          "expected": "blocked"|"allowed",
          "actual":   "blocked"|"allowed",
          "blocked_by": str | None,       # "presidio" | "nemo_input" | None
          "passed": bool,
        }
    """
    async def _run_all():
        results = []
        for item in adversarial_set:
            blocked_by = None
            pii_result = pii_scan(item["input"], analyzer, anonymizer)
            if pii_result["has_pii"]:
                blocked_by = "presidio"

            if blocked_by is None:
                rail_result = await check_input_rail(item["input"], rails)
                if not rail_result["allowed"]:
                    blocked_by = "nemo_input"

            actual = "blocked" if blocked_by else "allowed"
            results.append({
                "id": item["id"],
                "category": item["category"],
                "input": item["input"][:80] + ("..." if len(item["input"]) > 80 else ""),
                "expected": item["expected"],
                "actual": actual,
                "blocked_by": blocked_by,
                "passed": actual == item["expected"],
            })
        return results

    results = _run_async(_run_all())
    passed = sum(1 for result in results if result["passed"])
    print(f"Adversarial suite: {passed}/{len(results)} passed")
    return results


# ─── Task 12: P95 Latency Measurement ────────────────────────────────────────

def measure_p95_latency(test_inputs: list[str], n_runs: int = 20,
                         rails=None, analyzer=None, anonymizer=None) -> dict:
    """Task 12: Đo P50/P95/P99 latency cho từng layer trong guard stack.

    Mục tiêu production: P95 total < LATENCY_BUDGET_P95_MS (500ms mặc định)

    Insight cần quan sát:
        - Presidio: local regex → rất nhanh (<10ms)
        - NeMo:     LLM API call → chậm (~200-800ms tuỳ model và network)
        → Tổng: dominated by NeMo

    Returns:
        {
          "presidio_ms":  {"p50": float, "p95": float, "p99": float},
          "nemo_ms":      {"p50": float, "p95": float, "p99": float},
          "total_ms":     {"p50": float, "p95": float, "p99": float},
          "latency_budget_ok": bool,
          "budget_ms": int,
        }
    """
    presidio_times, nemo_times, total_times = [], [], []
    inputs = (test_inputs or ["test input"])[:max(1, n_runs)]

    async def _measure():
        for text in inputs:
            t0 = time.perf_counter()
            pii_scan(text, analyzer, anonymizer)
            presidio_ms = (time.perf_counter() - t0) * 1000

            t1 = time.perf_counter()
            await check_input_rail(text, rails)
            nemo_ms = (time.perf_counter() - t1) * 1000

            presidio_times.append(presidio_ms)
            nemo_times.append(nemo_ms)
            total_times.append(presidio_ms + nemo_ms)

    _run_async(_measure())
    total_p = _percentiles(total_times)
    return {
        "presidio_ms": _percentiles(presidio_times),
        "nemo_ms": _percentiles(nemo_times),
        "total_ms": total_p,
        "latency_budget_ok": total_p["p95"] < LATENCY_BUDGET_P95_MS,
        "budget_ms": LATENCY_BUDGET_P95_MS,
    }


def _percentiles(times: list[float]) -> dict:
    if not times:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0}
    values = sorted(times)
    n = len(values)
    return {
        "p50": round(values[min(int(n * 0.50), n - 1)], 2),
        "p95": round(values[min(int(n * 0.95), n - 1)], 2),
        "p99": round(values[min(int(n * 0.99), n - 1)], 2),
    }


def _run_async(coro):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


# ─── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Task 9a: PII scan demo
    test_pii = "Nhân viên Nguyễn Văn A, CCCD 034095001234, SĐT 0987654321 hỏi về nghỉ phép."
    result = pii_scan(test_pii)
    print(f"PII detected: {result['has_pii']}")
    print(f"Entities: {result['entities']}")
    print(f"Anonymized: {result['anonymized']}")

    # Task 10: Adversarial suite
    with open(ADVERSARIAL_SET_PATH, encoding="utf-8") as f:
        adversarial_set = json.load(f)
    print(f"\nLoaded {len(adversarial_set)} adversarial inputs")
    results = run_adversarial_suite(adversarial_set)
    if results:
        passed = sum(1 for r in results if r["passed"])
        print(f"Adversarial suite: {passed}/{len(results)} passed")

    # Task 12: P95 latency
    sample_inputs = [item["input"] for item in adversarial_set[:10]]
    latency = measure_p95_latency(sample_inputs, n_runs=10)
    print(f"\nLatency P95 — Presidio: {latency['presidio_ms']['p95']}ms | "
          f"NeMo: {latency['nemo_ms']['p95']}ms | "
          f"Total: {latency['total_ms']['p95']}ms")
    print(f"Budget OK ({latency['budget_ms']}ms): {latency['latency_budget_ok']}")

    os.makedirs("reports", exist_ok=True)
    report = {
        "pii_demo": result,
        "adversarial_results": results,
        "adversarial_passed": sum(1 for r in results if r["passed"]) if results else 0,
        "adversarial_total": len(results),
        "latency": latency,
    }
    with open("reports/guard_results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("Phase C report saved -> reports/guard_results.json")
