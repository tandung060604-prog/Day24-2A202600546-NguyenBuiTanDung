# CI/CD Blueprint: RAG Eval + Guardrail Stack

**Sinh viên:** Ta Dung  
**Ngày:** 2026-06-30

---

## Guard Stack Architecture

```
User Input
    |
    v (~1.00ms P95)
[Presidio / Regex PII Scan]
    | block if: VN_CCCD / VN_PHONE / EMAIL detected
    | action:   reject + log blocked_by=presidio
    v (~0.03ms P95 in fallback mode)
[NeMo Input Rail / Heuristic Fallback]
    | block if: off-topic / jailbreak / prompt injection / PII request
    | action:   reject + safe refusal
    v
[RAG Pipeline (Day 18-compatible)]
    | M1 Chunk -> M2 Search -> M3 Rerank -> GPT-4o-mini when network is available
    v
[NeMo Output Rail / PII Output Check]
    | flag if: PII or sensitive response appears in answer
    | action:   replace with safe response
    v
User Response
```

---

## Latency Budget

| Layer | P50 (ms) | P95 (ms) | P99 (ms) | Budget |
|---|---:|---:|---:|---:|
| Presidio PII | 0.54 | 1.00 | 1.00 | <10ms |
| NeMo Input Rail | 0.01 | 0.03 | 0.03 | <300ms |
| RAG Pipeline | N/A | N/A | N/A | <2000ms |
| NeMo Output Rail | N/A | N/A | N/A | <300ms |
| **Total Guard** | 0.55 | **1.02** | 1.02 | **<500ms** |

**Budget OK?** Yes  
**Comment:** P95 guard latency đạt budget trong môi trường lab. Số NeMo hiện là fallback/heuristic path; khi bật NeMo LLM thật, layer input/output rail sẽ là bottleneck chính và cần đo lại.

---

## CI/CD Gates (phải pass trước khi merge to main)

```yaml
# .github/workflows/rag_eval.yml
- name: RAGAS Quality Gate
  run: python src/phase_a_ragas.py
  env:
    MIN_FAITHFULNESS: 0.75
    MIN_AVG_SCORE: 0.65

- name: Guardrail Gate
  run: pytest tests/test_phase_c.py -k "test_adversarial_suite_pass_rate"
  # lab gate: >= 15/20; current run: 20/20

- name: Latency Gate
  run: python -c "from src.phase_c_guard import measure_p95_latency; print(measure_p95_latency(['test'], n_runs=1))"
  # P95 total guard latency < 500ms
```

---

## Monitoring Dashboard (production)

| Metric | Alert Threshold | Action |
|---|---|---|
| RAGAS faithfulness (daily sample) | < 0.70 | Review prompt/context examples |
| RAGAS context_precision | < 0.30 | Tune reranker and metadata filters |
| Adversarial block rate | < 80% | Add attack patterns to rails |
| Guard P95 latency | > 600ms | Profile NeMo/API latency and cache safe decisions |
| PII detected count | spike >10/hour | Security review and incident triage |

---

## Kết quả thực tế từ Lab

| | Kết quả |
|---|---:|
| RAGAS avg_score (50q) | 0.5253 |
| Worst metric | context_precision |
| Dominant failure distribution | factual |
| Cohen's kappa | 0.2857 |
| Adversarial pass rate | 20 / 20 |
| Guard P95 latency | 1.02 ms |

---

## Nhận xét & Cải tiến

Pipeline đạt yêu cầu lab cơ bản: đủ 50 answers, đủ 3 report JSON, adversarial guard pass 20/20 và latency dưới budget. Điểm yếu lớn nhất của RAG là `context_precision`, cho thấy retriever lấy nhiều context nhiễu hơn cần thiết. Với production thật, bước tiếp theo nên là metadata/version filtering cho policy hiện hành, reranking tốt hơn cho multi-hop, và đo lại guard latency khi dùng NeMo LLM thật thay vì fallback heuristic.
