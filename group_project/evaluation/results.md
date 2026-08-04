# RAG Evaluation Results

- Generated: 2026-08-04T04:32:55.685471+00:00
- Dataset: 20 VinUni golden questions
- Judge: `local` (deterministic proxy metrics)
- Generation: `extractive`
- Retrieval depth: `top_k=5`

## Overall Scores

| Config | Faithfulness | Answer Relevance | Context Recall | Context Precision | Average |
|---|---:|---:|---:|---:|---:|
| `hybrid_rrf` | 1.000 | 0.373 | 0.599 | 0.558 | **0.633** |
| `dense_only` | 1.000 | 0.201 | 0.667 | 0.638 | **0.626** |

## A/B Comparison

- **Config A - `hybrid_rrf`:** semantic retrieval + TF-IDF lexical retrieval, then RRF fusion.
- **Config B - `dense_only`:** semantic cosine retrieval only, without lexical fusion.
- **Result:** `hybrid_rrf` has the higher aggregate score in this run.

RRF is compared through retrieval quality metrics rather than raw RRF scores because RRF scores encode rank, not calibrated relevance.

## Worst Performers

Bottom five records from `hybrid_rrf`, sorted by mean metric score:

| # | Question | Faithfulness | Relevance | Recall | Precision | Likely failure stage |
|---:|---|---:|---:|---:|---:|---|
| 1 | Sinh viên tải bảng điểm không chính thức ở đâu và có thể chứng thực bản đó không? | 1.000 | 0.385 | 0.100 | 0.000 | retrieval: `context_precision` |
| 2 | Học phí của sinh viên có thay đổi trong quá trình học hoặc thời gian bảo lưu không? | 1.000 | 0.455 | 0.092 | 0.000 | retrieval: `context_precision` |
| 3 | Phí yêu cầu mỗi bản bảng điểm hoặc giấy xác nhận tiêu chuẩn là bao nhiêu? | 1.000 | 0.286 | 0.357 | 0.000 | retrieval: `context_precision` |
| 4 | Học bổng Vinschool-VinUni 5% có yêu cầu gia hạn hằng năm không? | 1.000 | 0.455 | 0.237 | 0.000 | retrieval: `context_precision` |
| 5 | Năm 2026, khi nào có giấy chứng nhận tốt nghiệp tạm thời và khi nào nhận bộ hồ sơ bằng chính thức? | 1.000 | 0.583 | 0.143 | 0.000 | retrieval: `context_precision` |

## Recommendations

1. Improve PDF extraction/OCR for short legal Markdown files, then rebuild Chroma to increase context recall.
2. Tune `top_k` and the dense threshold on this golden set; keep the fallback decision based on raw cosine, never RRF score.
3. Add source-aware deduplication after RRF so near-identical chunks do not reduce context precision.
4. Run `--judge ragas --generation llm` before the final presentation for official LLM-judge scores; use the local mode for fast regression checks.

## Reproduce

```bash
python -m group_project.evaluation.eval_pipeline
python -m group_project.evaluation.eval_pipeline --judge ragas --generation llm
```

> Local scores are transparent regression proxies, not a substitute for the official RAGAS LLM judge. The report records the judge mode to prevent mixing the two.
