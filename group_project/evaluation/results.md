# RAG Evaluation Results

- Generated: 2026-08-04T08:10:35.529955+00:00
- Dataset: 32 VinUni golden questions
- Judge: `local` (deterministic proxy metrics)
- Generation: `extractive`
- Retrieval depth: `top_k=5`

## Overall Scores

| Config | Faithfulness | Answer Relevance | Context Recall | Context Precision | Average |
|---|---:|---:|---:|---:|---:|
| `hybrid_rrf` | 0.958 | 0.455 | 0.729 | 0.675 | **0.704** |
| `dense_only` | 1.000 | 0.443 | 0.737 | 0.675 | **0.714** |

## A/B Comparison

- **Config A - `hybrid_rrf`:** semantic retrieval + TF-IDF lexical retrieval, then RRF fusion.
- **Config B - `dense_only`:** semantic cosine retrieval only, without lexical fusion.
- **Result:** `dense_only` has the higher aggregate score in this run.

RRF is compared through retrieval quality metrics rather than raw RRF scores because RRF scores encode rank, not calibrated relevance.
Router robustness accuracy on conversational, out-of-scope, and safety cases: **1.000**.

## Worst Performers

Bottom five records from `dense_only`, sorted by mean metric score:

| # | Question | Faithfulness | Relevance | Recall | Precision | Likely failure stage |
|---:|---|---:|---:|---:|---:|---|
| 1 | Phí yêu cầu mỗi bản bảng điểm hoặc giấy xác nhận tiêu chuẩn là bao nhiêu? | 1.000 | 0.012 | 0.189 | 0.000 | retrieval: `context_precision` |
| 2 | Sinh viên tải bảng điểm không chính thức ở đâu và có thể chứng thực bản đó không? | 1.000 | 0.538 | 0.200 | 0.000 | retrieval: `context_precision` |
| 3 | Cổng đăng ký học phần Spring 2026 mở vào thời điểm nào? | 1.000 | 0.100 | 0.507 | 0.200 | generation: `answer_relevance` |
| 4 | Phí giữ học bổng hoặc hỗ trợ tài chính là bao nhiêu và có được hoàn lại không? | 1.000 | 0.037 | 0.464 | 0.333 | generation: `answer_relevance` |
| 5 | Mã lỗi 800 trên SIS được xử lý thế nào? | 1.000 | 0.500 | 0.400 | 0.000 | retrieval: `context_precision` |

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
