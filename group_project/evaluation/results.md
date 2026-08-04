# RAG Evaluation Results

**Framework:** Deterministic offline proxy (demo mode)

## Overall Scores

| Metric | Config A: hybrid + rerank | Config B: no final rerank | Delta |
|---|---:|---:|---:|
| Faithfulness | 0.493 | 0.613 | -0.120 |
| Answer relevance | 0.493 | 0.613 | -0.120 |
| Context recall | 0.933 | 0.800 | +0.133 |
| Context precision | 0.400 | 0.307 | +0.093 |
| **Average** | **0.580** | **0.583** | **-0.003** |

## A/B Analysis

Config A uses semantic + BM25 fusion followed by RRF reranking. Config B uses the same hybrid candidates without the final reranking stage.

## Worst Performers

| # | Question | Average | Expected source |
|---:|---|---:|---|
| 1 | Điều gì xảy ra nếu không đến phòng học trong 10 phút đầu? | 0.167 | vinuni-library-services.md |
| 2 | Có thể đặt trước phòng học thư viện sớm tối đa bao lâu? | 0.350 | vinuni-library-services.md |
| 3 | Một nhóm được đặt phòng học thư viện tối đa bao lâu mỗi lượt? | 0.362 | vinuni-library-services.md |

## Recommendations

1. Add verified source URLs to the five manually saved news documents.
2. Tune the cosine fallback threshold on in-domain and out-of-domain validation queries.
3. Expand thin library/news pages and rerun indexing before the final RAGAS evaluation.

> Quick mode metrics are deterministic retrieval proxies. Use `--mode ragas` for LLM-judged final scores.
