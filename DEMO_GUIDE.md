# Demo CP5 - VinUniversity Services RAG

## Chuẩn bị

```powershell
python -m src.task4_chunking_indexing
python -m group_project.evaluation.eval_pipeline --mode quick
python -m pytest tests/test_individual.py -v
streamlit run app.py
```

Mở `http://localhost:8501`. Không trình chiếu file `.env` hoặc log chứa API key.

## Kịch bản 7 phút

### 1. Bài toán và dữ liệu - 45 giây

- Corpus gồm 10 tài liệu VinUniversity: chính sách học vụ, học phí, thư viện, cẩm nang sinh viên quốc tế và 5 trang dịch vụ/tin tức.
- Dữ liệu gốc nằm trong `data/landing/`; Markdown chuẩn hóa nằm trong `data/standardized/`.
- Mỗi kết quả giữ metadata nguồn để citation và evaluation.

### 2. Kiến trúc retrieval - 60 giây

```text
Question
   |-- Semantic search (multilingual embedding + Chroma)
   |-- BM25 lexical search
   |        |
   |      RRF k=60 -> optional Jina reranker
   |        |
   |   cosine gốc < 0.48
   |        `-> PageIndex / local structural fallback
   `-> Gemini generation -> cited answer
```

Điểm cần nhấn mạnh: fallback so sánh cosine gốc, không so sánh điểm RRF khoảng `0.016`, vì RRF chỉ phản ánh thứ hạng.

### 3. Câu hỏi chính xác - 90 giây

Nhập:

> Sinh viên được đặt phòng học nhóm trong bao lâu?

Kỳ vọng:

- Câu trả lời nêu tối đa 2 giờ/lượt, 2 lượt/ngày, 4 lượt/tuần.
- Câu trả lời có citation.
- Expander nguồn hiển thị `vinuni-library-services.md`, score và đoạn evidence.

### 4. Follow-up có memory - 45 giây

Nhập tiếp:

> Có thể đặt trước bao lâu và nếu đến muộn thì sao?

Kỳ vọng:

- Hệ thống hiểu câu hỏi vẫn nói về phòng học thư viện.
- Trả lời đặt trước tối đa một tuần và phòng được giải phóng nếu không đến trong 10 phút đầu.

### 5. Fallback và refusal - 45 giây

Nhập:

> VinUniversity có chính sách bảo hiểm xe trên sao Hỏa không?

Kỳ vọng:

- Hybrid score thấp kích hoạt PageIndex/structural fallback.
- Khi không có evidence, hệ thống trả lời không thể xác minh thay vì bịa đặt.

### 6. Evaluation A/B - 60 giây

Mở `group_project/evaluation/results.md` và trình bày:

- Golden dataset có 15 câu và expected source.
- Config A: hybrid + final RRF rerank.
- Config B: hybrid, không final rerank.
- Bốn cột metric: faithfulness, answer relevance, context recall, context precision.
- Bottom 3 cho biết câu hỏi/tài liệu cần bổ sung hoặc tune retrieval.

Chạy RAGAS trên 5 câu nếu quota cho phép:

```powershell
python -m group_project.evaluation.eval_pipeline --mode ragas --limit 5
```

### 7. Kết luận - 30 giây

- Pipeline kết hợp semantic và lexical để vừa hiểu nghĩa vừa bắt từ khóa chính xác.
- RRF/Jina cải thiện thứ hạng; PageIndex là fallback vectorless.
- Generation chỉ dùng context, có citation và grounded refusal.

## Phân vai demo

| Vai trò | Nội dung |
|---|---|
| Team Lead | Bài toán, corpus, kiến trúc và bẫy RRF |
| Retrieval | Semantic, BM25, RRF/Jina và fallback threshold |
| Frontend | Hai lượt hỏi đáp, memory, citation và source expander |
| Evaluation | Golden dataset, bảng A/B, bottom 3 và cải tiến |

## Phương án dự phòng

- Gemini lỗi/quota: app vẫn trả grounded refusal và hiển thị sources retrieval.
- PageIndex lỗi: pipeline tự dùng local structural fallback.
- Mạng chậm: dùng hai câu thư viện vì embedding và Chroma đã chạy local.
- Không chạy lại Task 4 ngay trước demo; giữ nguyên `chroma_db/` đã index.
