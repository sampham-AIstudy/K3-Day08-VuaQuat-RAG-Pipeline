# VinUniversity Services RAG Chatbot

Sản phẩm nhóm xây dựng trợ lý hỏi đáp về chính sách và dịch vụ VinUniversity. Hệ thống thu thập tài liệu công khai, chuẩn hóa sang Markdown, kết hợp semantic search và BM25, rerank bằng RRF/Jina, fallback PageIndex và sinh câu trả lời có citation bằng Gemini.

## Tính Năng

- Giao diện hội thoại Streamlit và lịch sử các lượt hỏi đáp.
- Câu hỏi follow-up sử dụng hai lượt hội thoại gần nhất làm ngữ cảnh.
- Hybrid retrieval: multilingual semantic search kết hợp BM25.
- RRF với smoothing constant `k=60`; hỗ trợ Jina cross-encoder khi có API key.
- PageIndex vectorless fallback; tự chuyển sang structural search local nếu API không khả dụng.
- Gemini generation với citation; extractive fallback khi LLM lỗi hoặc hết quota.
- Hiển thị tài liệu nguồn, đoạn evidence, backend retrieval và score.
- Citation dạng `[1]`, `[2]` liên kết tới evidence tương ứng và cho phép tải đúng PDF nguồn.
- Golden dataset 15 câu, đánh giá A/B và bốn metric RAGAS.

## Dữ Liệu

Corpus hiện gồm 10 tài liệu VinUniversity:

| Nhóm | Nội dung |
|---|---|
| Legal | Academic regulations, international student handbook, library borrowing privilege, library services, tuition and financial support |
| News/Services | Alumni engagement, career opportunities, giving, student information portal, sustainability |

File gốc nằm trong `data/landing/`. File Markdown sau chuẩn hóa nằm trong `data/standardized/`. Năm trang news được lưu thủ công dưới dạng PDF; JSON sidecar giữ title, thời gian thu thập và nội dung Markdown. URL nguồn cần được cập nhật khi có URL chính xác.

## Kiến Trúc

```text
Public PDF / service pages
          |
          v
 data/landing/ -> MarkItDown -> data/standardized/
                                      |
                         Recursive chunks (800/120)
                                      |
                multilingual MiniLM embeddings
                                      |
Question -----------------------------+----------------------+
   |                                                         |
   +-> Semantic search / Chroma                              |
   +-> BM25 lexical search                                  |
              |                                              |
              +-> RRF fusion (k=60) -> optional Jina rerank |
                                      |                      |
                         original cosine < 0.48              |
                                      +-> PageIndex fallback-+
                                      |
                      reorder + grounded context
                                      |
                 Gemini / extractive cited generation
                                      |
                           Streamlit chatbot
```

Điều kiện fallback sử dụng **cosine similarity gốc** từ semantic search. Không dùng điểm RRF để quyết định fallback vì RRF chỉ thể hiện thứ hạng và top score thường quanh `0.016` với `k=60`.

## Cấu Trúc Chính

```text
app.py                                # Streamlit chatbot
src/task1_collect_legal_docs.py       # Task 1 starter
src/task2_crawl_news.py               # Task 2 starter
src/task3_convert_markdown.py         # Task 3 starter
src/individual_tasks_1_3.py           # Workflow cá nhân Task 1-3
src/task4_chunking_indexing.py        # Chunking, embedding, Chroma
src/task5_semantic_search.py          # Semantic + local HyDE search
src/task6_lexical_search.py           # BM25 + TF-IDF
src/task7_reranking.py                # RRF, MMR, optional Jina
src/task8_pageindex_vectorless.py     # PageIndex + local fallback
src/task9_retrieval_pipeline.py       # Hybrid retrieval pipeline
src/task10_generation.py              # Gemini/cited generation
group_project/evaluation/             # Golden dataset, runner, report
DEMO_GUIDE.md                         # Kịch bản demo 7 phút
```

## Cài Đặt

Yêu cầu Python 3.11.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Nếu PowerShell chặn activate script:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
```

## Cấu Hình

Tạo `.env` tại thư mục gốc. Không commit file này.

```dotenv
# Bắt buộc để sinh câu trả lời trong cấu hình demo hiện tại
GEMINI_API_KEY=your_key
GEMINI_MODEL=gemini-2.5-flash

# Tùy chọn
PAGEINDEX_API_KEY=your_pageindex_key
JINA_API_KEY=your_jina_key
RERANK_METHOD=rrf
```

`RERANK_METHOD` nhận `rrf`, `cross_encoder` hoặc `mmr`. Khi thiếu key Gemini, hệ thống dùng extractive fallback hoặc grounded refusal. Khi thiếu PageIndex/Jina key, pipeline vẫn chạy local.

## Chuẩn Bị Dữ Liệu Và Index

Nếu cần chạy lại Task 1-3:

```powershell
python src\individual_tasks_1_3.py import-legal
python src\individual_tasks_1_3.py convert
```

Tạo lại Chroma index sau khi corpus thay đổi:

```powershell
python -m src.task4_chunking_indexing
```

Cần chạy lại lệnh này sau khi cập nhật metadata nguồn để các chunk trong Chroma có `pdf_path`. PDF hiện được liên kết ở cấp tài liệu; liên kết tới đúng số trang chỉ xuất hiện khi chunk có thêm metadata `page_number`.

`chroma_db/` là artifact local sinh lại được, không phải source of truth của corpus.

## Chạy Chatbot

```powershell
streamlit run app.py
```

Mở `http://localhost:8501`. Các câu hỏi demo khuyến nghị:

1. `Sinh viên được đặt phòng học nhóm trong bao lâu?`
2. `Có thể đặt trước bao lâu và nếu đến muộn thì sao?`
3. `Học phí được thanh toán vào thời điểm nào?`
4. `VinUniversity có chính sách bảo hiểm xe trên sao Hỏa không?`

Câu 1 kiểm tra retrieval/citation, câu 2 kiểm tra follow-up memory, câu 3 kiểm tra corpus học phí, câu 4 kiểm tra PageIndex fallback và grounded refusal.

## Kiểm Thử

Chạy toàn bộ 35 test Task 1-10:

```powershell
python -m pytest tests\test_individual.py -v
```

Chạy theo checkpoint:

```powershell
python -m pytest tests\test_individual.py -k "Task1 or Task2 or Task3"
python -m pytest tests\test_individual.py -k "Task4 or Task5 or Task6"
python -m pytest tests\test_individual.py -k "Task7 or Task8"
python -m pytest tests\test_individual.py -k "Task9 or Task10"
```

## Evaluation

Golden dataset tại `evaluation/golden_dataset.json` có 15 câu, expected answer, expected context và expected source.

Chạy A/B nhanh, không gọi LLM judge:

```powershell
python -m group_project.evaluation.eval_pipeline --mode quick
```

Chạy RAGAS bằng Gemini trên 5 câu để hạn chế rate limit:

```powershell
python -m group_project.evaluation.eval_pipeline --mode ragas --limit 5
```

Hai cấu hình so sánh:

- Config A: semantic + BM25 + RRF rerank.
- Config B: semantic + BM25, không final rerank.

Báo cáo sinh tại `evaluation/results.md`, gồm Faithfulness, Answer Relevance, Context Recall, Context Precision, bottom-3 và đề xuất cải tiến. Quick mode dùng deterministic retrieval proxy; điểm RAGAS mới là điểm LLM-judged dùng cho báo cáo cuối.

## Phân Công

| Thành viên / nhánh | MSSV | Vai trò chính | Trạng thái |
|---|---|---|---|
| Nguyễn Đỗ Khải Hoàn (`khaihoan`) | Cập nhật sau | Data pipeline, retrieval integration, Streamlit demo, documentation | Hoàn thành |
| Lê Thành Vinh (`Le-Thanh-Vinh`) | Cập nhật sau | Thành viên nhóm / tích hợp theo nhánh | Chờ merge |
| Nguyễn Văn Duy (`nguyenvanduy`) | Cập nhật sau | Thành viên nhóm / tích hợp theo nhánh | Chờ merge |
| Thành viên thứ tư | Cập nhật sau | Evaluation và QA | Cập nhật sau |

Các tên/MSSV còn thiếu cần được trưởng nhóm cập nhật trước khi nộp chính thức. Không suy đoán MSSV từ tên nhánh GitHub.

## Demo

Kịch bản, phân vai, câu hỏi mẫu và phương án dự phòng nằm trong [`../DEMO_GUIDE.md`](../DEMO_GUIDE.md).

## Hạn Chế

- Năm trang news hiện thiếu URL nguồn đã xác minh trong metadata.
- PageIndex và Jina phụ thuộc quota/dịch vụ bên ngoài; local fallback được dùng khi lỗi.
- Threshold cosine `0.48` cần tiếp tục hiệu chỉnh trên tập query in-domain/out-of-domain lớn hơn.
- Một số PDF in từ website có text layer kém; workflow dùng text fallback đã kiểm tra từ ngày trước.

## Bảo Mật

- `.env`, PageIndex document IDs và cache tạm được loại khỏi Git.
- Không đưa API key vào screenshot, log, README hoặc commit.
- Chỉ sử dụng tài liệu công khai và tôn trọng robots policy khi crawl.
