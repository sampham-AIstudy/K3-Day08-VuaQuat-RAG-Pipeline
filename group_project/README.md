# VinUniversity Policy RAG Chatbot

Web chatbot tra cứu chính sách và dịch vụ VinUniversity từ kho tài liệu đã crawl,
chuẩn hóa và lập chỉ mục trong Task 1-10. Giao diện dùng HTML/CSS/JavaScript thuần;
backend Flask chỉ đóng vai trò API và gọi lại pipeline Python hiện có.

## Tính năng

- Chat trực tiếp trên web, không phụ thuộc Streamlit/Gradio/Chainlit.
- Hybrid retrieval: multilingual semantic search + TF-IDF + RRF.
- PageIndex fallback khi cosine tốt nhất thấp hơn ngưỡng.
- Sinh câu trả lời có citation `[Nguồn: ...]` và xem toàn bộ source chunks.
- Conversation memory theo session; câu hỏi tiếp nối được mở rộng từ lượt hỏi gần nhất.
- MongoDB Atlas lưu lịch sử bền vững; RAM cache giữ hội thoại đang dùng phản hồi nhanh.
- Có chế độ extractive fallback nếu LLM provider không khả dụng.
- Golden dataset 20 câu và A/B evaluation `hybrid_rrf` với `dense_only`.

## Kiến trúc

```text
Browser (HTML/CSS/JS)
        |
        | POST /api/chat + session_id
        v
Flask API local + bounded RAM conversation cache
        |
        +---- MongoDB Atlas (chat history only)
        |
        | current question + recent turns
        v
Task 9 Retrieval
  +-- Task 5: multilingual dense search (Chroma cosine)
  +-- Task 6: TF-IDF lexical search
  +-- Task 7: Reciprocal Rank Fusion
  +-- Task 8: PageIndex fallback when dense cosine < 0.48
        |
        v
Task 10
  document reordering -> grounded prompt -> cited answer
        |
        v
JSON response -> answer + citations + source documents
```

Các file chính:

```text
app.py                                  Flask API và session memory
group_project/web/templates/index.html  Giao diện chat
group_project/web/static/               CSS và JavaScript
group_project/evaluation/golden_dataset.json
group_project/evaluation/eval_pipeline.py
group_project/evaluation/results.md
```

## Chạy local

Từ thư mục gốc repository:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Mở `http://127.0.0.1:8000`. Có thể đổi địa chỉ bằng `RAG_HOST` và `RAG_PORT`.

Đây là local web app: Flask, embedding model, Chroma và RAG đều chạy trên máy. Không
cần deploy một public server; MongoDB Atlas chỉ được dùng để đồng bộ lịch sử chat.

Các biến môi trường tùy chọn trong `.env`:

```dotenv
OPENROUTER_API_KEY=...
LLM_MODEL=openai/gpt-4o-mini
PAGEINDEX_API_KEY=...
MONGODB_URI=mongodb+srv://<username>:<password>@<cluster>.mongodb.net/?retryWrites=true&w=majority
MONGODB_DATABASE=vinuni_rag
MONGODB_COLLECTION=chat_sessions
RAG_PORT=8000
```

### MongoDB Atlas

1. Tạo cluster và database user trên Atlas.
2. Trong Network Access, cho phép IP hiện tại của máy chạy app.
3. Dán connection string vào `MONGODB_URI` trong `.env`; URL-encode username/password
   nếu có ký tự đặc biệt.
4. Chạy `python app.py`. App tự tạo collection và unique index `session_id`.

Mỗi session giữ tối đa 100 lượt hỏi đáp. Lượt chat đang mở được cache trong RAM;
restart app sẽ nạp lại lịch sử bằng `session_id` lưu trong `localStorage` của trình duyệt.
Nếu Atlas tạm mất kết nối, chat vẫn chạy bằng RAM và `/api/health` báo `degraded`.

Không có LLM key, ứng dụng vẫn trả evidence extractive kèm citation. PageIndex chỉ hoạt
động sau khi tài khoản đã có tài liệu; nếu PageIndex rỗng, Task 9 trả hybrid evidence
với metadata `fallback_attempted=true`.

## API

| Method | Endpoint | Mục đích |
|---|---|---|
| `GET` | `/` | Giao diện HTML |
| `GET` | `/api/health` | Trạng thái Chroma index và cấu hình LLM |
| `GET` | `/api/history` | Lịch sử của `X-Session-ID` |
| `POST` | `/api/chat` | Hỏi đáp RAG; nhận `message`, `session_id`, `top_k` |
| `DELETE` | `/api/session/<id>` | Xóa hội thoại hiện tại |

Ví dụ request:

```json
{
  "message": "Điều kiện duy trì học bổng đầu vào là gì?",
  "session_id": "demo-session-001",
  "top_k": 5
}
```

RAM cache có TTL 6 giờ và tối đa 200 session. MongoDB Atlas là persistent store; app
không đưa prompt, API key hoặc toàn bộ Chroma corpus lên MongoDB.

## Evaluation

### Offline regression

Chạy đủ 20 câu, hai config và tạo lại `results.md` cùng `latest_results.json`:

```powershell
$env:HF_HUB_OFFLINE="1"
$env:TRANSFORMERS_OFFLINE="1"
python -m group_project.evaluation.eval_pipeline
```

Chế độ này dùng deterministic proxy metrics và extractive generation, phù hợp kiểm
tra nhanh sau mỗi thay đổi. Báo cáo luôn ghi rõ `judge=local` để không nhầm với điểm
LLM judge.

### Official RAGAS

```powershell
pip install -r requirements-eval.txt
python -m group_project.evaluation.eval_pipeline --judge ragas --generation llm
```

RAGAS collections API chấm đủ bốn metric:

- Faithfulness
- Answer Relevance
- Context Recall
- Context Precision

Judge dùng `OPENROUTER_API_KEY` hoặc `OPENAI_API_KEY`; Answer Relevance dùng embedding
multilingual local. Một lượt đầy đủ gọi judge nhiều lần, vì vậy cần kiểm tra quota trước
buổi demo. Có thể smoke test bằng `--limit 2`, nhưng báo cáo cuối phải chạy đủ 15+ câu.

Trên Windows nên chạy official RAGAS bằng Python 3.11-3.13. Python 3.14 hiện chưa có
wheel `scikit-network`, nên `pip` sẽ yêu cầu C++ Build Tools; chatbot và local evaluation
không phụ thuộc gói này và vẫn chạy trên Python 3.14.

## Kiểm thử

```powershell
pytest tests/test_individual.py tests/test_group_project.py -v
```

## Phân công

| Thành viên | MSSV | Phạm vi | Trạng thái |
|---|---|---|---|
| Phạm Văn Sâm | 2A202601837 | Data pipeline Task 1-4, retrieval Task 5-9, generation Task 10, Flask web và evaluation | Hoàn thành |

Nhóm cập nhật thêm thành viên và phần việc thực tế trước khi nộp repository chung.

## Giới hạn hiện tại

- Một số PDF scan tạo Markdown ngắn; cần OCR tốt hơn rồi rebuild Chroma.
- PageIndex remote phải được upload tài liệu riêng trước khi fallback thật sự có kết quả.
- Citation xác nhận nguồn chunk, không thay thế việc đọc văn bản chính thức mới nhất.
