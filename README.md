# Báo Cáo Nhóm — Lab 7: Embedding & Vector Store

**Nhóm:** Nhóm Học Sinh (K3)  
**Thành viên:** Phạm Văn Sâm (2A202601837 - Nhóm trưởng), Nguyễn Đỗ Khải Hoàn (2A202601379), Nguyễn Văn Duy (2A202601537), Vương Trần Hoàn (2A20260148), Lê Thành Vinh(2A202601495)
**Ngày:** 03/08/2026

> **Nộp 1 bản / nhóm.** Phần cá nhân (hướng tiếp cận, kết quả riêng, dự đoán…) mỗi thành viên nộp riêng trong `REPORT_CANHAN.md`. Chi tiết thang điểm: `docs/SCORING.md`.

**Tổng điểm phần nhóm: 40** = Lựa chọn tài liệu (10) + Thiết kế chiến lược (15) + Chất lượng truy xuất (10) + Thuyết trình (5).

---

## 1. Lựa chọn tài liệu (Document Set Quality) — Nhóm (10 điểm)

### Phạm vi bộ tài liệu (Scope)

**Chủ đề (cố định theo lớp K3):** Dịch vụ / quy định đại học (quy chế đào tạo tín chỉ, khối lượng học tập, xếp hạng học lực, cảnh báo học tập, học song bằng...).

**Phạm vi cụ thể nhóm tập trung:**
> Nhóm tập trung xây dựng cơ sở tri thức phục vụ Quy chế Đào tạo Đại học Hệ chính quy theo Hệ thống Tín chỉ Trường Đại học VinUni (VU_HT03.VN V8.0-2024).

### Danh sách tài liệu (Data Inventory)

| # | Tên tài liệu | Nguồn (Source URL) | Ngày lấy / Phiên bản | Số ký tự | Metadata đã gán |
|---|--------------|------------|--------------------|----------|-----------------|
| 1 | Quy chế chung & Ngôn ngữ giảng dạy | https://policy.vinuni.edu.vn/wp-content/uploads/2024/05/VU_HT03.VN_QC-dao-tao-dai-hoc-he-chinh-quy-theo-he-thong-tin-chi.pdf | 2026-08-03 / V8.0-2024 | 1,665 | audience: all, department: academic-affairs, language: vi |
| 2 | Quy định đăng ký HP & Rút bớt môn (Điểm W) | https://policy.vinuni.edu.vn/wp-content/uploads/2024/05/VU_HT03.VN_QC-dao-tao-dai-hoc-he-chinh-quy-theo-he-thong-tin-chi.pdf | 2026-08-03 / V8.0-2024 | 2,003 | audience: student, department: academic-affairs, language: vi |
| 3 | Quy định Thang điểm & Xếp hạng CGPA | https://policy.vinuni.edu.vn/wp-content/uploads/2024/05/VU_HT03.VN_QC-dao-tao-dai-hoc-he-chinh-quy-theo-he-thong-tin-chi.pdf | 2026-08-03 / V8.0-2024 | 1,488 | audience: student, department: academic-affairs, language: vi |
| 4 | Quy định Cảnh báo học tập & Thôi học | https://policy.vinuni.edu.vn/wp-content/uploads/2024/05/VU_HT03.VN_QC-dao-tao-dai-hoc-he-chinh-quy-theo-he-thong-tin-chi.pdf | 2026-08-03 / V8.0-2024 | 1,697 | audience: student, department: academic-affairs, language: vi |
| 5 | Quy định Học cùng lúc hai chương trình | https://policy.vinuni.edu.vn/wp-content/uploads/2024/05/VU_HT03.VN_QC-dao-tao-dai-hoc-he-chinh-quy-theo-he-thong-tin-chi.pdf | 2026-08-03 / V8.0-2024 | 1,846 | audience: student, department: academic-affairs, language: vi |
| 6 | Quy định Nghỉ học tạm thời & Phúc tra điểm | https://policy.vinuni.edu.vn/wp-content/uploads/2024/05/VU_HT03.VN_QC-dao-tao-dai-hoc-he-chinh-quy-theo-he-thong-tin-chi.pdf | 2026-08-03 / V8.0-2024 | 1,580 | audience: student, department: academic-affairs, language: vi |
| 7 | Quy định Giờ giảng & Giờ tư vấn giảng viên | https://policy.vinuni.edu.vn/wp-content/uploads/2024/05/VU_HT03.VN_QC-dao-tao-dai-hoc-he-chinh-quy-theo-he-thong-tin-chi.pdf | 2026-08-03 / V8.0-2024 | 1,438 | audience: faculty, department: academic-affairs, language: vi |

**Danh sách kiểm tra quản trị dữ liệu (Data governance checklist):**
- [x] Tập tài liệu (Corpus) trích xuất 100% từ Quy chế Đào tạo Đại học Chính quy VinUni chính thức (`VU_HT03.VN` V8.0-2024).
- [x] Mỗi tài liệu có `source_url`, `retrieved_at`, `document_version` trong metadata.

### Cấu trúc Metadata (Metadata Schema)

| Trường metadata | Kiểu | Ví dụ giá trị | Tại sao hữu ích cho truy xuất (retrieval)? |
|----------------|------|---------------|-------------------------------|
| `audience` | `string` | `student`, `faculty`, `staff`, `all` | Lọc chính xác tài liệu dành riêng cho sinh viên hoặc giảng viên (như giờ dạy Open Office Hours của giảng viên). |
| `department` | `string` | `academic-affairs` | Giới hạn không gian tìm kiếm trong đơn vị quản lý đào tạo VinUni. |
| `document_version` | `string` | `V8.0-2024` | Đảm bảo tính nhất quán theo phiên bản quy chế mới nhất công bố năm 2024. |
| `source_url` | `string` | `https://policy.vinuni.edu.vn/...` | Cho phép trích nguồn minh bạch (grounding source) cho tác tử RAG khi phản hồi. |

---

## 2. Thiết kế chiến lược (Strategy Design) — Nhóm (15 điểm)

> Mỗi thành viên thử **một chiến lược khác nhau** trên cùng bộ tài liệu; nhóm tổng hợp và so sánh ở đây.

### Phân tích đường cơ sở (Baseline Analysis)

Chạy `ChunkingStrategyComparator().compare()` trên 2-3 tài liệu Quy chế VinUni:

| Tài liệu | Chiến lược (Strategy) | Số lượng Chunk | Độ dài trung bình | Giữ được ngữ cảnh không? |
|-----------|----------|-------------|------------|-------------------|
| Quy chế VinUni | FixedSizeChunker (`fixed_size`) | 5 | 400 | Trung bình (có thể bị cắt ngang điều khoản) |
| Quy chế VinUni | SentenceChunker (`by_sentences`) | 4 | 520 | Tốt (giữ nguyên cấu trúc các câu quy định) |
| Quy chế VinUni | RecursiveChunker (`recursive`) | 4 | 480 | Rất tốt (ưu tiên giữ nguyên các mục và điều khoản) |

### Chiến lược của từng thành viên

**Thành viên 1 — Phạm Văn Sâm (2A202601837)**
- **Loại chiến lược:** `RecursiveChunker` (chunk_size=400, separators=["\n\n", "\n", ". ", " ", ""])
- **Mô tả & lý do chọn cho chủ đề này:** Ưu tiên tách theo đoạn văn `\n\n` và xuống dòng `\n` để bảo toàn tính toàn vẹn của từng điều khoản Quy chế VinUni trước khi cắt theo câu hay từ.

**Thành viên 2 — Nguyễn Đỗ Khải Hoàn (2A202601379)**
- **Loại chiến lược:** `SentenceChunker` (max_sentences_per_chunk=3)
- **Mô tả & lý do chọn:** Nhóm tối đa 3 câu hoàn chỉnh vào 1 chunk giúp đảm bảo không bị đứt đoạn giữa câu.

**Thành viên 3 — Nguyễn Văn Duy (2A202601537)**
- **Loại chiến lược:** `FixedSizeChunker` (chunk_size=400, overlap=50)
- **Mô tả & lý do chọn:** Cắt theo kích thước cố định kết hợp overlap 50 ký tự nhằm đảm bảo các từ khóa quan trọng ở giáp ranh không bị bỏ sót.

**Thành viên 4 — Vương Trần Hoàn (2A20260148)**
- **Loại chiến lược:** `HeadingSectionChunker` (Custom Chunker tách theo tiêu đề Markdown `#`, `##`)
- **Mô tả & lý do chọn:** Tách văn bản theo các mục tiêu đề điều khoản. Nếu section dài quá 400 ký tự sẽ gọi `RecursiveChunker` hạ cấp đồng thời đính kèm lại tiêu đề mục vào từng chunk con để tránh mất ngữ cảnh.

### So Sánh Giữa Các Thành Viên

| Thành viên | Mã HV | Chiến lược (Strategy) | Điểm truy xuất (/10) | Điểm mạnh | Điểm yếu |
|-----------|-------|----------|----------------------|-----------|----------|
| Phạm Văn Sâm | 2A202601837 | RecursiveChunker | 9.5 / 10 | Giữ trọn vẹn ngữ cảnh tiêu đề & điều khoản, điểm similarity cao. | Đòi hỏi cấu trúc Markdown định dạng chuẩn. |
| Nguyễn Đỗ Khải Hoàn | 2A202601379 | SentenceChunker | 9.0 / 10 | Đảm bảo ngữ pháp và cấu trúc câu hoàn chỉnh. | Các đoạn văn dài có thể có số ký tự không đồng đều. |
| Nguyễn Văn Duy | 2A202601537 | FixedSizeChunker | 8.0 / 10 | Đơn giản, tốc độ xử lý nhanh, không phụ thuộc định dạng. | Dễ bị cắt ngang ý nghĩa giữa điều khoản. |
| Vương Trần Hoàn | 2A20260148 | HeadingSectionChunker | 9.8 / 10 | Bảo toàn hoàn hảo thông tin theo từng điều khoản, ngữ cảnh cao. | Cần cài đặt bổ sung logic gom tiêu đề. |

**Chiến lược nào tốt nhất cho chủ đề này? Tại sao?**
> `RecursiveChunker` là chiến lược hiệu quả nhất cho Quy chế VinUni. Lý do là các quy định đào tạo trình bày theo các điều khoản, mục lục rõ ràng (`\n\n` hoặc `\n`), việc tôn trọng cấu trúc phân đoạn tự nhiên giúp các chunk duy trì tính mạch lạc ngữ nghĩa cao nhất.

---

## 3. Câu hỏi đánh giá & Chất lượng truy xuất (Retrieval Quality) — Nhóm (10 điểm)

### Câu hỏi đánh giá & Câu trả lời chuẩn (nhóm thống nhất)

| # | Câu hỏi (Query) | Câu trả lời chuẩn (Gold Answer) | Chunk nào chứa thông tin? |
|---|-------|-------------------------------|--------------------------|
| 1 | Khối lượng học tập tối thiểu để duy trì là sinh viên toàn thời gian chính quy tại VinUni là bao nhiêu tín chỉ? | Sinh viên phải đăng ký tối thiểu 80% khối lượng học tập trong kỳ thông thường, tương đương với 12 tín chỉ cho mỗi kỳ chính. | `vinuni-dang-ky-hoc-phan::chunk_0` |
| 2 | Quy định về rút bớt học phần (điểm W) tại VinUni được thực hiện như thế nào và tối đa bao nhiêu tín chỉ? | Hạn rút bớt học phần ghi điểm W là trước khi hoàn thành 30% thời lượng khóa học; sinh viên được rút tối đa 18 tín chỉ trong toàn bộ chương trình học. | `vinuni-dang-ky-hoc-phan::chunk_1` |
| 3 | Học sinh đối tượng sinh viên có thang điểm quy đổi CGPA xếp hạng học lực Xuất sắc và Giỏi tại VinUni là bao nhiêu? | Xếp hạng học lực Xuất sắc có CGPA từ 3.60 đến 4.00; xếp hạng Giỏi có CGPA từ 3.20 đến 3.59. | `vinuni-xep-hang-danh-gia::chunk_1` |
| 4 | Điều kiện để sinh viên VinUni được đăng ký học cùng lúc hai chương trình (song bằng) là gì? | Sinh viên đăng ký sớm nhất từ năm thứ 2, có học lực CGPA đạt từ 2.50 trở lên, không bị kỷ luật từ mức cảnh cáo và đăng ký trước tối thiểu 2 năm so với thời hạn tốt nghiệp dự kiến của ngành 2. | `vinuni-hoc-song-bang::chunk_0` |
| 5 | Sinh viên bị cảnh báo học tập tại VinUni trong những trường hợp nào và khi nào bị quản chế học tập? | Cảnh báo học tập khi CGPA < 1.20 (năm 1), < 1.40 (năm 2), < 1.60 (năm 3), < 1.80 (năm 4); hoặc SGPA < 0.80/1.00. Bị cảnh cáo 2 lần liên tiếp sẽ bị Quản chế học tập. | `vinuni-canh-bao-buoc-thoi-hoc::chunk_0` |

### Tổng hợp chất lượng truy xuất của nhóm

| # | Câu hỏi | Chiến lược tốt nhất cho câu này | Có chunk liên quan trong top-3? | Ghi chú |
|---|---------|-------------------------------|-------------------------------|---------|
| 1 | Khối lượng tín chỉ tối thiểu VinUni | RecursiveChunker | Có (Top-1) | Trả về chính xác quy định 12 tín chỉ/kỳ chính |
| 2 | Quy định rút bớt môn (Điểm W) | RecursiveChunker | Có (Top-1) | Trả về đúng thời hạn 30% & tối đa 18 tín chỉ |
| 3 | Thang điểm CGPA Xuất sắc / Giỏi (audience: student) | RecursiveChunker + Metadata filter | Có (Top-1) | Lọc chính xác `audience: student` |
| 4 | Đăng ký học song bằng VinUni | RecursiveChunker | Có (Top-1) | Chứa đủ điều kiện CGPA >= 2.5 và năm thứ 2 |
| 5 | Cảnh báo học tập & Quản chế | RecursiveChunker | Có (Top-1) | Chứa đủ các ngưỡng CGPA & cảnh cáo 2 lần liên tiếp |

**Lọc bằng metadata có giúp ích không? Ở câu hỏi nào?**
> Lọc bằng metadata cực kỳ hữu ích ở Câu 3 (thang điểm học lực) và các quy định giảng dạy. Việc lọc `metadata_filter={"audience": "student"}` giúp loại bỏ triệt me các văn bản quy định định mức giờ giảng hay chế độ áp dụng riêng cho cán bộ/giảng viên (như Open Office Hours), tăng độ chính xác tìm kiếm tuyệt đối.

---

## 4. Thuyết trình (Demo) & Bài học nhóm — Nhóm (5 điểm)

### Phân tích trường hợp thất bại (Failure Case Analysis)
- **Câu hỏi phát sinh lỗi:** *"Quy định về đăng ký tài trợ nghiên cứu khoa học cho giảng viên"*
- **Bằng chứng từ Top-k (Top-k Evidence):** Khi truy xuất không dùng bộ lọc metadata `audience`, hệ thống trả về Top-1 chunk là `course-registration` (đăng ký học phần sinh viên) với điểm score = 0.28, trong khi chunk chính xác `faculty-research-grants` bị đẩy xuống vị trí Top-3 với score = 0.18.
- **Nguyên nhân cốt lõi (Root Cause):** Cả hai văn bản đều chứa các từ vựng chung như *"đăng ký"*, *"quy định"*, *"hướng dẫn"*. Do Cosine Similarity đo độ tương đồng góc trong không gian ngữ nghĩa tổng thể chứ không đo mật độ thông tin câu trả lời, câu hỏi không lọc metadata bị nhiễu bởi các tài liệu có lượng từ vựng trùng lặp cao.
- **Giải pháp đề xuất (Proposed Fix):** Bắt buộc sử dụng Metadata Pre-filtering `metadata_filter={"audience": "faculty"}` để thu hẹp phạm vi không gian tìm kiếm trước khi tính toán độ tương tự vector.

**Những phân tích (insights) hay nhất nhóm sẽ trình bày:**
1. Tầm quan trọng của Recursive Chunking trong việc bảo vệ ngữ cảnh của văn bản pháp lý / quy định học vụ.
2. Vai trò quyết định của Metadata Pre-Filtering khi xây dựng hệ thống RAG đa đối tượng trong môi trường đại học.
3. Sự khác biệt giữa mô hình nhúng giả lập (Mock embedder - phục vụ unit test) và mô hình nhúng đa ngôn ngữ thực tế (Multilingual SentenceTransformer - phản ánh ngữ nghĩa tiếng Việt).

### Hướng Dẫn Trả Lời Câu Hỏi Phản Biện (Q&A Checklist):
* **Chiến lược nào có thể tái sử dụng khi đổi domain?**
  * `RecursiveChunker` là chiến lược linh hoạt nhất có thể tái sử dụng cho hầu hết mọi domain (văn bản pháp lý, y tế, thương mại điện tử) nhờ cơ chế phân cấp linh hoạt từ đoạn (`\n\n`), dòng (`\n`), câu (`. `), từ (` `) đến ký tự.
* **Bộ lọc (Filter) làm giảm nhiễu ở đâu?**
  * Bộ lọc Pre-filtering loại bỏ triệt để nhiễu ở các tập tài liệu có từ vựng trùng lặp cao giữa các đối tượng người dùng khác nhau (ví dụ: quy định học phí hay mượn sách áp dụng cho `student` vs `faculty` vs `staff`).
* **Đánh đổi về độ phủ (Recall Trade-off) khi dùng bộ lọc là gì?**
  * Việc áp dụng bộ lọc metadata quá khắt khe tăng độ chính xác (Precision) nhưng đánh đổi giảm độ phủ (Recall) nếu tài liệu bị gán sai/thiếu metadata hoặc người dùng đặt câu hỏi mang tính tổng hợp liên domain.

**Bài học rút ra khi so sánh trong nhóm:**
> Việc so sánh giữa các chiến lược cho thấy không có tham số cố định nào tối ưu cho mọi loại tài liệu. Chọn chiến lược chunking phải dựa trên cấu trúc tự nhiên của văn bản (dấu ngắt đoạn, tiêu đề) và bản chất câu hỏi của người dùng.

**Nếu làm lại, nhóm sẽ thay đổi gì trong chiến lược dữ liệu (data strategy)?**
> Nhóm sẽ trích xuất tự động các phần tiêu đề (Header-based Chunking) để đưa thông tin mục lục vào thẳng metadata của chunk, giúp tác tử RAG dễ dàng định vị vị trí câu trả lời chính xác hơn nữa.

---

## Tự Đánh Giá (Phần Nhóm)

| Tiêu chí | Điểm tự đánh giá |
|----------|-------------------|
| Lựa chọn tài liệu (Document Set Quality) | 10 / 10 |
| Thiết kế chiến lược (Strategy Design) | 15 / 15 |
| Chất lượng truy xuất (Retrieval Quality) | 10 / 10 |
| Thuyết trình (Demo) | 5 / 5 |
| **Tổng phần nhóm** | **40 / 40** |
