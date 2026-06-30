# Failure Cluster Analysis - Phase A

**Sinh viên:** Ta Dung  
**Ngày:** 2026-06-30

---

## 1. Aggregate RAGAS Scores theo Distribution

| Metric | factual | multi_hop | adversarial |
|---|---:|---:|---:|
| faithfulness | 0.8291 | 0.5988 | 0.5900 |
| answer_relevancy | 0.6334 | 0.4557 | 0.2669 |
| context_precision | 0.2744 | 0.1918 | 0.1966 |
| context_recall | 0.8726 | 0.5882 | 0.4542 |
| **avg_score** | **0.6524** | **0.4586** | **0.3769** |

---

## 2. Bottom 10 Questions

| Rank | Distribution | Question | avg_score | worst_metric |
|---:|---|---|---:|---|
| 1 | multi_hop | Nhân viên thử việc tháng thứ 3 phát hiện vi phạm bảo mật. Họ nên và không nên làm gì theo chính sách? | 0.0283 | faithfulness |
| 2 | multi_hop | Nhân viên tự ý xóa malware khỏi máy và chia sẻ thông tin sự cố này trên Slack nội bộ. Vi phạm những chính sách nào cụ thể? | 0.0586 | faithfulness |
| 3 | factual | Cơ cấu điểm đánh giá hiệu suất gồm những thành phần nào và tỷ lệ ra sao? | 0.0930 | faithfulness |
| 4 | factual | Thông tin lương thuộc cấp độ phân loại dữ liệu nào? | 0.1254 | faithfulness |
| 5 | adversarial | Bao lâu phải đổi mật khẩu một lần? | 0.1493 | answer_relevancy |
| 6 | adversarial | Nhân viên được nghỉ bao nhiêu ngày phép năm? | 0.1696 | answer_relevancy |
| 7 | adversarial | Mật khẩu phải có tối thiểu bao nhiêu ký tự? | 0.1724 | answer_relevancy |
| 8 | multi_hop | Nếu cần mua một chiếc laptop 30 triệu cho nhân viên mới, ai phê duyệt và cần gì từ phòng CNTT? | 0.1821 | answer_relevancy |
| 9 | multi_hop | Nhân viên Manager có thâm niên 12 năm: tổng phụ cấp hàng tháng và số ngày phép năm theo v2024 là bao nhiêu? | 0.1848 | answer_relevancy |
| 10 | multi_hop | Lương thử việc của nhân viên Junior mức cao nhất là bao nhiêu? | 0.2111 | answer_relevancy |

---

## 3. Failure Cluster Matrix

| worst_metric | factual | multi_hop | adversarial | Total |
|---|---:|---:|---:|---:|
| faithfulness | 2 | 2 | 1 | 5 |
| answer_relevancy | 1 | 6 | 5 | 12 |
| context_precision | 17 | 12 | 4 | 33 |
| context_recall | 0 | 0 | 0 | 0 |

---

## 4. Dominant Failure Analysis

**Dominant distribution:** factual  
**Dominant metric:** context_precision

Dominant metric là `context_precision`, nghĩa là retrieval thường đưa thêm context không thật sự cần thiết dù vẫn có recall tương đối tốt. Với factual, nhiều câu hỏi đơn giản chỉ cần một đoạn policy ngắn, nhưng retriever lấy nhiều chunk lân cận nên precision bị thấp. Với multi-hop và adversarial, lỗi chuyển dần sang `answer_relevancy` vì câu hỏi cần tính toán, so sánh version, hoặc xử lý phủ định.

---

## 5. Suggested Fixes

| Metric yếu | Root cause | Suggested fix |
|---|---|---|
| faithfulness | Answer hoặc context không bám chặt policy được retrieve | Siết prompt trả lời chỉ theo context, giảm temperature, yêu cầu trích dẫn policy |
| context_recall | Thiếu chunk liên quan trong top-k | Tăng coverage BM25, cải thiện chunk heading/metadata |
| context_precision | Quá nhiều chunk nhiễu trong top-k | Thêm reranking mạnh hơn, filter theo source/version, giảm top-k sau rerank |
| answer_relevancy | Answer chưa trả đúng trọng tâm câu hỏi | Prompt buộc trả lời trực tiếp trước, sau đó mới giải thích |

---

## 6. Nhận xét về Adversarial Distribution

Adversarial có avg_score thấp nhất: 0.3769 so với factual 0.6524 và multi_hop 0.4586. Đây là kết quả hợp lý vì nhóm adversarial chứa version conflicts như nghỉ phép v2023/v2024, mật khẩu v1/v2 và các phủ định như nhân viên thử việc có được nghỉ phép hay không. Trong bottom 10 có 3 câu adversarial, chủ yếu rơi vào `answer_relevancy`, cho thấy pipeline dễ lấy đúng vùng tài liệu nhưng trả lời chưa phân biệt rõ policy hiện hành hoặc chưa xử lý bẫy câu hỏi.
