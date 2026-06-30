# LLM Judge Bias Report - Phase B

**Sinh viên:** Ta Dung  
**Ngày:** 2026-06-30  
**Judge model:** gpt-4o-mini

---

## 1. Pairwise Judge Results

| # | Question (tóm tắt) | Winner | Reasoning tóm tắt |
|---:|---|---|---|
| 1 | Kết hôn được nghỉ mấy ngày? | A | A có thông tin cụ thể, B không tìm thấy thông tin |
| 2 | Thiết bị 55 triệu ai phê duyệt? | A | A có câu trả lời cụ thể hơn B |
| 3 | Thưởng Tết tối thiểu? | A | A trả lời trực tiếp mức thưởng, B không có thông tin |
| 4 | Senior 9 năm: phép và lương? | A | A trả lời cả ngày phép và khoảng lương |
| 5 | Hoàn chi khóa học 25 triệu? | A | A nêu đúng số tiền hoàn trả và lý do |

---

## 2. Swap-and-Average Results

| # | Pass 1 Winner | Pass 2 Winner | Final | Position Consistent? |
|---:|---|---|---|---|
| 1 | A | A | A | Yes |
| 2 | A | A | A | Yes |
| 3 | A | A | A | Yes |
| 4 | A | A | A | Yes |
| 5 | A | A | A | Yes |

**Position bias rate:** 0.0% (= 0 / 5 cases not consistent)

---

## 3. Cohen's Kappa Analysis

**Human labels:** `human_labels_10q.json`  
**Judge labels:** `[1, 1, 1, 1, 1, 1, 1, 1, 1, 0]`

| Question ID | Human Label | Judge Label | Agree? |
|---:|---:|---:|---|
| 1 | 1 | 1 | Yes |
| 5 | 0 | 1 | No |
| 12 | 1 | 1 | Yes |
| 21 | 1 | 1 | Yes |
| 23 | 1 | 1 | Yes |
| 29 | 0 | 1 | No |
| 33 | 1 | 1 | Yes |
| 41 | 0 | 1 | No |
| 46 | 1 | 1 | Yes |
| 50 | 0 | 0 | Yes |

**Cohen's kappa:** 0.2857  
**Interpretation:** fair

---

## 4. Verbosity Bias

Trong các case có winner rõ ràng:
- A thắng và A dài hơn B: 4 / 5 cases
- B thắng và B dài hơn A: 0 / 5 cases
- **Verbosity bias rate:** 80.0%

**Kết luận:** Judge không thể hiện position bias trong sample này, nhưng có dấu hiệu verbosity bias vì phần lớn winner cũng là câu trả lời dài hơn. Đây là vấn đề trong production vì câu trả lời dài không nhất thiết chính xác hơn; judge prompt nên yêu cầu ưu tiên factual correctness và phạt thông tin thừa.

---

## 5. Nhận xét chung

Cohen's kappa 0.2857 chưa đạt mức substantial, nên LLM judge hiện chỉ nên dùng như tín hiệu phụ thay vì gate duy nhất. Swap-and-average hữu ích vì giúp phát hiện position bias, dù sample hiện có position bias rate 0%. Với production, nên dùng judge trên sample định kỳ, giữ human audit cho các case có rủi ro cao, và theo dõi riêng verbosity bias để tránh reward câu trả lời dài nhưng sai.
