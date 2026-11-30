# Báo cáo ngắn gửi thầy: hai hướng bổ sung sau góp ý (2026-11-30)

Kính gửi thầy. Sau góp ý tiếp theo của thầy, nhóm em đã làm song song cả hai hướng và đã đưa kết quả vào bản paper viết lại. Tóm tắt:

- **Hướng 2 (phương pháp DAOD thứ hai):** kết quả chính của ALDI++ được lặp lại với Adaptive Teacher ở cả N = 10 và N = 100, trên cả ba shift.
- **Hướng 1 (ba phân tích trên kết quả đã có):** dự đoán của thầy về mặt đánh đổi target–source khớp với dữ liệu; hai câu hỏi về mật độ instance và active learning chưa kết luận được dứt khoát.

Chi tiết đầy đủ nằm ở `docs/results_direction1_vi.md` và `docs/results_direction2_vi.md`.

## 1. Hướng 2: Adaptive Teacher với nhánh replay riêng

**Đã làm.** Nhóm em cài lại Adaptive Teacher (AT) trên cùng detector và cùng source model, thêm nhánh replay của riêng AT (bỏ luồng ảnh target không nhãn và bộ phân biệt miền). Tổng cộng 49 run trên RTX 3060, một plan đóng băng, chấm đúng một lần. Mọi luật đọc kết quả được ghi trước khi có run AT nào, nhưng sau khi đã thấy kết quả ALDI++.

**Kết quả.** Tỉ lệ lợi thế so với fine-tune mà nhánh replay tái tạo được (CI 95%):

| Shift | AT, N = 10 | AT, N = 100 | ALDI++, N = 100 |
|---|---|---|---|
| lighting | 0,88 [0,87; 0,89] | 0,77 [0,72; 0,82] | 0,86 [0,78; 0,90] |
| weather | 0,94 [0,92; 0,95] | 0,88 [0,81; 0,96] | 0,90 [0,81; 1,04] |
| compound | 0,82 [0,80; 0,85] | 0,72 [0,60; 0,81] | 0,76 [0,62; 0,85] |

- Cả sáu ô của AT đều có cận dưới trên 0,5, và AT có adapt thật ở N = 0 trên cả ba shift (+0,005 đến +0,012 AP so với mô hình nguồn).
- Hai phương pháp gần như trùng nhau: nhánh `adapt` không khác nhau có ý nghĩa ở ô nào.

**Giới hạn nhóm em phải nêu kèm:**

- **Bộ phân biệt miền của AT không học được** trong 2.000 update, và bỏ nó đi không đổi kết quả (±0,0005 AP). Vì vậy lần lặp lại này là về pseudo-label mean-teacher, không phải về adversarial alignment đang hoạt động. Luật ghi trước cấm chỉnh lại sau pilot nên nhóm em giữ nguyên.
- **Không phải lặp lại độc lập:** nhánh đối chứng của hai phương pháp chỉ khác nhau ở một bản augment yếu của ảnh có nhãn; cái khác là cơ chế dùng ảnh không nhãn.
- **N = 100 mới là ngân sách có thông tin.** Ở N = 10 luật khó có thể thất bại vì fine-tune tụt dưới mô hình nguồn.
- Câu nhóm em viết trong paper: "với cả hai phương pháp mean-teacher đã thử, trong giao thức này…", không viết "nói chung".

## 2. Hướng 1: ba phân tích, không train thêm

Cả ba chỉ dùng các kết quả đã chấm, không mở lại nhãn test. Luật được ghi trước khi chạy phân tích nhưng sau khi đã biết kết quả RQ1–RQ5, nên mọi cách đọc là mô tả.

**a) AP đi theo số instance hay số ảnh.**

- Mật độ khớp số của thầy: pedestrian 1,34 mỗi ảnh ở source và 0,68 ở lighting.
- Ở cùng một bước ảnh (chỉ khác seed), nhóm em **không phát hiện tác động của số instance**: +0,0055 [−0,0017; +0,0143] AP mỗi đơn vị Δln(instance). Độ nhạy của phép đọc này thấp, nên nó không loại trừ tác động của mật độ.
- Con số 0,46 của pedestrian ban đêm là so với ceiling full-pool (18.015 ảnh). So với ceiling matched-pool (1.738 ảnh) nó là 0,75 [0,56; 1,03], gần weather 0,85. Phần lớn khoảng cách về mức đến từ ceiling, nhưng pedestrian vẫn là class thấp nhất của lighting ở ceiling 3 epoch.
- Kết luận: dữ liệu hiện có chưa đủ để nói ngưỡng tính theo ảnh là artefact mật độ của BDD100K, và cũng chưa loại trừ được.

**b) Độ lệch chuẩn giữa các seed theo N ("vì sao không dùng active learning").**

| Shift | Độ dốc ln SD theo ln N (đã hiệu chỉnh pool hữu hạn) | Phù hợp với −1/2 |
|---|---|---|
| compound | −0,65 [−0,96; −0,34] | có |
| weather | −0,87 [−1,18; −0,56] | dốc hơn |
| lighting | −0,14 [−0,33; +0,04] | không, gần phẳng |

- Compound và weather giảm như chọn ngẫu nhiên gần tối ưu. Lighting chững lại nhưng ở mức rất thấp ngay từ N = 10 (khoảng 0,03 đơn vị recovery), và mức sàn này không rõ ràng cao hơn nhiễu huấn luyện.
- Giới hạn: SD trên các subset ngẫu nhiên không cho biết active selection đạt được tới đâu; muốn trả lời trực tiếp cần một run có active selection. Nhiễu huấn luyện mới đo được từ 2 seed ở full pool.

**c) Source retention như một trục thứ hai.**

- Khớp với dự đoán của thầy. Ở N = 10 và 100, ALDI++ và replay trội hơn fine-tune trên cả hai trục ở cả ba shift.
- Ở N = 1.000 là đánh đổi: fine-tune cao hơn trên target (+0,003 đến +0,012 AP), ALDI++ và replay giữ source tốt hơn (+0,018 đến +0,050 retention). Sau khi cân bằng số lượt ảnh có nhãn, lighting và compound vẫn là đánh đổi, weather không rõ thứ tự.
- Retention cao đến từ việc ôn lại ảnh source (replay giữ source ít nhất ngang ALDI++), không phải từ adaptation. Điều này khớp với phép phân tách ở kết quả chính.

## 3. Thay đổi trong paper

Paper được cấu trúc và viết lại thành một nghiên cứu liền mạch:

- **Kết quả chính** giờ là phép phân tách trên hai phương pháp (ALDI++ và Adaptive Teacher).
- **Mục mới về đánh đổi target–source**, gộp phần source forgetting cũ.
- **Mục mới về những gì đường cong phụ thuộc vào:** số instance có nhãn và việc chọn subset.
- Đường cong hiệu quả dữ liệu và các ngưỡng giữ vai trò bối cảnh và kết quả thứ cấp như thầy đã góp ý.
- Paper có hai bản theo template IEEE: bản đầy đủ (mọi bảng và khoảng tin cậy) và bản rút gọn 8 trang.

## 4. Nhóm em xin ý kiến thầy

1. Với việc alignment của AT không có hiệu lực, cách phát biểu "hai phương pháp mean-teacher đã thử" đã đủ thận trọng chưa, hay nên chạy thêm một cấu hình có alignment hoạt động?
2. Có nên chạy một thí nghiệm active selection nhỏ (ví dụ ở compound và weather, N = 10 đến 100) để trả lời trực tiếp câu hỏi về active learning không?
3. Bản 8 trang giữ kết quả chính trên hai phương pháp và mục đánh đổi target–source ở thân bài, còn đường cong, ngưỡng và hai phân tích mô tả chỉ được tóm tắt. Thầy thấy cách phân bổ này có hợp lý không?
