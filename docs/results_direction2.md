# Hướng 2: phương pháp DAOD thứ hai (Adaptive Teacher) với nhánh replay riêng — báo cáo chi tiết (2026-11-29)

**Tóm tắt một câu:** với cả hai phương pháp mean-teacher đã thử (ALDI++ và Adaptive Teacher), trong giao thức này, phần lớn lợi thế so với fine-tune ở N = 10 và N = 100 ảnh target có nhãn được chính nhánh đối chứng của phương pháp tái tạo lại, trên cả ba shift.

File này được viết để bổ sung cho paper. Code, bảng CSV, hình và nhật ký quyết định của phần việc này nằm trên nhánh `alt-2` (không merge vào `main`); trên `main` chỉ có file này. Mọi con số dưới đây được sinh trực tiếp từ các file CSV của bước phân tích.

## 1. Yêu cầu của giảng viên và cách hiểu

Góp ý tiếp theo của giảng viên (hướng 2): *"1 phương án nữa, hơi tốn kém, là phương pháp DAOD thứ hai kèm nhánh replay riêng. Adaptive Teacher hoặc MIC (trong related work). Nâng từ 'ALDI++ thế nào' thành 'các phương pháp mean-teacher nói chung thế nào'."*

- **Vấn đề được chỉ ra:** luận điểm chính của nghiên cứu (phần lớn lợi thế của domain adaptation so với fine-tune ở ngân sách nhãn nhỏ không phải là adaptation) mới chỉ được đo trên một phương pháp, ALDI++. Người đọc có thể hỏi đó là tính chất của riêng ALDI++ hay của cả họ phương pháp.
- **Việc cần làm:** lặp lại đúng phép phân tách (FT, `adapt`, `replay`) với một phương pháp mean-teacher thứ hai, và phương pháp đó phải có nhánh replay của chính nó.
- **Lựa chọn:** Adaptive Teacher (AT; Li et al., CVPR 2022). MIC bị loại vì cơ chế masking của nó trùng với thành phần masking đã có trong ALDI++, và nhánh replay của nó suy biến thành fine-tune kèm source replay, nên không thêm được thông tin.

## 2. Thiết kế

### 2.1. Phương pháp

AT được cài lại trong gói mới `scripts/bdd_at/` trên cùng detector (torchvision Faster R-CNN R50-FPN, 1280×720), khởi tạo từ cùng source model, dùng cùng các luồng dữ liệu, seed, subset lồng nhau và cùng strong augmentation với bản ALDI++. Hai gói `scripts/bdd_pipeline/` và `scripts/bdd_adapt/` không bị sửa một byte; mỗi run AT ghi SHA256 của cả ba gói.

Mỗi update gồm:

- **Luồng có nhãn (2 ảnh):** một lượt supervised trên cả bản strong và bản weak (chỉ lật ngang) của 2 ảnh có nhãn.
- **Luồng không nhãn (2 ảnh target):** EMA teacher gán pseudo-label cứng trên bản weak (ngưỡng điểm ≥ 0,8); student học trên bản strong, chỉ với loss phân loại RoI và objectness của RPN, trọng số 1,0.
- **Bộ phân biệt miền:** bốn lớp conv 3×3 trên đặc trưng FPN P2, gradient reversal, nhận ảnh source bản weak (nhãn 0) và ảnh target không nhãn bản weak (nhãn 1), trọng số 0,1 (giá trị của bài báo gốc).
- **Cấu hình chung:** EMA 0,9996, LR 1e-3, warmup 50, AMP, số update max(2.000, 2N), giữ EMA teacher của update cuối.

### 2.2. Ba nhánh của AT

| Nhánh | Luồng có nhãn | Luồng không nhãn | Bộ phân biệt miền | Vai trò |
|---|---|---|---|---|
| `at-adapt` | có (strong + weak) | có, pseudo-label cứng | có | phương pháp đầy đủ |
| `at-replay` | như `at-adapt` | không | không | nhánh đối chứng của riêng AT |
| `at-noalign` | như `at-adapt` | có, pseudo-label cứng | không | mô tả: tách pseudo-label khỏi bộ phân biệt miền (chỉ seed 0) |

Thành phần luồng có nhãn giống bản ALDI++: N = 0 dùng 2 ảnh source; N > 0 dùng 1 ảnh source và 1 ảnh trong N ảnh target có nhãn.

### 2.3. Khác biệt đã khai báo so với bài báo gốc

- Backbone R50-FPN và mức đặc trưng P2, thay cho VGG16/R101 và res4.
- Không có giai đoạn burn-in riêng: mô hình khởi tạo từ source model, bộ phân biệt miền bắt đầu chưa huấn luyện và nằm ngoài EMA.
- Batch 2 + 2, LR 1e-3, 2.000 update, thay cho 16 + 16, LR 0,04 và hơn 50 nghìn update.
- Giữ update cuối, không chọn checkpoint bằng tay.
- Đưa ảnh target có nhãn vào luồng có nhãn là phần mở rộng của nghiên cứu này; các ảnh đó không bao giờ là đầu vào của bộ phân biệt miền.
- Đây là bản cài lại, không sao chép code (repo của AT có giấy phép CC BY-NC 4.0).

### 2.4. Luật được ghi trước khi chạy

Toàn bộ luật dưới đây được ghi vào `.agent/DECISIONS.md` (mục 2026-11-28, nhánh `alt-2`) trước khi có bất kỳ run AT nào và trước khi nhãn test được mở cho AT. Tuy vậy chúng được viết **sau** khi đã thấy kết quả ALDI++: `replay` − FT đã biết trước (0,051–0,062 ở N = 10; 0,012–0,013 ở N = 100), nên kết quả chỉ còn phụ thuộc vào `adapt` − `replay` của AT.

Với lợi thế = `adapt` − FT, d = `adapt` − `replay`, tỉ lệ replay = (`replay` − FT) / lợi thế, trên mAP50:95 của nhóm lớp reliable:

- **Trạng thái từng ô** (shift × N): "đạt" nếu tỉ lệ > 0,5 và cận dưới CI 95% > 0,5; "bị bác" nếu cận trên < 0,5; còn lại là thiếu seed, không có lợi thế, chưa xác định hoặc chưa kết luận.
- **Nhãn luồng không nhãn** theo d: "có thêm" (d ≥ 0,005 và cận dưới > 0), "làm giảm" (d ≤ −0,005 và cận trên < 0), còn lại là "không đáng kể".
- **Đối chứng dương** cho từng shift: `adapt` ở N = 0 phải hơn source model ít nhất 0,005 với cận dưới > 0. Nếu không, phương pháp không thật sự adapt và phép thử không có nghĩa.
- **Kết luận cho từng N**, lấy điều kiện đầu tiên khớp: NOT REPLICATED (có shift bị bác); NO ADVANTAGE; NOT DETERMINED; NOT A TEST (cả ba shift đạt nhưng có shift "làm giảm" hoặc trượt đối chứng dương); REPLICATED.
- **Trọng số bộ phân biệt miền** cố định 0,1; không chọn theo mAP trên val. T = 2.000 và EMA 0,9996 không được chọn lại.
- **Sau khi chấm:** không chỉnh và không chạy lại gì.

### 2.5. Pilot (chỉ trên lighting val)

Hai run `at-adapt` (lighting, seed 0, N = 0 và N = 100) trên tập con 1.000 ảnh cố định của lighting val:

| N | update 0 | 500 | 1.000 | 1.500 | 2.000 |
|---|---|---|---|---|---|
| 0 | 0,2497 | 0,2536 | 0,2564 | 0,2585 | 0,2601 |
| 100 | 0,2497 | 0,2554 | 0,2617 | 0,2650 | 0,2674 |

- **Kiểm tra bản cài đạt:** teacher ở update 0 bằng 0,2497 (khớp giá trị tham chiếu của source model); 21 pseudo box ở update 1.
- **Giữ trọng số 0,1:** không có loss vô hạn, không có update bị bỏ.
- **Bộ phân biệt miền được xếp loại "chưa huấn luyện":** loss của nó đứng quanh 1,38 (mức đoán ngẫu nhiên là 1,386) và độ chính xác cân bằng 0,53–0,54. Theo luật đã ghi, nhánh `at-adapt` phải được gọi là **"công thức AT với phần alignment không có hiệu lực"**, và không được mô tả là có alignment đang hoạt động.

### 2.6. Grid và chấm điểm

- **49 run** trên RTX 3060, từ 2026-11-28 đến 05:09 ngày 2026-11-29, không run nào lỗi: `at-adapt` và `at-replay` ở N = 10 và N = 100, ba shift, seed 0/1/2 (36 run); `at-adapt` ở N = 0, seed 0/1, ba shift, cùng một run `at-replay` chỉ dùng source (7 run); sáu run `at-noalign` (seed 0).
- **Checklist trước đóng băng** đạt mọi mục (49 manifest, một bộ hash cài đặt duy nhất, working tree khớp hash đã ghi, code dự đoán trùng với grid ALDI++).
- **Một plan đóng băng, chấm đúng một lần** ngày 2026-11-29: `runs/local/at/final_plan.json`, sha256 `a47214dd…47c7`, 49 bộ dự đoán. Bootstrap 1.000 lần với seed 20261030 trên cùng danh sách ảnh test như các plan trước, nên mọi hiệu số với FT và ALDI++ được ghép cặp trên cùng các lần lấy mẫu lại.
- **Phân tích:** `scripts/analyze_rq5_at.py`; script này tái tạo đúng sáu dòng ALDI++ của `docs/results/rq5/rq5_replay_share.csv`.

## 3. Kết quả

### 3.1. Kết luận theo luật

| Phương pháp | N = 10 | N = 100 |
|---|---|---|
| ALDI++ | REPLICATED | REPLICATED |
| Adaptive Teacher | REPLICATED | REPLICATED |

REPLICATED nghĩa là kết quả của ALDI++ được lặp lại với phương pháp này: ở ngân sách đó, trên cả ba shift, nhánh đối chứng tái tạo hơn một nửa lợi thế so với fine-tune (cận dưới CI 95% cũng trên 0,5), luồng không nhãn không làm giảm kết quả, và phương pháp có adapt thật ở N = 0.

Với AT, cả sáu ô (3 shift × 2 ngân sách) đều "đạt", không shift nào có luồng không nhãn "làm giảm", và đối chứng dương đạt ở cả ba shift.

### 3.2. mAP tuyệt đối trên test của từng shift

mAP50:95 nhóm reliable, trung bình theo seed; số trong ngoặc là số seed. Mô hình nguồn là zero-shot.

| Shift | N | Mô hình nguồn | FT | ALDI++ `adapt` | ALDI++ `replay` | AT `at-adapt` | AT `at-replay` |
|---|---|---|---|---|---|---|---|
| lighting | 0 | 0,2438 | – | 0,2529 (2) | – | 0,2533 (2) | – |
| lighting | 10 | 0,2438 | 0,1826 (3) | 0,2531 (3) | 0,2442 (3) | 0,2514 (3) | 0,2429 (3) |
| lighting | 100 | 0,2438 | 0,2444 (3) | 0,2599 (3) | 0,2577 (3) | 0,2594 (3) | 0,2559 (3) |
| weather | 0 | 0,3201 | – | 0,3256 (2) | – | 0,3253 (2) | – |
| weather | 10 | 0,3201 | 0,2659 (3) | 0,3232 (3) | 0,3197 (3) | 0,3232 (3) | 0,3196 (3) |
| weather | 100 | 0,3201 | 0,3136 (3) | 0,3272 (3) | 0,3258 (3) | 0,3267 (3) | 0,3252 (3) |
| compound | 0 | 0,2194 | – | 0,2304 (2) | – | 0,2312 (2) | – |
| compound | 10 | 0,2194 | 0,1690 (3) | 0,2303 (3) | 0,2202 (3) | 0,2293 (3) | 0,2185 (3) |
| compound | 100 | 0,2194 | 0,2229 (3) | 0,2385 (3) | 0,2348 (3) | 0,2373 (3) | 0,2332 (3) |

### 3.3. Phép phân tách so với fine-tune (bảng chính)

Khoảng trong ngoặc vuông là CI 95%.

| Shift | N | Phương pháp | Lợi thế so với FT (`adapt` − FT) | Phần của replay (`replay` − FT) | Phần của luồng không nhãn (`adapt` − `replay`) | Tỉ lệ replay | Ô | Luồng không nhãn |
|---|---|---|---|---|---|---|---|---|
| lighting | 10 | ALDI++ | +0,0704 [+0,0674; +0,0731] | +0,0616 [+0,0598; +0,0632] | +0,0088 [+0,0066; +0,0108] | 0,87 [0,85; 0,90] | đạt | có thêm |
| lighting | 10 | AT | +0,0688 [+0,0666; +0,0709] | +0,0603 [+0,0586; +0,0621] | +0,0085 [+0,0074; +0,0093] | 0,88 [0,87; 0,89] | đạt | có thêm |
| lighting | 100 | ALDI++ | +0,0154 [+0,0136; +0,0173] | +0,0133 [+0,0108; +0,0151] | +0,0021 [+0,0014; +0,0034] | 0,86 [0,78; 0,90] | đạt | không đáng kể |
| lighting | 100 | AT | +0,0149 [+0,0125; +0,0172] | +0,0115 [+0,0092; +0,0134] | +0,0034 [+0,0025; +0,0043] | 0,77 [0,72; 0,82] | đạt | không đáng kể |
| weather | 10 | ALDI++ | +0,0573 [+0,0495; +0,0666] | +0,0538 [+0,0458; +0,0629] | +0,0035 [+0,0022; +0,0050] | 0,94 [0,91; 0,96] | đạt | không đáng kể |
| weather | 10 | AT | +0,0574 [+0,0486; +0,0665] | +0,0538 [+0,0456; +0,0627] | +0,0036 [+0,0026; +0,0047] | 0,94 [0,92; 0,95] | đạt | không đáng kể |
| weather | 100 | ALDI++ | +0,0137 [+0,0092; +0,0187] | +0,0123 [+0,0091; +0,0164] | +0,0014 [-0,0004; +0,0031] | 0,90 [0,81; 1,04] | đạt | không đáng kể |
| weather | 100 | AT | +0,0131 [+0,0093; +0,0174] | +0,0116 [+0,0079; +0,0158] | +0,0015 [+0,0006; +0,0025] | 0,88 [0,81; 0,96] | đạt | không đáng kể |
| compound | 10 | ALDI++ | +0,0613 [+0,0546; +0,0678] | +0,0512 [+0,0448; +0,0571] | +0,0101 [+0,0082; +0,0121] | 0,83 [0,80; 0,86] | đạt | có thêm |
| compound | 10 | AT | +0,0603 [+0,0540; +0,0670] | +0,0496 [+0,0434; +0,0553] | +0,0108 [+0,0090; +0,0125] | 0,82 [0,80; 0,85] | đạt | có thêm |
| compound | 100 | ALDI++ | +0,0157 [+0,0117; +0,0195] | +0,0119 [+0,0077; +0,0152] | +0,0038 [+0,0023; +0,0057] | 0,76 [0,62; 0,85] | đạt | không đáng kể |
| compound | 100 | AT | +0,0144 [+0,0101; +0,0178] | +0,0103 [+0,0065; +0,0136] | +0,0041 [+0,0028; +0,0052] | 0,72 [0,60; 0,81] | đạt | không đáng kể |

Cách đọc:

- **N = 10:** tỉ lệ replay của AT là 0,82–0,94, gần như trùng với ALDI++ (0,83–0,94). Ở ngân sách này luật khó có thể thất bại: FT với 10 ảnh thấp hơn hẳn mô hình nguồn, nên luồng không nhãn phải thêm hơn +0,045 AP mới kéo tỉ lệ xuống dưới 0,5. Ô này chủ yếu cho thấy FT là baseline yếu ở N = 10.
- **N = 100 là ngân sách có thông tin:** tỉ lệ replay của AT là 0,72 (compound), 0,77 (lighting) và 0,88 (weather), với cận dưới 0,60; 0,72; 0,81. Luồng không nhãn của AT thêm +0,0015 đến +0,0041 AP, đều dưới ngưỡng 0,005.
- **Luồng không nhãn có đóng góp thật nhưng nhỏ:** ở N = 10 nó thêm +0,008 đến +0,011 AP trên lighting và compound (nhãn "có thêm") cho cả hai phương pháp; trên weather thì dưới ngưỡng.

### 3.4. Cùng phép phân tách, so với mô hình nguồn

Bảng này phải đi kèm mọi tỉ lệ ở trên. Nó trả lời câu hỏi khác: so với việc không làm gì, mỗi nhánh được bao nhiêu.

| Shift | N | Phương pháp | `adapt` − mô hình nguồn | `replay` − mô hình nguồn | Tỉ lệ replay |
|---|---|---|---|---|---|
| lighting | 10 | ALDI++ | +0,0093 [+0,0077; +0,0109] | +0,0004 [-0,0009; +0,0020] | 0,05 [-0,09; 0,21] |
| lighting | 10 | AT | +0,0076 [+0,0061; +0,0090] | -0,0009 [-0,0019; +0,0003] | -0,12 [-0,29; 0,04] |
| lighting | 100 | ALDI++ | +0,0161 [+0,0149; +0,0176] | +0,0139 [+0,0128; +0,0150] | 0,87 [0,80; 0,91] |
| lighting | 100 | AT | +0,0156 [+0,0145; +0,0168] | +0,0121 [+0,0112; +0,0133] | 0,78 [0,74; 0,83] |
| weather | 10 | ALDI++ | +0,0031 [+0,0003; +0,0056] | -0,0004 [-0,0030; +0,0018] | không nêu (mẫu số quá nhỏ) |
| weather | 10 | AT | +0,0031 [+0,0012; +0,0050] | -0,0005 [-0,0024; +0,0016] | không nêu (mẫu số quá nhỏ) |
| weather | 100 | ALDI++ | +0,0071 [+0,0049; +0,0093] | +0,0057 [+0,0034; +0,0083] | 0,80 [0,57; 1,07] |
| weather | 100 | AT | +0,0066 [+0,0045; +0,0084] | +0,0051 [+0,0029; +0,0071] | không nêu (mẫu số quá nhỏ) |
| compound | 10 | ALDI++ | +0,0109 [+0,0082; +0,0143] | +0,0008 [-0,0020; +0,0039] | 0,07 [-0,22; 0,29] |
| compound | 10 | AT | +0,0099 [+0,0078; +0,0128] | -0,0008 [-0,0033; +0,0024] | -0,08 [-0,41; 0,20] |
| compound | 100 | ALDI++ | +0,0192 [+0,0165; +0,0225] | +0,0154 [+0,0132; +0,0181] | 0,80 [0,72; 0,88] |
| compound | 100 | AT | +0,0179 [+0,0158; +0,0205] | +0,0138 [+0,0118; +0,0163] | 0,77 [0,72; 0,84] |

- **N = 10:** nhánh replay của cả hai phương pháp không hơn mô hình nguồn (−0,001 đến +0,001), còn `adapt` hơn +0,003 đến +0,011. Tức là so với mô hình nguồn, gần như toàn bộ phần thu được ở N = 10 đến từ luồng không nhãn, và 10 ảnh có nhãn không thêm gì. Lợi thế lớn "so với FT" ở N = 10 là do FT tụt xuống dưới mô hình nguồn, không phải do replay học được gì từ target.
- **N = 100:** replay hơn mô hình nguồn +0,005 đến +0,015 và chiếm 0,77–0,87 phần thu được ở lighting và compound, cho cả hai phương pháp.

### 3.5. Đối chứng dương (N = 0, không có nhãn target)

| Shift | Phương pháp | Số seed | `adapt`(N = 0) − mô hình nguồn | Đạt |
|---|---|---|---|---|
| lighting | ALDI++ | 2 | +0,0091 [+0,0074; +0,0109] | có |
| lighting | AT | 2 | +0,0095 [+0,0086; +0,0106] | có |
| weather | ALDI++ | 2 | +0,0055 [+0,0034; +0,0074] | có |
| weather | AT | 2 | +0,0052 [+0,0037; +0,0067] | có |
| compound | ALDI++ | 2 | +0,0111 [+0,0086; +0,0142] | có |
| compound | AT | 2 | +0,0119 [+0,0099; +0,0144] | có |

AT có adapt ở cả ba shift theo ngưỡng đã ghi. Weather chỉ vừa qua ngưỡng (+0,0052 so với 0,005), đúng với việc shift này có khoảng cách zero-shot nhỏ nhất.

Run `at-replay` chỉ dùng source (N = 0, 1 seed, không có CI) cho biết bao nhiêu trong mức tăng ở N = 0 đến từ việc huấn luyện thêm 2.000 update trên source với hai bản weak và strong:

| Tập test | Mô hình nguồn | `at-replay` chỉ source (N = 0, 1 seed) | Chênh lệch | AT `at-adapt` N = 0 (trung bình 2 seed) |
|---|---|---|---|---|
| lighting | 0,2438 | 0,2478 | +0,0040 | 0,2533 |
| weather | 0,3201 | 0,3221 | +0,0020 | 0,3253 |
| compound | 0,2194 | 0,2222 | +0,0028 | 0,2312 |
| source | 0,3422 | 0,3443 | +0,0021 | – |

Đây là số mô tả từ một seed. Nó gợi ý rằng khoảng 24% đến 42% mức tăng của `at-adapt` ở N = 0 so với mô hình nguồn đã có sẵn khi chỉ huấn luyện thêm trên source, không cần ảnh target.

### 3.6. Hai phương pháp so với nhau

AT − ALDI++ trên cùng seed, CI 95%:

| Shift | N | `adapt`: AT − ALDI++ | `replay`: AT − ALDI++ |
|---|---|---|---|
| lighting | 10 | -0,0017 [-0,0036; +0,0002] | -0,0013 [-0,0021; -0,0003] |
| lighting | 100 | -0,0005 [-0,0018; +0,0007] | -0,0018 [-0,0024; -0,0009] |
| weather | 10 | +0,0000 [-0,0019; +0,0021] | -0,0000 [-0,0012; +0,0012] |
| weather | 100 | -0,0005 [-0,0022; +0,0011] | -0,0007 [-0,0021; +0,0007] |
| compound | 10 | -0,0010 [-0,0027; +0,0010] | -0,0016 [-0,0026; -0,0004] |
| compound | 100 | -0,0013 [-0,0033; +0,0004] | -0,0016 [-0,0027; -0,0004] |

- **Nhánh `adapt`:** không ô nào khác nhau có ý nghĩa; mọi khoảng đều chứa 0.
- **Nhánh `replay`:** `at-replay` thấp hơn replay của ALDI++ từ 0,001 đến 0,002 AP ở lighting và compound, dưới ngưỡng 0,005. Hai nhánh đối chứng gần như tương đương.

### 3.7. Bộ phân biệt miền có đóng góp gì không (mô tả, seed 0)

| Shift | N | Bộ phân biệt miền (`at-adapt` − `at-noalign`) | Pseudo-label (`at-noalign` − `at-replay`) |
|---|---|---|---|
| lighting | 10 | +0,0002 [-0,0007; +0,0004] | +0,0077 [+0,0069; +0,0085] |
| lighting | 100 | -0,0002 [-0,0006; +0,0007] | +0,0034 [+0,0023; +0,0040] |
| weather | 10 | -0,0002 [-0,0010; +0,0007] | +0,0040 [+0,0027; +0,0052] |
| weather | 100 | -0,0002 [-0,0012; +0,0006] | +0,0020 [+0,0009; +0,0033] |
| compound | 10 | -0,0001 [-0,0011; +0,0009] | +0,0104 [+0,0088; +0,0123] |
| compound | 100 | +0,0004 [-0,0008; +0,0013] | +0,0037 [+0,0023; +0,0053] |

Bỏ bộ phân biệt miền không làm thay đổi kết quả: cả sáu hiệu số đều trong khoảng ±0,0005 và mọi CI đều chứa 0. Toàn bộ phần mà luồng không nhãn của AT thêm được là từ pseudo-label. Điều này khớp với việc bộ phân biệt miền được xếp loại "chưa huấn luyện" trong pilot.

### 3.8. Trên test của source (mức quên)

mAP reliable trên test source; mô hình nguồn đạt 0,3422.

| Shift | N | ALDI++ `adapt` | AT `at-adapt` | AT `at-replay` |
|---|---|---|---|---|
| lighting | 0 | 0,3421 (2) | 0,3432 (2) | – |
| lighting | 10 | 0,3383 (3) | 0,3394 (3) | 0,3392 (3) |
| lighting | 100 | 0,3404 (3) | 0,3414 (3) | 0,3414 (3) |
| weather | 0 | 0,3426 (2) | 0,3439 (2) | – |
| weather | 10 | 0,3396 (3) | 0,3406 (3) | 0,3398 (3) |
| weather | 100 | 0,3413 (3) | 0,3428 (3) | 0,3422 (3) |
| compound | 0 | 0,3423 (2) | 0,3432 (2) | – |
| compound | 10 | 0,3390 (3) | 0,3401 (3) | 0,3397 (3) |
| compound | 100 | 0,3404 (3) | 0,3416 (3) | 0,3416 (3) |

Mọi nhánh giữ mAP trên source trong khoảng 0,004 so với mô hình nguồn; AT không quên source nhiều hơn ALDI++.

## 4. Được phép nói gì, và không được nói gì

**Được nói (theo luật, kết luận REPLICATED):**

> Với cả hai phương pháp mean-teacher DAOD đã thử (ALDI++ và Adaptive Teacher), trong giao thức này, phần lớn lợi thế so với fine-tune ở N = 10 và N = 100 ảnh target có nhãn được nhánh đối chứng của chính phương pháp tái tạo lại.

**Phải nói kèm:**

- Hai nhánh đối chứng chỉ khác nhau ở bản weak của ảnh có nhãn. Phương pháp thứ hai lặp lại phép phân tách với một **cơ chế luồng không nhãn khác** (pseudo-label cứng thay cho distillation mềm của ALDI++), không phải với một nhánh đối chứng độc lập.
- Nhánh `at-adapt` là "công thức AT với phần alignment không có hiệu lực". Kết quả vì vậy **không** nói gì về các phương pháp dựa vào adversarial alignment đang hoạt động.
- Ở N = 10 luật khó có thể thất bại; N = 100 là ngân sách có thông tin. Tỉ lệ so với mô hình nguồn (mục 3.4) phải đi cùng.
- Các luật được viết sau khi đã thấy kết quả ALDI++ nhưng trước mọi run AT.

**Không được nói:**

- "nói chung", hoặc "các phương pháp mean-teacher" mà thiếu "hai phương pháp đã thử".
- "lặp lại độc lập".
- "dữ liệu không nhãn có hại" hay "không có ích": luồng không nhãn thêm +0,008 đến +0,011 AP ở N = 10 trên lighting và compound.
- Bất kỳ phát biểu nào về AT ở N ≥ 1.000: không có run nào.
- Gộp các ngân sách hoặc các shift thành một con số.

## 5. Giới hạn

- **Bản cài lại, không phải code chính thức**, với backbone, batch và số update khác bài báo gốc (mục 2.3). Kết quả là về "AT trong giao thức này".
- **Bộ phân biệt miền không học được** trong 2.000 update với trọng số 0,1. Luật đã cấm chỉnh lại sau pilot, nên không có nhánh AT nào với alignment hoạt động.
- **Một độ dài huấn luyện** (2.000 update). Đường cong pilot còn tăng ở update 2.000, nên phần của luồng không nhãn có thể lớn hơn với lịch dài hơn; điều đó áp dụng cho cả ALDI++.
- **Chỉ N = 10 và N = 100**, ba seed mỗi ô; đối chứng dương dùng hai seed.
- **Các so sánh `at-noalign` và `at-replay` chỉ source** dùng một seed và chỉ mang tính mô tả.
- **Một detector, một bộ dữ liệu** (Faster R-CNN R50-FPN, BDD100K).

## 6. Đề xuất bổ sung cho paper

1. **Abstract và Introduction:** đổi chủ ngữ của luận điểm chính từ "ALDI++" thành "hai phương pháp mean-teacher đã thử (ALDI++ và Adaptive Teacher)". Câu gợi ý: *"For both mean-teacher DAOD methods we tested (ALDI++ and Adaptive Teacher), most of the advantage over fine-tuning at 10 and 100 labeled target images is reproduced by the method's own control arm, which never sees an unlabeled target image."*
2. **Method:** thêm một đoạn ngắn mô tả bản cài AT và ba nhánh (mục 2.1, 2.2), cùng danh sách khác biệt so với bài báo gốc (mục 2.3).
3. **Results:** thêm bảng ở mục 3.3 đặt cạnh ALDI++ (12 dòng), và một câu cho mục 3.4. Số cần trích ở N = 100: tỉ lệ replay của AT 0,72 / 0,77 / 0,88 (compound / lighting / weather), cận dưới 0,60 / 0,72 / 0,81.
4. **Ablation ngắn:** bảng mục 3.7, với kết luận rằng phần của luồng không nhãn trong AT đến từ pseudo-label, không phải từ bộ phân biệt miền.
5. **Limitations:** các ý ở mục 5, đặc biệt là "alignment không có hiệu lực" và "không phải nhánh đối chứng độc lập".
6. **Related work và tài liệu tham khảo:**
   - Trích Adaptive Teacher (Li et al., CVPR 2022; đã có khóa `li2022adaptive` trong `references.bib`).
   - **Sửa nơi công bố của ALDI:** bài "Align and Distill" được đăng ở TMLR (03/2025), không phải CVPR 2024. Các chỗ đang ghi "CVPR 2024": `README.md`, `docs/results_rq5_vi.md`, hai mục trong `.agent/DECISIONS.md`; `docs/overleaf/references.bib` đang ghi là preprint arXiv 2024. Nên kiểm tra lại trên trang TMLR trước khi sửa.
   - Một bài liên quan gần nên đọc và cân nhắc trích: Zhang, Xu, Agrawal, "Simple Supervision Is Hard to Beat: A Bitter Lesson from Sparse Target Labels in Domain-Adaptive Object Detection", arXiv:2606.30795. Bài này mới được tìm thấy qua tra cứu, chưa được đọc kỹ.

## 7. Vị trí của các file (nhánh `alt-2`)

| Nội dung | Đường dẫn |
|---|---|
| Code AT | `scripts/bdd_at/`, `scripts/train_at.py` |
| Driver pilot, khóa pilot, grid | `scripts/local_at_pilot.py`, `scripts/at_pilot_lock.py`, `scripts/local_at_grid.py` |
| Checklist trước đóng băng, phân tích | `scripts/at_prefreeze_check.py`, `scripts/analyze_rq5_at.py` |
| Test | `tests/test_at.py`, `tests/test_at_grid.py`, `tests/test_analyze_rq5_at.py` |
| Luật và nhật ký quyết định | `.agent/DECISIONS.md` (các mục 2026-11-28 và 2026-11-29) |
| Thiết kế và hai bản review | `.agent/plans/active/2026-11-27-second-daod-method-notes/` |
| Bảng kết quả (bản sao được theo dõi) | `docs/results/at/` |
| Kết quả chấm gốc (không nằm trong git) | `runs/local/at/scored/`, `runs/local/at/analysis/` |
