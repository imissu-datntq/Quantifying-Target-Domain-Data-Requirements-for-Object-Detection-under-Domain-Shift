# Tổng hợp nghiên cứu: lượng dữ liệu miền đích cần thiết để khôi phục detector dưới domain shift

Ngày lập: 2026-11-30. Phạm vi: nhánh `main` (RQ1–RQ5 và đợt bổ sung sau nhận xét của giảng viên ngày 2026-11-21), nhánh `alt-1` (hướng 1: ba phân tích mô tả) và nhánh `alt-2` (hướng 2: phương pháp DAOD thứ hai, Adaptive Teacher). Mọi con số là reliable mAP50:95 trên final test, trừ khi ghi khác; mọi khoảng tin cậy là CI 95%.

## 0. Tóm tắt

Nghiên cứu đo lượng ảnh target có nhãn mà một detector (Faster R-CNN R50-FPN, 1280×720) cần để hồi phục sau domain shift trên BDD100K, với source là daytime + clear và ba target: lighting, weather, compound. Mọi run chạy trên một máy RTX 3060; mỗi plan đóng băng được chấm đúng một lần.

**Kết quả chính (`main`, RQ5).** Ở hai ngân sách nhỏ đã thử, N = 10 và N = 100, nhánh đối chứng `replay` (không có adaptation) tái tạo 76–94% lợi thế của ALDI++ **so với fine-tune**, ở cả ba shift, với 3 seed; mọi cận dưới CI 95% của tỉ lệ đều trên 0,5. Ở N = 10 lợi thế này chủ yếu là thiệt hại mà fine-tune tự gây ra (FT thấp hơn mô hình nguồn 0,05–0,06 AP); N = 100 là bằng chứng sạch nhất. Luận điểm không được nêu cho N = 0 hay N = 1.000.

**Hướng 2 (`alt-2`).** Với Adaptive Teacher, luật G cho kết luận REPLICATED ở cả N = 10 và N = 100; tỉ lệ replay ở N = 100 là 0,72–0,88. Nhánh AT là "công thức AT với phần alignment không có hiệu lực", và hai nhánh đối chứng không độc lập.

**Đường cong và ngưỡng (`main`, RQ1–RQ4), kết quả phụ.** Shift làm giảm reliable mAP 0,098 AP (lighting), 0,123 AP (compound) và 0,022 AP (weather, CI 0,012–0,032). Fine-tune với schedule cố định tệ hơn zero-shot ở N ≤ 50. N75 là 5.000 ảnh (lighting) và 1.000 ảnh (compound) theo cả hai ceiling; N90 của lighting là 10.000 (ceiling 3 epoch) hoặc toàn pool 18.015 (ceiling 12 epoch). Weather theo ceiling 12 epoch: không xác định. Ở cùng cỡ pool 1.738 và theo ceiling 3 epoch, lighting và compound hồi phục gần như cùng tốc độ; weather chậm hơn ở N = 250 và N = 500 nhưng bắt kịp ở N = 1.000.

**Hướng 1 (`alt-1`), chỉ mô tả.** Không phát hiện tác động của instance ở cùng bước ảnh (+0,0055 [−0,0017; +0,0143] AP mỗi đơn vị Δln(instance)); floor của độ phân tán giữa các seed không rõ ràng cao hơn nhiễu huấn luyện; ở N = 10 và 100 ALDI++ và replay trội hơn FT trên cả target lẫn source retention, ở N = 1.000 là đánh đổi. Retention cao đến từ việc ôn lại ảnh source, không phải adaptation.

### Ba nhánh của nghiên cứu

| | `main` | `alt-1` (hướng 1) | `alt-2` (hướng 2) |
|---|---|---|---|
| Câu hỏi | RQ1–RQ5: shift làm giảm bao nhiêu, recovery theo ngân sách N, các ngưỡng N_BE / N75 / N90, so sánh giữa các shift, và lợi thế của domain adaptation (ALDI++) so với fine-tune được phân tách thế nào bằng nhánh đối chứng `replay` | Các đường cong phụ thuộc vào cái gì: (a) mức tăng AP đi theo số instance hay số ảnh; (b) độ lệch chuẩn giữa các seed theo N; (c) source retention như một trục thứ hai | Phép phân tách FT / `adapt` / `replay` có lặp lại được với một phương pháp mean-teacher thứ hai (Adaptive Teacher) có nhánh đối chứng của chính nó hay không |
| Đã chạy | Ba plan đóng băng: campaign (87 bộ dự đoán: source model, 80 run fine-tune, 6 run đối chứng COCO), RQ5 (46 run ALDI++ và replay), bổ sung (42 run: ceiling 12 epoch, seed replay bổ sung, thí nghiệm cân bằng lượt ảnh có nhãn) | Ba phân tích trên 354 lượt chấm của ba plan đóng băng trên `main` và annotation của tập train; không huấn luyện thêm, không chấm lại, không mở nhãn test; chỉ dùng CPU, chạy một lần với `--seed 0` | 49 run trên RTX 3060 (`at-adapt`, `at-replay`, `at-noalign`), một plan đóng băng mới (49 bộ dự đoán, 100 lượt chấm) |
| Trạng thái | Chấm đúng một lần mỗi plan: 2026-11-06 (campaign), 2026-11-07 (RQ5), 2026-11-23 (bổ sung). Điều kiện nêu luận điểm chính thỏa ở N = 10 và N = 100 | Chạy ngày 2026-11-25. **Mọi cách đọc là mô tả, không phải kiểm định xác nhận** | Chấm đúng một lần ngày 2026-11-29. Luật G: REPLICATED ở N = 10 và N = 100, cho cả ALDI++ và Adaptive Teacher. Nhánh không merge vào `main` |
| Bảng kết quả | `docs/results/campaign/`, `docs/results/rq5/` (trên `main`); kết quả chấm gốc `runs/local/{campaign,rq5,revision}/scored/` | `docs/results/direction1/{instances,seed_spread,retention}/` (chỉ trên `alt-1`) | `docs/results/at/` (chỉ trên `alt-2`); kết quả chấm gốc `runs/local/at/scored/` (chỉ trên `alt-2`) |
| Ghi chú kết quả | `docs/results_local_rq1_rq4_vi.md`, `docs/results_rq5_vi.md` | `docs/results_direction1_vi.md` (có trên `main`); `docs/direction1_report_vi.md` (trên `alt-1`) | `docs/results_direction2_vi.md` (có trên `main`) |
| Luật và quyết định | `.agent/DECISIONS.md` (2026-11-03, 2026-11-05, 2026-11-21 và các phần bổ sung, 2026-11-23) | `.agent/DECISIONS.md` mục 2026-11-25 (trên `alt-1`); `.agent/plans/active/2026-11-24-direction-1-analyses.md` | `.agent/DECISIONS.md` các mục 2026-11-28, 2026-11-29, 2026-11-30 (trên `alt-2`) |
| Phần trong tài liệu này | Mục 4 và 5 | Mục 6 | Mục 7 |

Để đọc một file chỉ có trên nhánh mà không đổi nhánh: `git show origin/alt-1:<đường dẫn>` hoặc `git show origin/alt-2:<đường dẫn>`.

### Mục lục

1. Bài toán và động cơ
2. Câu hỏi nghiên cứu và các hướng nghiên cứu
3. Dữ liệu và phương pháp
4. Kết quả nhánh main — RQ1 đến RQ4 (đường cong hiệu quả dữ liệu đích)
5. Kết quả nhánh main — RQ5: phân tách lợi ích của domain adaptation (ALDI++)
6. Hướng 1 (nhánh alt-1) — điều gì quyết định lượng dữ liệu đích cần thiết
7. Hướng 2 (nhánh alt-2) — phương pháp DAOD thứ hai: Adaptive Teacher
8. Kết luận tổng hợp
9. Giới hạn và việc còn mở

Phụ lục: nơi lưu số liệu


## 1. Bài toán và động cơ

### 1.1. Bài toán

Một detector được huấn luyện trên một domain (source) thường giảm độ chính xác khi chạy trên một domain khác (target). Cách khắc phục trực tiếp nhất là gán nhãn một số ảnh target rồi fine-tune. Nghiên cứu này đo một đại lượng cụ thể: **cần bao nhiêu ảnh target có nhãn để detector hồi phục sau domain shift**, và một phương pháp domain adaptation cho object detection (DAOD) giúp tiết kiệm được bao nhiêu nhãn so với fine-tune thường.

Thí nghiệm dùng BDD100K, với source là daytime + clear và ba target tạo thành thiết kế 2×2 theo thời điểm trong ngày và thời tiết:

| Domain | Điều kiện | Yếu tố thay đổi so với source |
|---|---|---|
| source | daytime, clear | – |
| lighting | night, clear | chỉ ánh sáng |
| weather | daytime, rainy | chỉ thời tiết |
| compound | night, rainy | cả hai |

Mỗi cặp source → target được gọi là một *shift*. Nhờ thiết kế 2×2, shift kép (compound) có thể được so với hai thành phần của nó chứ không chỉ được quan sát là lớn hơn.

### 1.2. Khoảng trống mà nghiên cứu nhắm tới

Theo proposal (`docs/proposal_dataset_aligned.docx`), các kết quả sẵn có về hiệu quả dữ liệu target nằm rải rác trên nhiều dataset, nhiều kiểu shift và nhiều framework adaptation. Còn thiếu một phân tích có hệ thống giữ cố định một dataset thực và một tập test target, thay đổi lượng dữ liệu target có nhãn trên một dải rộng, đo tường minh các ngưỡng hồi phục, và so sánh adaptation với fine-tune đơn giản khi ngân sách nhãn tăng. Các benchmark few-shot detection gần nhất với câu hỏi này nhưng đo hiệu năng tuyệt đối ở số shot cố định, trên split chia theo lớp, nên không trả lời câu hỏi "một ngân sách gán nhãn thu hồi được bao nhiêu phần của mức cải thiện có thể đạt".

### 1.3. Luận điểm chính (từ 2026-11-21)

Sau nhận xét của giảng viên ngày 2026-11-21, kết quả chính của nghiên cứu là **nhánh đối chứng** (control arm), tức phép phân tách lợi thế của DAOD:

> Ở ngân sách nhãn nhỏ (hai mức được thử là N = 10 và N = 100), phần lớn lợi thế của domain adaptation **so với fine-tune** không phải là adaptation.

Vị trí của các phần còn lại:

- **Các đường cong hiệu quả dữ liệu target** (recovery theo ngân sách N) là bối cảnh giúp luận điểm trên đo được.
- **Các ngưỡng N_BE, N75, N90** là kết quả thực tiễn thứ cấp.
- **Weather** là lần lặp lại thứ ba của phép phân tách, không phải phép đo ngưỡng thứ ba.

Luận điểm này nối trực tiếp với luận điểm của ALDI (Kay et al., CVPR 2024): mức lợi thế được báo cáo của DAOD phụ thuộc vào lựa chọn triển khai và cách dựng baseline. Nghiên cứu **không** nhằm nói "domain shift làm giảm hiệu năng detector" và cũng **không** phải là "adaptation day→night trên BDD100K". Luận điểm chỉ được nêu trong phạm vi các luật ở `.agent/DECISIONS.md` (mục 2026-11-21 và các phần bổ sung) cho phép: chỉ ở N = 10 và N = 100, chỉ là phát biểu về lợi thế so với fine-tune, và ở N = 10 phải đi kèm cách đọc so với mô hình nguồn (mục 3.10).

## 2. Câu hỏi nghiên cứu và các hướng nghiên cứu

### 2.1. Năm câu hỏi nghiên cứu

| RQ | Câu hỏi (theo proposal) | Đại lượng trả lời |
|---|---|---|
| RQ1 | Detector mất bao nhiêu hiệu năng khi chuyển giữa các domain thực trong BDD100K? | Drop = mAP_source − mAP(0); tương tác drop(compound) − drop(lighting) − drop(weather) |
| RQ2 | Lượng dữ liệu target có nhãn ảnh hưởng thế nào đến mức hồi phục hiệu năng? | Đường cong Recovery(N), kể cả theo từng lớp reliable |
| RQ3 | Ngân sách hòa vốn là bao nhiêu, và cần bao nhiêu ảnh target có nhãn để hồi phục 75% và 90% mức cải thiện có thể đạt (từ baseline source-only tới cùng detector fine-tune trên toàn pool target)? | N_BE, N75, N90 |
| RQ4 | Lượng dữ liệu target cần thiết có khác nhau giữa shift lighting, weather và compound không? | Recovery và ngưỡng theo ceiling ở cùng cỡ pool 1.738 ảnh |
| RQ5 | Khi dữ liệu target có nhãn tăng, domain adaptation có lợi thế có ý nghĩa so với fine-tune đơn giản tới khi nào? | Δ(N), crossover N×, N_eq, tỉ lệ replay |

Proposal ban đầu coi đường cong và các ngưỡng là đóng góp chính, còn giữ N95 như ngưỡng độ nhạy và một fit lũy thừa làm ước lượng phụ. Cả hai đã được thay đổi sau nhận xét của giảng viên (mục 2.2).

### 2.2. Nhận xét của giảng viên ngày 2026-11-21 và đợt bổ sung

Báo cáo kết quả bản 2026-11-08 nhận sáu điểm kỹ thuật (`docs/review_2026-11-21_lecturer_vi.md`). Bảng dưới ghi từng điểm và cách xử lý; các luật đọc kết quả được ghi vào `DECISIONS.md` trước khi bất kỳ run bổ sung nào được chấm.

| # | Nhận xét | Cách xử lý |
|---|---|---|
| 1 | Ceiling 3 epoch có thể bị undertrain (lighting chỉ khoảng 54 nghìn lượt ảnh, trong khi source model gần 120 nghìn), nên mẫu số nhỏ và mọi ngưỡng lạc quan. Cần chạy lại ceiling 12 epoch cho cả ba shift. | Chạy ceiling 12 epoch, 2 seed, cho toàn pool của ba shift và cho pool 1.738 của lighting và weather (10 run). Luật ghi trước: ceiling 12 epoch thay ceiling 3 epoch làm mẫu số **bất kể kết quả**, và cả hai bảng ngưỡng đều được công bố. |
| 2 | Kết luận RQ5 mạnh hơn bằng chứng: ở N = 1.000 fine-tune thấy khoảng 3.000 lượt ảnh có nhãn còn ALDI++ chỉ khoảng 2.000; adapt − replay ≈ 0, toàn bộ phần thua nằm ở replay. | Thí nghiệm cân bằng lượt ảnh có nhãn ở N = 1.000 (18 run) và thêm seed 1, 2 cho nhánh replay ở N = 10 và 100 (12 run). |
| 3 | Ô weather gần như rỗng: ceiling − zero-shot chỉ gấp khoảng 1,6 lần ngưỡng 0,01; phép kiểm tương tác yếu. | Thêm bảng mẫu số của recovery; kết luận về tương tác được viết lại thành "tương tác nhỏ nhất phát hiện được". |
| 4 | Về cách trình bày các lần chạy trong báo cáo. | Nhóm trao đổi trực tiếp với giảng viên; điểm này không thuộc phạm vi tài liệu. Mọi số liệu trong tài liệu là của các run trên máy local (RTX 3060). |
| 5 | R² của fit bị thổi lên nhờ các điểm âm, và fit cho ngưỡng lạc quan (lighting 2.530 so với ladder 5.000). | Bỏ fit lũy thừa; thay bằng fit log-tuyến tính chỉ trên vùng dương, đơn điệu. |
| 6 | N90 không xác định được cho weather và compound trong pool hiện có; bỏ cột N95. | N95 bị loại khỏi mọi bảng; ngưỡng chỉ đạt ở chính bậc ceiling được ghi "không xác định trong pool". |

Ngoài sáu điểm này, giảng viên đề nghị **diễn đạt lại đóng góp**: đóng góp quan trọng là nhánh điều khiển chứ không phải các con số ngưỡng (mục 1.3).

Đợt bổ sung gồm **42 run**, đóng băng trong một plan và chấm đúng một lần ngày 2026-11-23:

| Khối | Số run | Nội dung |
|---|---:|---|
| Ceiling 12 epoch | 10 | Toàn pool của lighting, weather, compound và pool 1.738 của lighting, weather; seed 0/1 |
| Ceiling 3 epoch ở pool 1.738, seed thứ hai | 2 | `fine-tune_lighting_N1738_s1`, `fine-tune_weather_N1738_s1` (2.607 update mỗi run) |
| Replay thêm seed | 12 | `replay` ở N = 10 và 100, seed 1 và 2, ba shift, số update gốc |
| Cân bằng lượt ảnh có nhãn | 18 | `adapt` và `replay` ở N = 1.000 với 3.000 update, seed 0/1/2, ba shift |

### 2.3. Hai hướng bổ sung sau góp ý tiếp theo

Sau đợt bổ sung, giảng viên góp ý tiếp và nhóm làm song song hai hướng, mỗi hướng trên một nhánh git riêng.

| | Hướng 1 (nhánh `alt-1`) | Hướng 2 (nhánh `alt-2`) |
|---|---|---|
| Câu hỏi | Các đường cong phụ thuộc vào cái gì, và fine-tune so với DA trông thế nào khi thêm trục source? | Phép phân tách có phải là tính chất riêng của ALDI++ không? |
| Nội dung | Ba phân tích trên các kết quả đã chấm: (1) mức tăng AP của một lớp đi theo số instance có nhãn của lớp đó hay theo số ảnh; (2) độ lệch chuẩn giữa các seed theo N ("vì sao không dùng active learning"); (3) source retention như một trục thứ hai bên cạnh target recovery | Lặp lại phép phân tách (FT, `adapt`, `replay`) với một phương pháp DAOD thứ hai, Adaptive Teacher (AT; Li et al., CVPR 2022), có nhánh replay của riêng nó |
| Huấn luyện mới | Không | 49 run trên RTX 3060 |
| Nhãn test | Không chấm lại plan nào, không mở nhãn test; chỉ đọc `runs/local/{campaign,rq5,revision}/scored/` và annotation của tập train | Một plan đóng băng mới (49 bộ dự đoán), chấm đúng một lần ngày 2026-11-29 |
| Thời điểm ghi luật | Trước khi chạy ba phân tích, nhưng sau khi đã biết kết quả từng bậc của RQ1–RQ5 | Trước khi có run AT nào và trước khi nhãn test được mở cho AT, nhưng sau khi đã thấy kết quả ALDI++ |
| Tính chất | **Mọi cách đọc là mô tả, không phải kiểm định xác nhận** | Ghi trước đối với AT; `replay` − FT đã biết trước (0,051–0,062 ở N = 10; 0,012–0,013 ở N = 100), nên kết quả chỉ còn phụ thuộc vào `adapt` − `replay` của AT |
| Ghi chú kết quả | `docs/results_direction1_vi.md` | `docs/results_direction2_vi.md` |

Ba ý cụ thể của hướng 1, theo góp ý của giảng viên:

1. **Mật độ pedestrian.** Source có 13.170 pedestrian trên 9.804 ảnh (1,34 mỗi ảnh); lighting có 12.265 trên 18.015 ảnh (0,68 mỗi ảnh). Pedestrian ban đêm hồi phục chậm nhất (0,46 tại N = 1.000 theo ceiling 3 epoch toàn pool) có thể một phần do ít nhãn hơn chứ không chỉ do khó về hình ảnh.
2. **Độ lệch chuẩn theo N.** SD giảm như 1/√N thì chọn ảnh ngẫu nhiên gần tối ưu; SD chững lại thì còn chỗ cho active selection.
3. **Source retention là một trục.** Vẽ (target recovery, source retention) cho từng (phương pháp, N) thành một mặt đánh đổi.

Với hướng 2, giảng viên nêu hai ứng viên, Adaptive Teacher hoặc MIC. Nhóm chọn Adaptive Teacher; MIC bị loại vì cơ chế masking của nó trùng với thành phần masking đã có trong ALDI++, và nhánh replay của nó suy biến thành fine-tune kèm source replay, nên không thêm được thông tin.

## 3. Dữ liệu và phương pháp

### 3.1. Dữ liệu và nhãn

- **Dataset:** BDD100K, bản sao local. Mọi file ảnh và nhãn gốc được kiểm tra từng file (kích thước và CRC32) so với mirror công khai `solesensei/solesensei_bdd100k` trên Kaggle (phiên bản 2) bằng `scripts/verify_source_mirror.py`; SHA256 được tính tại chỗ. CRC32 xác lập tính nhất quán nội dung, không phải chữ ký mật mã. Đây là nguồn gốc dữ liệu (provenance).
- **Nhãn:** bản phát hành detection 2018 của BDD100K. Bản này đã được thay bằng det_20; giữ bản 2018 là một quyết định có ghi lại và được nêu trong phần hạn chế. Tên lớp cũ (`person`, `bike`, `motor`) được ánh xạ sang tên chuẩn.
- **Mười lớp, ID 1–10 (background 0):** pedestrian, rider, car, truck, bus, train, motorcycle, bicycle, traffic light, traffic sign.
- **Làm sạch box** dùng chung cho train và ground truth COCO: bỏ box sai định dạng, không hữu hạn hoặc có kích thước không dương; clip theo biên ảnh; bỏ box rỗng sau khi clip. Polygon lane và drivable-area bị loại.

### 3.2. Split

Thư mục train gốc có 70.000 ảnh, trong đó 69.863 ảnh có bản ghi annotation; 137 ảnh còn lại được liệt kê và loại ra. Tập test công khai 20.000 ảnh không có nhãn detection và không được dùng. 69.863 ảnh được chia **một lần**, seed 20260916, thành 55.000 ảnh train và 14.863 ảnh held-out test; val chính thức (10.000 ảnh) được giữ nguyên.

- **Phân tầng:** phân bổ Hamilton (largest remainder) trước theo ô (timeofday, weather), rồi theo scene trong từng ô; trong mỗi tầng, tên file đã sắp xếp được xáo bằng một bộ sinh `random.Random(20260916)`. Nhãn lớp và số box không ảnh hưởng tới việc chia.
- **Ảnh trùng nội dung** (cùng SHA256) được giữ trong cùng một split bằng cách hoán đổi với ảnh đơn lẻ trong cùng tầng. Ảnh trùng trong nội bộ một split được giữ lại và công bố (train thừa một ảnh, val hai ảnh). Hash nội dung không phát hiện được ảnh gần trùng hay ảnh cùng nhóm địa lý/video.
- **Đóng băng:** thành viên của từng split được cố định bằng manifest và SHA256, không chỉ bằng seed (`data/bdd100k_revised/`; bản tham chiếu `data/split_reference/`). Split dựng lại trên máy local khớp 7/7 hash. Không ảnh nào nằm ở hai split, theo cả tên file lẫn nội dung.

| Domain | Điều kiện | Train pool | Final test | Val dùng để chọn |
|---|---|---:|---|---|
| source | daytime, clear | 9.804 | 2.650 | 1.764 (chọn checkpoint source) |
| lighting | night, clear | 18.015 | 4.869 | 3.274 (chỉ dùng cho pilot schedule) |
| weather | daytime, rainy | 1.985 | 933 (537 test + 396 val) | không có |
| compound | night, rainy | 1.738 | 756 (470 test + 286 val) | không có |

Tập test gốc của weather và compound (537 và 470 ảnh) thấp hơn mức tối thiểu 600 ảnh, nên ảnh val của hai domain này được chuyển sang final test (sửa đổi ngày 2026-10-19). Thư mục vật lý, manifest và các tổng 55.000 / 14.863 / 10.000 không đổi; vai trò của ảnh được suy ra trong code và kiểm tra ở mỗi lần đọc manifest. Hệ quả:

- Weather và compound **không có val để chọn mô hình**. Ảnh val của hai domain này là ảnh test và không bao giờ được dùng để chọn.
- Vì vậy mọi run trên target giữ **update cuối** của một schedule cố định, không chọn checkpoint.
- Công bố kèm theo sửa đổi: trước ngày 2026-10-19, EDA đã đọc nhãn val của weather/compound ở mức mô tả, và một run smoke trên CPU đã validate trên một ảnh val của weather; không quyết định mô hình hay lựa chọn nào dùng tới chúng.

### 3.3. Gate zero-shot

Trước khi chạy bất kỳ ladder nào, khoảng cách zero-shot của từng shift được đo bằng source model: điểm trên source val trừ điểm trên train pool của target (model chưa từng thấy pool này), nên không nhãn held-out nào bị đọc. Một shift bị gắn cờ nếu CI 95% của khoảng cách không vượt 0,01 AP. Bootstrap 1.000 lần.

| Shift | Khoảng cách zero-shot (AP) | CI 95% |
|---|---:|---:|
| lighting | 0,100 | 0,091–0,110 |
| weather | 0,032 | 0,024–0,041 |
| compound | 0,129 | 0,121–0,139 |

Cả ba shift qua gate (2026-11-05). Weather qua với khoảng cách nhỏ nhất, nên **mọi kết quả của weather phải được báo kèm CI và mức thay đổi AP thô**.

### 3.4. Detector, source model và tài nguyên tính toán

- **Detector:** Faster R-CNN R50-FPN (torchvision), khởi tạo từ COCO, chạy ở độ phân giải gốc 1280×720 (`min_size=720`, `max_size=1280`; FPN chỉ pad chiều cao lên 736 để chia hết cho 32, không resize). Kiến trúc này được chọn vì RQ5: hầu hết các bản triển khai DAOD công khai nhắm vào Faster R-CNN. Nó không được chọn vì kết quả smoke test.
- **Augmentation của FT:** lật ngang ảnh và box, tái lập được theo seed/epoch/tên ảnh.
- **Source model:** huấn luyện một lần trên 9.804 ảnh source: 12 epoch, batch 4, AMP, LR 0,005, warmup 500, seed 0, tổng 29.412 update (khoảng 118.000 lượt ảnh). Checkpoint được chọn chỉ trên source val; checkpoint được chọn chính là update cuối (bước 29.412). Reliable mAP50:95 là **0,3517 trên source val** (0,352) và 0,3422 trên source test (0,342). Mọi nhánh trên target đều khởi tạo từ checkpoint này.
- **Máy:** mọi run huấn luyện và mọi lượt chấm test chạy trên một máy local, RTX 3060 12 GB; ba phân tích của hướng 1 không huấn luyện gì, chỉ đọc kết quả đã chấm và chạy trên CPU (torch 2.11.0+cu128, torchvision 0.26.0, pycocotools 2.0.11; khoảng 8,4 ảnh/giây ở batch 2 với AMP).
- **Checkpoint và provenance:** checkpoint được ghi atomic và resume chính xác từ `last.pt` với đúng thiết lập gốc. Mỗi run ghi SHA256 của mọi file trong `scripts/bdd_pipeline/` (và `scripts/bdd_adapt/`, `scripts/bdd_at/` với các run tương ứng); các thư mục này được giữ nguyên từng byte, code phân tích mới nằm ở `scripts/analyze_*.py`.

### 3.5. Schedule của các run trên target và cách chốt

Mọi run fine-tune trên target (các bậc ngân sách, ceiling, đối chứng) theo một luật: huấn luyện **max(S update, E epoch)** trên N ảnh đã lấy mẫu rồi giữ update cuối. Thiết lập cố định: batch 2 (accumulation 1), SGD momentum 0,9, weight decay 5·10⁻⁴, warmup 50 update rồi cosine về 1% LR, gradient clip 10, AMP.

S, E và LR được chốt bằng một pilot **chỉ trên lighting val** (3.274 ảnh), theo luật viết ngày 2026-10-30, trước khi đọc kết quả pilot:

- δ = max(0,005; SD mẫu của ba seed N100 S250).
- **LR:** 1e-3, trừ khi 5e-4 hơn nó quá δ ở N1000 E5.
- **S:** trong S ∈ {125, 250, 500} ở N = 100, lấy điểm tốt nhất; nếu nhiều giá trị nằm trong δ thì chọn **S lớn nhất**, để ngân sách nhỏ không thiếu update.
- **E:** trong E ∈ {2, 3, 5, 10} ở N = 1.000, lấy điểm tốt nhất; nếu nhiều giá trị nằm trong δ thì chọn **E nhỏ nhất**.
- Các run N = 10 chỉ được báo cáo, không dùng để chọn. Không có vòng pilot bổ sung.

Kết quả pilot trên máy local (`runs/local/schedule_pilot/summary.json`, reliable mAP50:95 trên lighting val):

| Run | Số update | Lighting val reliable |
|---|---:|---:|
| N0 (source model) | 0 | 0,2468 |
| N100 S125 | 125 | 0,2503 |
| N100 S250, seed 0/1/2 | 250 | 0,2554 / 0,2547 / 0,2539 |
| N100 S500 | 500 | 0,2514 |
| N1000 E2 | 1.000 | 0,2746 |
| N1000 E3 | 1.500 | 0,2780 |
| N1000 E5, LR 1e-3 | 2.500 | 0,2797 |
| N1000 E10 | 5.000 | 0,2772 |
| N1000 E5, LR 5e-4 | 2.500 | 0,2775 |
| N10 S250 | 250 | 0,1969 |
| N10 S500 | 500 | 0,1834 |

Áp dụng luật đúng như đã viết (2026-11-05):

- δ = max(0,005; SD 0,0007) = **0,005**.
- **LR = 1e-3:** 5e-4 thấp hơn 0,0022 ở N1000 E5.
- **S = 500:** tốt nhất là S250 (0,2554); S500 nằm trong δ (kém 0,0040), S125 thì không (kém 0,00503); S lớn nhất trong δ được chọn.
- **E = 3:** tốt nhất là E5 (0,2797); E3 (kém 0,0017) và E10 (kém 0,0026) nằm trong δ; **E2 kém 0,00511, nằm ngoài δ đúng 0,0001**. E = 3 vì vậy được chọn với biên rất mỏng; luật được áp dụng như đã viết, không tranh luận lại.

Hệ quả của schedule **S = 500, E = 3, LR 1e-3, batch 2**:

- N ≤ 333 nhận 500 update; với N = 10 đó là khoảng 100 epoch.
- N ≥ 500 nhận 1,5·N update (3 epoch ở batch 2); ví dụ N = 1.000 nhận 1.500 update, tức khoảng 3.000 lượt ảnh có nhãn.
- Cả hai run N = 10 của pilot thấp hơn N0 quá δ (0,050 và 0,063 AP). Negative transfer ở bậc N = 10 được ghi nhận là một kết quả, không phải lý do để chỉnh lại schedule.
- Mỗi ngưỡng đo được là của schedule cụ thể này, không phải của riêng dữ liệu; đường cong đo "dữ liệu cộng với lượng huấn luyện tương ứng".

### 3.6. Ladder ngân sách, seed, ceiling và đối chứng

*Ngân sách nhãn* N là số ảnh target có nhãn mà một run được huấn luyện.

| Thành phần | Định nghĩa |
|---|---|
| Ladder | N = 10, 25, 50, 100, 250, 500, 1.000 và toàn pool; lighting có thêm 2.000, 5.000, 10.000 |
| Seed lấy mẫu | 3 seed (0, 1, 2) cho mỗi bậc dưới toàn pool |
| Lồng nhau | Subset lồng nhau theo seed: với cùng seed, mẫu N = 25 chứa mẫu N = 10; mẫu chỉ lấy từ train pool |
| Ceiling 3 epoch | FT trên toàn pool theo đúng schedule trên, seed 0/1; là bậc cao nhất của ladder |
| Ceiling 12 epoch | Toàn pool, 12 epoch (bằng số epoch của source model), seed 0/1, mọi thiết lập khác giữ nguyên, giữ update cuối; thêm sau khi ladder đã được chấm |
| Ceiling ở cùng cỡ pool (matched pool) | Ceiling của lighting và weather tính lại ở cỡ pool của compound, 1.738 ảnh, cho cả 3 epoch và 12 epoch, seed 0/1 (seed 1 của bản 3 epoch được thêm trong đợt bổ sung). Các kết luận RQ4 về so sánh giữa các shift dựa trên những ceiling này |
| Đối chứng khởi tạo COCO | Ở N = 100 và N = 1.000, cùng run nhưng khởi tạo từ trọng số COCO thay cho source model, seed 0 |

Plan campaign có **87 bộ dự đoán** (391.368 lượt ảnh huấn luyện): dự đoán của source model trên test, 80 run fine-tune và 6 run đối chứng COCO. Số update đã ghi trước của các run ceiling trong đợt bổ sung: 108.096 (lighting toàn pool, 12 epoch; khoảng 216.000 lượt ảnh, so với khoảng 54.000 của ceiling 3 epoch), 11.916 (weather toàn pool, 12 epoch), 10.428 (pool 1.738, 12 epoch) và 2.607 (pool 1.738, 3 epoch).

Giá trị các mốc dùng làm tử số và mẫu số (reliable mAP50:95 trên final test, trung bình seed; `ceiling_e12_vs_e3.csv`, `rq1_drop.csv`):

| Shift | mAP(0) zero-shot | Ceiling 3 epoch, toàn pool | Ceiling 12 epoch, toàn pool | Ceiling 3 epoch, pool 1.738 | Ceiling 12 epoch, pool 1.738 |
|---|---:|---:|---:|---:|---:|
| lighting | 0,2438 | 0,2960 | 0,2989 | 0,2777 | 0,2756 |
| weather | 0,3201 | 0,3355 | 0,3310 | 0,3344 | 0,3300 |
| compound | 0,2194 | 0,2572 | 0,2578 | 0,2572 | 0,2578 |

Với compound, toàn pool chính là 1.738 ảnh. mAP của source model trên source test là 0,3422.

### 3.7. Metric, Drop, Recovery và ngưỡng

- **Metric chính:** mAP50:95 lấy trung bình trên một danh sách lớp cố định cho mọi domain: **pedestrian, car, traffic light, traffic sign** (gọi là *reliable mAP*). Đây là bốn lớp có nhiều instance nhất ở cả bốn domain. Metric là `null` nếu thiếu bất kỳ lớp nào trong bốn lớp. Danh sách theo ngưỡng support đã bị bỏ.
- **Phân tích độ nhạy:** trung bình 10 lớp.
- **Một đường đánh giá duy nhất:** pycocotools qua `scripts/bdd_pipeline/evaluation.py`; `image_id` ánh xạ theo `file_name`.

**Drop** = mAP_source − mAP(0), với mAP_source là điểm của source model trên source test và mAP(0) là điểm của source model trên test của target (zero-shot).

**Recovery(N)** = (mAP(N) − mAP(0)) / (mAP_c − mAP(0)).

- mAP_c là ceiling fine-tune trên toàn pool của target, **không bao giờ là mAP_source**. Một domain target có thể khó hơn source về bản chất (đêm khó hơn ngày), nên chuẩn hóa theo mAP_source sẽ trộn khoảng cách domain với độ khó nội tại. mAP_c là ceiling thực nghiệm, phụ thuộc detector, schedule và cỡ pool; nó không phải cận trên lý thuyết.
- Recovery **không bị cắt**: giá trị âm nghĩa là model tệ hơn zero-shot; giá trị trên 1 nghĩa là một run vượt mốc tham chiếu.
- **Mẫu số tối thiểu 0,01 AP.** Khi mẫu số không vượt mức này, recovery không xác định và kết quả được báo bằng thay đổi AP thô.
- **Hai ceiling cạnh nhau.** Từ 2026-11-21, mAP_c theo luật là trung bình seed của ceiling 12 epoch, bất kể kết quả; run 3 epoch trên toàn pool trở thành bậc cao nhất của ladder. Ngưỡng được báo theo **cả hai ceiling, đặt cạnh nhau, không chọn bên nào là tốt hơn** (luật báo cáo 2026-11-23). Cách đọc khoảng: ngưỡng theo ceiling 3 epoch là cận dưới; theo ceiling 12 epoch là cận trên ở những bậc lớn mà chính bậc đó có thể chưa được huấn luyện đủ, vì các bậc của ladder vẫn chỉ chạy 3 epoch.
- **"Cao hơn đáng kể"** (luật ghi trước cho so sánh E12 − E3): chênh lệch ghép cặp ≥ δ = 0,005 AP với cận dưới CI 95% trên 0.
- **Recovery có nhiều lần bootstrap không xác định** (luật 2026-11-23, đặt sau khi thấy kết quả, mang tính mô tả): khi quá 5% lần bootstrap của một đường recovery không xác định, giá trị recovery, dải CI, ngưỡng và fit của nó được ghi là không xác định, kèm số lần. Luật này áp dụng cho **weather theo ceiling 12 epoch** (339 trong 1.000 lần ở toàn pool; ở pool 1.738 mẫu số là 0,0099 AP, không xác định ngay ở ước lượng điểm). Weather khi đó được báo bằng AP thô so với cả hai ceiling.
- **Recovery theo từng lớp reliable** cũng được báo, để tách việc học lại prior của lớp khỏi việc học đặc trưng hình ảnh mới.

**Ngưỡng**, định nghĩa theo kiểu bền vững trên đường recovery đã lấy trung bình seed:

| Ngưỡng | Định nghĩa |
|---|---|
| N_BE | Bậc N > 0 nhỏ nhất mà từ đó trở lên recovery luôn > 0 (hòa vốn) |
| N75 | Bậc N nhỏ nhất mà từ đó trở lên recovery luôn ≥ 0,75 |
| N90 | Bậc N nhỏ nhất mà từ đó trở lên recovery luôn ≥ 0,90 |

- **N95 đã bị bỏ** khỏi mọi bảng báo cáo.
- Ngưỡng nào chỉ đạt ở chính bậc ceiling (nơi recovery bằng 1 theo định nghĩa) được ghi **"không xác định trong pool (> bậc cuối chưa đạt)"**.
- Khoảng của mỗi ngưỡng lấy từ dải CI 95% của đường recovery.

### 3.8. Bootstrap, khoảng tin cậy, tương tác và fit

- **Bootstrap phân cấp:** ảnh test được lấy mẫu lại 1.000 lần (seed 20261030) và seed lấy mẫu cũng được lấy lại; biến thiên giữa các seed của ceiling được truyền vào mẫu số, với trung bình mAP_c dùng cho ước lượng điểm. Mọi CI trong tài liệu là CI 95%.
- **Ghép cặp:** mọi plan dùng cùng 1.000 lần lấy mẫu lại ảnh test, nên mọi so sánh giữa các nhánh (DA − FT, E12 − E3, AT so với ALDI++) được ghép cặp trên cùng các lần lấy mẫu.
- **Tương tác** của hai yếu tố shift: drop(compound) − drop(lighting) − drop(weather). Ngoài CI, báo cáo nêu nửa độ rộng CI và tương tác nhỏ nhất phát hiện được, (z₀,₉₇₅ + z₀,₈₀)·SE với SE là độ lệch chuẩn bootstrap, theo AP và theo tỉ lệ so với drop của weather. Phát biểu được phép là "không phát hiện được tương tác nhỏ hơn mức này", không phải "không có bằng chứng về tương tác".
- **Fit log-tuyến tính** Recovery = α + β·ln N (bình phương tối thiểu thường), chỉ dùng để nội suy; fit lũy thừa của proposal đã bị bỏ khỏi báo cáo.
  - Vùng fit: từ bậc đầu tiên có cận dưới CI 95% trên 0 (và giữ như vậy ở mọi bậc lớn hơn) tới bậc lớn nhất dưới ceiling; bậc ceiling bị loại.
  - Cần ít nhất 4 bậc, nếu không thì không fit và kết quả là khoảng ladder.
  - R² và RMSE chỉ tính trên vùng fit.
  - Kiểm tra ngoài mẫu: fit trên ba bậc thấp nhất của vùng, dự đoán các bậc còn lại và bậc ceiling.
  - Ngưỡng từ fit chỉ được trích dẫn khi là nội suy trong vùng fit và nằm trong khoảng ladder tương ứng; cận CI bị chặn được viết "> bậc lớn nhất của vùng". Fit theo lớp mâu thuẫn với một bậc đo được thì không được trích dẫn.
  - Độ nhạy: cùng fit với vùng bắt đầu từ N_BE điểm.
  - Luật chọn vùng fit được viết sau khi đã thấy đường cong, nên fit chỉ mang tính mô tả.

### 3.9. Kỷ luật chấm test: plan đóng băng, chấm đúng một lần

Không run nào đọc nhãn test trong lúc huấn luyện; manifest của mỗi run ghi lại điều này (`test_labels_accessed` = false). Sau khi một nhóm run kết thúc, toàn bộ file dự đoán của nhóm được đóng băng trong một plan (kèm hash của từng file và từng checkpoint), rồi plan được chấm **đúng một lần**. Lập plan không mở annotation test; một marker `.opened` chặn mọi lần chấm lại, plan khác hoặc chấm lại sau khi hoàn tất. Ngoại lệ duy nhất là tiếp tục chính lượt chấm bị gián đoạn (`--resume-interrupted`), không thêm tự do lựa chọn nào vì dự đoán đã đóng băng và phép chấm là tất định.

| Plan | Nội dung | Số bộ dự đoán | Số lượt chấm | Ngày chấm | sha256 của plan |
|---|---|---:|---:|---|---|
| campaign | fine-tune, ceiling 3 epoch, đối chứng COCO | 87 | 176 | 2026-11-06 | `a1c5eb9f…9436a44` |
| RQ5 | ALDI++ và replay theo luật gốc | 46 | 94 | 2026-11-07 | `3df3d788…b4b7` |
| bổ sung (revision) | ceiling 12 epoch, seed replay bổ sung, thí nghiệm cân bằng | 42 | 84 | 2026-11-23 | `de135bcc…0282` |
| phương pháp thứ hai (`alt-2`) | Adaptive Teacher: `at-adapt`, `at-replay`, `at-noalign` | 49 | 100 | 2026-11-29 | `a47214dd…47c7` |

Cả bốn plan dùng schema 3, bootstrap 1.000 lần với seed 20261030, cùng hash split, cùng model contract và cùng code đánh giá. Trước khi đóng băng plan bổ sung và plan AT, một checklist được kiểm cho mọi run (đã hoàn tất, số update bằng số đã ghi trước, hash cài đặt và hash file dự đoán khớp, không còn `last.pt`). Ba phân tích của hướng 1 không thêm plan nào; chúng đọc 354 lượt chấm của ba plan đầu (176 + 94 + 84). Điều được khẳng định là: mỗi plan đóng băng được chấm đúng một lần.

### 3.10. RQ5: ALDI++, nhánh replay và các đại lượng phân tách

**Phương pháp.** ALDI++ (Kay et al., *Align and Distill*, CVPR 2024), được cài lại trên cùng Faster R-CNN R50-FPN của torchvision (`scripts/bdd_adapt/`) và khởi tạo từ cùng source model như FT. Lý do chọn: detector mặc định của benchmark ALDI là R50-FPN; ALDI cài lại Adaptive Teacher, MIC, PT, UMT và SADA trên detector đó; và ALDI++ là phương pháp mạnh nhất được báo cáo ở đó. Repo gốc không có file giấy phép nên code không được sao chép.

Cấu hình theo ALDI++: EMA teacher; ảnh có nhãn nhận augmentation mạnh và random erasing; trên ảnh không nhãn, student nhận augmentation mạnh cộng block masking kiểu MIC (tỉ lệ 0,5, khối 32 px), teacher nhận bản augment yếu; soft distillation trên cả bốn đầu ra (phân loại và hồi quy của RoI head, objectness và hồi quy của RPN); pseudo-label cứng (ngưỡng 0,8) chỉ dùng để lấy mẫu anchor và proposal; không có feature alignment; model được chấm là EMA teacher.

**Khác biệt đã khai báo so với ALDI++ gốc:** ảnh cố định 1280×720, không multiscale; không có burn-in riêng (dùng lại source model); 2 ảnh có nhãn + 2 ảnh không nhãn mỗi step, LR 1e-3; việc đưa ảnh target có nhãn vào luồng có nhãn (semi-supervised, 1 source + 1 target) là phần mở rộng của nghiên cứu này.

**Các nhánh:**

| Nhánh | Luồng có nhãn (2 ảnh/step) | Luồng không nhãn (2 ảnh/step) | Số update |
|---|---|---|---|
| FT (campaign) | 2 ảnh target có nhãn | không có | max(500, 3 epoch) |
| `adapt`, N = 0 (UDA) | 2 ảnh source | toàn pool target, nhãn bị ẩn | 2.000 |
| `adapt`, N > 0 | 1 ảnh source + 1 ảnh trong N ảnh target có nhãn | toàn pool target | max(2.000, 2N) |
| `replay` (đối chứng) | như `adapt` | không có, không distill | như `adapt` |

Nhánh `replay` vẫn trộn ảnh source, vẫn dùng augmentation mạnh và EMA teacher; nó chỉ bỏ luồng target không nhãn và distillation. Do đó:

- **adapt − replay** là giá trị của distillation trên ảnh target không nhãn, tức phần adaptation;
- **replay − FT** là giá trị của công thức huấn luyện (trộn ảnh source, augmentation mạnh, EMA).

`adapt` dùng đúng các subset target lồng nhau của FT, nên mọi hiệu số được ghép theo seed lấy mẫu.

**Pilot (chỉ trên lighting val), luật viết ngày 2026-11-03 trước mọi kết quả pilot.** `adapt` ở N = 0 và N = 100 (seed 0), mỗi cấu hình với EMA α ∈ {0,999; 0,9996}, 6.000 update; EMA teacher được đánh giá ở bước 0 và mỗi 500 update trên một tập con cố định 1.000 ảnh của lighting val. Luật: chọn α có trung bình đỉnh cao hơn (hòa trong δ = 0,005 thì lấy 0,9996); T là bước nhỏ nhất mà cả hai run nằm trong δ so với đỉnh của chính nó và giữ như vậy về sau; gate đúng đắn: teacher N = 0 tại T không được thấp hơn giá trị bước 0 quá δ; độ dài run T_run = max(T, 2N).

| Bước | N0, α 0,9996 | N100, α 0,9996 | N0, α 0,999 | N100, α 0,999 |
|---:|---:|---:|---:|---:|
| 0 | 0,2497 | 0,2497 | 0,2497 | 0,2497 |
| 1.000 | 0,2558 | 0,2615 | 0,2535 | 0,2629 |
| 2.000 | 0,2588 | 0,2679 | 0,2508 | 0,2656 |
| 4.000 | 0,2593 | 0,2712 | 0,2474 | 0,2653 |
| 6.000 | 0,2584 | 0,2715 | 0,2474 | 0,2654 |

Kết quả chốt (2026-11-06): **α = 0,9996** (trung bình đỉnh 0,2656 so với 0,2603) và **T = 2.000**; gate đạt (N = 0 tại T là 0,2588, trên 0,2497 ở bước 0). Được công bố, không chỉnh quanh: lợi ích UDA trên lighting val nhỏ (+0,009 AP), và N = 100 còn tăng nhẹ sau T (0,268 → 0,272).

**Grid gốc (46 run):** `adapt` N = 0, seed 0/1 cho mỗi shift; `adapt` semi-supervised ở N = 10, 100, 1.000 cho mỗi shift, thêm 5.000 cho lighting, seed 0/1/2; `replay` seed 0 ở N = 10, 100 và 1.000 cho mỗi shift, cùng một run `replay` ở N = 0 chỉ dùng source (không có ảnh target nên dùng chung cho cả ba shift). Tổng: 6 + 30 + 10 = 46 run.

**Run bổ sung (30 run trong plan bổ sung):** `replay` thêm seed 1 và 2 ở N = 10 và 100 (12 run); `adapt` và `replay` ở N = 1.000 với 3.000 update thay vì 2.000, 3 seed (18 run). Đây là **thí nghiệm cân bằng lượt ảnh có nhãn**: luật T_run = max(T, 2N) được ghi khi giả định FT chạy 2 epoch, nhưng pilot chốt FT ở E = 3 và luật không được sửa, nên ở N = 1.000 FT thấy khoảng 3.000 lượt ảnh target có nhãn (1.500 update × 2 ảnh) còn `adapt`/`replay` chỉ khoảng 2.000 (2.000 update × 1 ảnh). Với 3.000 update, số lượt bằng nhau. Các run gốc vẫn là kết quả đã ghi trước; các run cân bằng là đối chứng cho yếu tố gây nhiễu này. `replay` ở N = 1.000 với số update gốc chỉ có seed 0.

**Các đại lượng:**

| Đại lượng | Định nghĩa | Thời điểm ghi luật |
|---|---|---|
| Δ(N) | `adapt` − FT, ghép theo seed lấy mẫu; với N = 0 là so với zero-shot. CI từ bootstrap phân cấp trên cùng các lần lấy mẫu lại ảnh test của FT | 2026-11-03, trước grid |
| Lợi thế có ý nghĩa | Δ ≥ 0,005 và cận dưới CI 95% > 0 | 2026-11-03 |
| Crossover N× | Bậc N nhỏ nhất mà từ đó, ở mọi bậc lớn hơn đã thử, không còn lợi thế có ý nghĩa | 2026-11-03 |
| N_eq | Ngân sách FT cho cùng mAP với DA, nội suy tuyến tính theo log N; dùng điểm cắt bền vững (lần cắt lên cuối cùng của đường FT), chi tiết này được thêm khi phân tích vì FT xuống dưới mAP(0) ở N nhỏ | 2026-11-03; điểm cắt bền vững: mô tả |
| Phân tách theo ô | adapt − replay và replay − FT, seed 0 | 2026-11-03 |
| **Tỉ lệ replay** share(N) | (replay − FT) / (adapt − FT) trên reliable mAP, trên các seed chung của cả ba nhánh, ghép theo seed. CI: ảnh test lấy mẫu lại chung cho ba nhánh, seed lấy lại theo bộ ba. Không xác định khi \|adapt − FT\| < δ = 0,005 (cho ước lượng điểm và cho từng lần bootstrap); chỉ được trích dẫn kèm khoảng khi không quá 5% lần bootstrap không xác định. Báo ở N ∈ {10, 100, 1.000}; N = 0 lập bảng riêng (khi đó FT là source model) | 2026-11-21, sau khi đã thấy grid gốc: mô tả |
| So với mô hình nguồn | adapt(N) − mAP(0) và replay(N) − mAP(0) kèm CI, và tỉ lệ (replay − mAP(0)) / (adapt − mAP(0)), vì FT ở N ≤ 50 thấp hơn zero-shot | 2026-11-21 |

**Luật nêu luận điểm chính** (ghi ngày 2026-11-21 và phần bổ sung 2, trước khi các run bổ sung được chấm): "phần lớn lợi thế không phải là adaptation" được ủng hộ ở ngân sách N khi, ở **cả ba shift** và với **ba seed của nhánh replay**, adapt − FT > 0, share(N) > 0,5 với cận dưới CI 95% trên 0,5, và không quá 5% lần bootstrap không xác định.

- Chỉ đánh giá ở **N = 10 và N = 100**. Một tỉ lệ trên 0,5 của một *phần thua* (N = 1.000) không phải bằng chứng cho luận điểm; nó được báo ở phần thí nghiệm cân bằng.
- Không nêu ở N = 0.
- Luận điểm được diễn đạt là phát biểu về lợi thế **so với fine-tune**. Vì FT ở N ≤ 50 thấp hơn source model, ở N = 10 hai cách đọc (so với FT và so với mô hình nguồn) phải được báo cạnh nhau.
- Luật được viết sau khi đã thấy tỉ lệ của seed 0 (0,82–0,95 ở N = 10 và 0,78–0,86 ở N = 100), nên phần xác nhận độc lập là hai seed mới của nhánh replay.

**Luật đọc thí nghiệm cân bằng** (ghi trước khi chấm): với adapt − FT ở N = 1.000 dưới số lượt ảnh có nhãn bằng nhau, "FT dẫn trước từ N = 1.000" đứng vững nếu ước lượng ≤ −δ và cận trên CI 95% dưới 0; nếu không, kết luận về crossover được rút lại và báo cáo ghi là không có khác biệt có ý nghĩa ở N = 1.000. Luật được áp dụng cho từng shift.

**Mốc tham chiếu trong các bảng RQ5:** trung bình seed của FT trên toàn pool với 3 epoch, ghi nhãn "FT toàn pool, 3 epoch" chứ không gọi là "ceiling".

### 3.11. Hướng 2 (`alt-2`): Adaptive Teacher với nhánh replay riêng, và luật G

**Phương pháp.** AT (Li et al., CVPR 2022) được cài lại trong gói mới `scripts/bdd_at/` trên cùng detector, từ cùng source model, với cùng luồng dữ liệu, seed, subset lồng nhau và strong augmentation của bản ALDI++. Không sao chép code (repo của AT có giấy phép CC BY-NC 4.0). Mỗi update:

- **Luồng có nhãn (2 ảnh):** một lượt supervised trên cả bản strong và bản weak (chỉ lật ngang) của 2 ảnh có nhãn. Thành phần luồng giống ALDI++: N = 0 dùng 2 ảnh source; N > 0 dùng 1 ảnh source + 1 ảnh target có nhãn.
- **Luồng không nhãn (2 ảnh target):** EMA teacher gán pseudo-label cứng trên bản weak (điểm ≥ 0,8); student học trên bản strong, chỉ với loss phân loại RoI và objectness của RPN, trọng số 1,0.
- **Bộ phân biệt miền:** bốn lớp conv 3×3 trên đặc trưng FPN P2, gradient reversal −1, nhận ảnh source bản weak (nhãn 0) và ảnh target không nhãn bản weak (nhãn 1), trọng số 0,1 (giá trị của bài báo gốc).
- **Cấu hình chung:** EMA 0,9996, LR 1e-3, warmup 50, clip 10, AMP, số update max(2.000, 2N), giữ EMA teacher của update cuối.

**Khác biệt đã khai báo so với bài báo gốc:** R50-FPN và P2 thay cho VGG16/R101 và res4; ảnh cố định 1280×720; không burn-in, bộ phân biệt miền bắt đầu chưa huấn luyện và nằm ngoài EMA; batch 2 + 2, LR 1e-3 và 2.000 update thay cho 16 + 16, LR 0,04 và hơn 50 nghìn update; trọng số loss theo bài báo AT; bộ phân biệt miền chỉ thấy bản weak của source; không hue jitter; teacher ở chế độ eval; giữ update cuối thay vì checkpoint chọn tay; ảnh target có nhãn trong luồng có nhãn là phần mở rộng của nghiên cứu này và không bao giờ là đầu vào của bộ phân biệt miền.

| Nhánh | Luồng có nhãn | Luồng không nhãn | Bộ phân biệt miền | Vai trò |
|---|---|---|---|---|
| `at-adapt` | có (strong + weak) | có, pseudo-label cứng | có | phương pháp đầy đủ |
| `at-replay` | như `at-adapt` | không | không | nhánh đối chứng của riêng AT |
| `at-noalign` | như `at-adapt` | có, pseudo-label cứng | không | mô tả, chỉ seed 0: tách pseudo-label khỏi bộ phân biệt miền |

**Hai nhánh đối chứng không độc lập.** `at-replay` chỉ khác nhánh replay của ALDI++ ở bản weak của ảnh có nhãn. Phương pháp thứ hai vì vậy lặp lại phép phân tách với một cơ chế dùng luồng không nhãn khác, không phải với một đối chứng độc lập; câu này được in kèm kết quả.

**Pilot (chỉ trên lighting val, tập con 1.000 ảnh của pilot RQ5).** Hai run `at-adapt` (lighting, seed 0, N = 0 và N = 100), trọng số 0,1, 2.000 update. Luật ghi trước: trọng số bộ phân biệt miền cố định 0,1, chỉ thay bằng 0,01 nếu có loss không hữu hạn hoặc quá 1% update bị bỏ sau update 50; không chọn theo mAP trên val; T = 2.000 và α = 0,9996 không được chọn lại. Luật dừng: nếu teacher N = 0 tại update 2.000 thấp hơn giá trị bước 0 quá 0,005 thì không có grid và không chấm.

| N | update 0 | 500 | 1.000 | 1.500 | 2.000 |
|---|---:|---:|---:|---:|---:|
| 0 | 0,2497 | 0,2536 | 0,2564 | 0,2585 | 0,2601 |
| 100 | 0,2497 | 0,2554 | 0,2617 | 0,2650 | 0,2674 |

- Kiểm tra bản cài đạt: teacher ở update 0 bằng 0,2497; 21 pseudo box ở update 1.
- Giữ trọng số 0,1: không có loss không hữu hạn, không có update bị bỏ sau update 50.
- Luật dừng không kích hoạt: teacher N = 0 tại 2.000 cao hơn bước 0 là 0,0104.
- **Phân loại "độ sống" của phần alignment** (ghi trước, đọc từ log huấn luyện): "chưa huấn luyện" (untrained) nếu trung bình 100 update thấp nhất của L_D^src + L_D^tgt vẫn trên 1,336; "bộ phân biệt thắng" (discriminator wins) nếu trung bình 500 update cuối dưới 1,0 với độ chính xác cân bằng (balanced accuracy) trên 0,9; còn lại là "đang giằng co" (contested). Chỉ "đang giằng co" mới được mô tả là alignment đang hoạt động. Kết quả: **"chưa huấn luyện" ở cả hai run** (trung bình 100 update thấp nhất 1,357 và 1,361; 500 update cuối 1,379 và 1,382; độ chính xác cân bằng 0,54 và 0,53; mức đoán ngẫu nhiên là 2 ln 2 ≈ 1,386). Theo luật, nhánh `at-adapt` được gọi trong mọi phát biểu là **"công thức AT với phần alignment không có hiệu lực"** (AT recipe with ineffective alignment; mean teacher với pseudo-label cứng và hai bản weak/strong của ảnh có nhãn), và không điều gì được mô tả là alignment đang hoạt động. Không chỉnh lại gì.

**Grid (49 run, một plan):** `at-adapt` và `at-replay` ở N = 10 và N = 100, ba shift, seed 0/1/2 (36 run); `at-adapt` ở N = 0, seed 0/1, ba shift, cùng một run `at-replay` chỉ dùng source (7 run); sáu run `at-noalign` ở N ∈ {10, 100}, ba shift, seed 0. Không run nào lỗi.

**Luật G (generalisation rule), ghi ngày 2026-11-28.** Với lợi thế (gain) = adapt − FT, d = adapt − replay, share = (replay − FT) / gain, trên reliable mAP50:95 và các seed chung của ba nhánh:

| Thành phần | Giá trị | Điều kiện (lấy điều kiện đầu tiên khớp) |
|---|---|---|
| Trạng thái ô (shift × N) | thiếu (missing) | ít hơn 3 seed chung |
| | không có lợi thế (no advantage) | gain ≤ 0 |
| | chưa xác định (undetermined) | 0 < gain < 0,005, hoặc quá 5% lần bootstrap không xác định |
| | đạt (supported) | share > 0,5 với cận dưới CI 95% trên 0,5 |
| | bị bác (contradicted) | cận trên CI dưới 0,5 |
| | chưa kết luận (inconclusive) | còn lại |
| Nhãn luồng không nhãn (theo d) | có thêm (adds) | d ≥ 0,005, cận dưới > 0 |
| | làm giảm (harms) | d ≤ −0,005, cận trên < 0 |
| | không đáng kể (none) | còn lại |
| Đối chứng dương (positive control), từng shift | đạt | `at-adapt` ở N = 0 (seed 0/1) trừ source model ≥ 0,005 với cận dưới CI 95% > 0 |
| Kết luận cho từng ngân sách (N = 10, N = 100) | NOT REPLICATED | có shift bị bác |
| | NO ADVANTAGE | có shift có gain ≤ 0 (không có gì để phân tách) |
| | NOT DETERMINED | có shift thiếu, chưa xác định hoặc chưa kết luận |
| | NOT A TEST | cả ba shift đạt nhưng có shift "làm giảm" hoặc trượt đối chứng dương; không được tính là lần xác nhận thứ hai |
| | REPLICATED | cả ba shift đạt, không shift nào "làm giảm", mọi shift qua đối chứng dương |

Đối chứng dương cần thiết vì nếu phương pháp không adapt ở N = 0 thì một tỉ lệ cao chỉ cho thấy phương pháp không adapt, và phép thử không có nghĩa.

**Ràng buộc diễn đạt của luật G:**

- REPLICATED cho phép câu: "với cả hai phương pháp mean-teacher DAOD đã thử (ALDI++ và Adaptive Teacher), trong giao thức này, phần lớn lợi thế so với fine-tune ở N ảnh target có nhãn được chính nhánh đối chứng của phương pháp tái tạo lại".
- Không bao giờ viết: "nói chung"; "các phương pháp mean-teacher" mà thiếu "hai phương pháp đã thử"; "lặp lại độc lập"; bất kỳ đóng góp nào của bộ phân biệt miền nếu không có các run `at-noalign`; "dữ liệu không nhãn làm hại".
- Ngân sách và shift không bao giờ được gộp. Không có phát biểu nào về AT ở N ≥ 1.000.
- Nêu kèm kết quả: share > 0,5 tương đương d < replay − FT, nên ở N = 10 luật khó có thể thất bại (AT sẽ cần hơn +0,045 AP từ luồng không nhãn); **N = 100 mới là ngân sách có thông tin**. Tỉ lệ so với mô hình nguồn và hiệu replay_AT − replay_ALDI++ được in cạnh mọi tỉ lệ.
- Không chỉnh và không chạy lại gì sau khi chấm.

### 3.12. Hướng 1 (`alt-1`): thiết kế ba phân tích mô tả

Cả ba phân tích chỉ đọc kết quả đã chấm của ba plan đầu và annotation của tập train; chạy một lần với `--seed 0`. Script: `scripts/analyze_instances.py`, `scripts/analyze_seed_spread.py`, `scripts/analyze_retention.py`.

**(a) Instance có nhãn hay số ảnh.**

- *Quan sát:* một bước giữa hai bậc liền nhau của cùng seed lấy mẫu, cho một lớp: 69 bước (3 shift × 3 seed, 6–10 bước mỗi chuỗi) × 4 lớp = 276 quan sát; dạng log bỏ 1 quan sát có 0 instance (còn 275). Bước từ source model lên bậc đầu không đưa vào.
- *Biến:* biến phụ thuộc là ΔAP của lớp; biến giải thích là Δln(số instance của lớp trong subset) và Δln(số ảnh). Instance được đếm trên annotation train sau bước làm sạch nhãn của pipeline, trên đúng subset mỗi run đã huấn luyện.
- *Vấn đề nhận diện:* subset lồng nhau giữ mật độ gần như không đổi, nên trong kỳ vọng Δln(instance) ≈ Δln(ảnh). Trên dữ liệu hai biến chỉ tương quan 0,44 (VIF 1,2), nhưng phần lệch giữa chúng trùng với vị trí trên ladder; vấn đề là gây nhiễu, không phải đa cộng tuyến.
- *Phép đọc chính:* đặc tả `within`, hiệu ứng cố định cho từng ô shift × lớp × bước, nên chỉ còn khác biệt giữa các seed ở cùng một bước ảnh. Các đặc tả gộp (chỉ ảnh, chỉ instance, cả hai, cả hai kèm intercept theo lớp, và theo từng lớp) được báo kèm VIF và RMSE bỏ-một-shift, không có kết luận.
- *Luật đọc:* CI 95% của hệ số `within` nằm trên 0 thì thêm instance ở cùng bước ảnh đi kèm thêm AP; phủ 0 thì "không phát hiện tác động của instance ở cùng bước ảnh"; nằm dưới 0 thì giả thuyết mật độ không có chỗ dựa. CI từ 1.000 lần bootstrap (lấy lại ảnh test, rút lại seed theo cả chuỗi trong từng shift).

Mật độ instance mỗi ảnh trong train pool của bốn domain (sau làm sạch nhãn) nằm ở bảng của mục 6.4.1.

**(b) Độ phân tán giữa các seed theo N.**

- SD của reliable mAP giữa 3 seed lấy mẫu ở mỗi bậc (2 bậc tự do, khoảng chi-square), cũng tính theo đơn vị recovery so với ceiling 3 epoch.
- *Nhiễu huấn luyện:* 2 seed của run toàn pool 3 epoch huấn luyện trên cùng ảnh, nên độ phân tán của chúng chỉ là nhiễu huấn luyện (1 bậc tự do mỗi shift, 3 khi gộp). Nhiễu huấn luyện được giả định không phụ thuộc N; nó chỉ được đo ở toàn pool.
- *Độ dốc:* fit ln SD = a + b·ln N bằng bình phương tối thiểu có trọng số, theo từng shift và gộp với intercept theo shift. Vì subset được rút không hoàn lại từ pool M ảnh, độ dốc chính loại hệ số pool hữu hạn (M − N)/(M − 1) khỏi phương sai (`power_fpc`), sau đó chọn ngẫu nhiên cho đúng −1/2. Độ dốc có CI phủ −1/2 và nằm dưới 0 là phù hợp với việc lấy trung bình trên các ảnh rút ngẫu nhiên.
- *Floor:* mô hình phương sai s² = σ²_floor + c(1/N − 1/M), CI từ bootstrap tham số (1.000 lần). Floor "rõ ràng cao hơn nhiễu huấn luyện" khi cận dưới của σ_floor nằm trên cận trên của nhiễu huấn luyện gộp; chỉ khi đó floor mới được đọc là độ phân tán phụ thuộc subset còn lại ở N lớn.
- *Giới hạn:* các bậc của một seed lồng nhau nên SD của các bậc liền kề tương quan, trong khi khoảng của độ dốc và floor coi chúng độc lập (trên dữ liệu tổng hợp lồng nhau, độ phủ khoảng 89%, không phải 95%). SD trên các subset ngẫu nhiên không chặn được mức mà một subset được chọn có chủ đích có thể đạt.

**(c) Source retention như trục thứ hai.**

- *Source retention* = reliable mAP của model trên source test chia cho của source model trên source test (0,3422). Retention bằng 1 nghĩa là không mất gì.
- Mỗi (phương pháp, N) được đặt trên hai trục: trục target là recovery so với FT toàn pool 3 epoch (mốc của phép so sánh phương pháp, không phải ceiling 12 epoch); trục source là retention. Các điểm: FT trên ladder và toàn pool, FT toàn pool 12 epoch, `adapt` và `replay` của ALDI++, và hai nhánh cân bằng ở N = 1.000. Retention chưa được phân tích theo cách này cho AT.
- *Kết luận từng cặp* (so với FT ở cùng N, ghép theo seed chung và cùng lần lấy mẫu lại, theo CI 95% của hai hiệu số): nhánh **trội hơn** (dominates) khi cả hai CI nằm trên 0; **đánh đổi** (trade-off) khi hai hiệu số trái dấu và cả hai CI không chứa 0; còn lại là **không rõ thứ tự**. Mặt Pareto theo từng shift chỉ dùng ước lượng điểm và mang tính mô tả.
- Theo thiết kế, `adapt` và `replay` thấy một ảnh source có nhãn trong mỗi update còn FT thì không. Hai trục vì vậy đo sự đánh đổi của từng công thức như đã chạy, không phải của riêng adaptation.

**Ràng buộc diễn đạt cho hướng 1** (DECISIONS 2026-11-25 trên `alt-1`):

- Được nói: không phát hiện tác động của instance ở cùng bước ảnh. Không được nói ngưỡng tính theo ảnh là, hay không là, một artefact mật độ. Không được nói con số 0,46 "không phải do mật độ"; ceiling giải thích mức, không giải thích phần còn lại.
- Độ phân tán seed: được nói rằng giữa các subset ngẫu nhiên, không còn độ phân tán phụ thuộc subset nào rõ ràng cao hơn nhiễu huấn luyện ở N lớn. Luôn nêu kèm rằng SD trên subset ngẫu nhiên không chặn được mức active selection có thể đạt, và rằng nhiễu huấn luyện được giả định không phụ thuộc N. Độ dốc gộp không được đọc riêng.
- Retention: sự đánh đổi là của từng công thức như đã chạy. Lợi thế retention của `adapt` và `replay` là do ôn lại ảnh source (một ảnh source có nhãn mỗi update; replay giữ source ít nhất ngang adapt), không phải do adaptation.

### 3.13. Luật nào được ghi trước, luật nào đặt sau

Luật được cố định trước khi thấy dữ liệu mà nó phán xét cho kết luận xác nhận; luật đặt sau chỉ cho cách đọc mô tả.

| Luật | Thời điểm ghi | Tính chất |
|---|---|---|
| Schedule FT (S, E, LR); α và T của ALDI++ | trước pilot | ghi trước |
| Định nghĩa Δ, N×, N_eq; phân tách seed 0 | 2026-11-03, trước grid ALDI++ | ghi trước |
| Ceiling 12 epoch làm mẫu số bất kể kết quả; tiêu chí "cao hơn đáng kể"; luật đọc thí nghiệm cân bằng; luật nêu luận điểm chính | 2026-11-21, trước khi các run bổ sung được chấm, sau khi đã thấy grid gốc | mô tả; phần xác nhận độc lập là dữ liệu mới |
| Vùng fit log-tuyến tính; giới hạn phát hiện tương tác; tỉ lệ replay | 2026-11-21, sau khi đã thấy đường cong | mô tả |
| Recovery không xác định khi quá 5% lần bootstrap không xác định; hai ceiling đặt cạnh nhau | 2026-11-23, sau khi đã thấy kết quả bổ sung | mô tả |
| Kết luận retention (trội hơn, đánh đổi); đặc tả `within` là phép đọc chính; cách đọc độ dốc và floor | 2026-11-24 đến 25, trước khi chạy ba phân tích, sau khi đã biết kết quả từng bậc | mô tả |
| Phương pháp thứ hai: trọng số bộ phân biệt miền, phân loại pilot, luật G | 2026-11-28, trước mọi run AT, sau khi đã thấy mọi kết quả ALDI++ | ghi trước đối với AT; replay − FT đã biết trước |
| Điểm cắt bền vững khi tính N_eq | trong lúc phân tích grid ALDI++ | mô tả |

Các ngưỡng số dùng xuyên suốt: δ = 0,005 AP (lợi thế có ý nghĩa, "cao hơn đáng kể", gain tối thiểu để tỉ lệ xác định); mẫu số tối thiểu của recovery 0,01 AP; giới hạn 5% lần bootstrap không xác định; bootstrap 1.000 lần, seed 20261030; seed của split 20260916.


## 4. Kết quả nhánh main — RQ1 đến RQ4 (đường cong hiệu quả dữ liệu đích)

Phần này trình bày đường cong hiệu quả dữ liệu đích của fine-tune (FT): mức giảm zero-shot (RQ1), recovery theo ngân sách N (RQ2), các ngưỡng N_BE, N75, N90 (RQ3) và so sánh giữa các shift ở cùng cỡ pool (RQ4). Theo luật 2026-11-21 trong `.agent/DECISIONS.md`, các đường cong này là **bối cảnh** làm cho kết luận chính (nhánh đối chứng replay, RQ5) đo được; các ngưỡng là kết quả phụ, mang tính thực hành. Weather là lần lặp thứ ba của phép phân tách ở RQ5, không phải một phép đo ngưỡng thứ ba, và ở phần này weather luôn được báo kèm CI và mức thay đổi thô.

Nguồn số liệu: `docs/results/campaign/*.csv` và `summary.json` (bản sao byte-giống-byte của `runs/local/campaign/analysis_rev2/`), diễn giải theo `docs/results_local_rq1_rq4_vi.md`. Số trong các bảng dưới đây lấy thẳng từ CSV (thường 3–4 chữ số thập phân); ghi chú kết quả làm tròn cùng các số đó về 2–3 chữ số.

### 4.1. Thiết lập và cách đọc số

- **Một máy; mỗi plan đóng băng được chấm đúng một lần.** Toàn bộ chạy trên RTX 3060 12 GB. Plan đóng băng của campaign (`runs/local/campaign/final_plan.json`, schema 3) gồm 87 bộ dự đoán, 176 lượt chấm, được chấm đúng một lần. 12 run ceiling bổ sung (10 run E=12 và 2 run E=3 thêm seed thứ hai cho pool 1.738) nằm trong plan đóng băng 42 run của đợt bổ sung (revision), cũng chấm đúng một lần.
- **Detector, source model, schedule, seed, metric, định nghĩa Recovery và ngưỡng:** xem mục 3.4–3.7. Ba điểm cần nhớ khi đọc các bảng: (i) schedule cố định S = 500, E = 3 nên N ≤ 333 nhận 500 update và N ≥ 500 nhận 1,5·N update; (ii) mỗi bậc N có 3 seed lấy mẫu, mỗi ceiling có 2 seed; (iii) từ 2026-11-21, mAP_c là fine-tune toàn pool ở **E = 12**, run toàn pool E = 3 là bậc cao nhất của ladder, và mọi ngưỡng được báo theo **cả hai ceiling cạnh nhau, không chọn bên nào là tốt hơn**. Trung bình 10 lớp (`all`) chỉ là phân tích độ nhạy.
- **CI 95%:** bootstrap phân cấp của mục 3.8 (1.000 lần lấy mẫu lại ảnh test, seed 20261030, đồng thời lấy mẫu lại các seed lấy mẫu và các seed của ceiling). Độ phân tán giữa các seed lấy mẫu vì vậy đã nằm trong CI này; bảng SD theo seed thuộc phân tích mô tả của hướng 1 (mục 6.5) và không lặp lại ở đây.
- **Luật 5%** (đặt ngày 2026-11-23, sau khi đã thấy kết quả, nên chỉ mang tính mô tả): đường recovery nào có quá 5% lần bootstrap không xác định (mẫu số ≤ 0,01) thì recovery, dải CI, ngưỡng và fit của nó được ghi là "không xác định", kèm số lần.
- **Kiểm tra sanity:** theo ceiling E=3 toàn pool, không lần bootstrap nào cho recovery không xác định ở metric chính; theo ceiling E=12, weather có 339 trong 1.000 lần không xác định.

Gate zero-shot (mục 3.3) đo trên source val và train pool của target, cho gap 0,100 / 0,032 / 0,129 AP (lighting / weather / compound). Các con số của RQ1 bên dưới đo trên **test set** nên khác các số gate này.

### 4.2. RQ1 — Domain shift làm giảm bao nhiêu?

Drop = mAP của source model trên source test trừ mAP(0) trên test của shift. "Gap còn lại" = mAP source trừ ceiling. Ceiling là trung bình 2 seed.

| Shift | Lớp | Ảnh test | mAP source | mAP(0) | Drop (CI 95%) | Drop tương đối | Ceiling E=3 | Gap còn lại (E=3) | Ceiling E=12 | Gap còn lại (E=12) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lighting | reliable | 4.869 | 0,3422 | 0,2438 | +0,0984 (+0,0916; +0,1057) | +28,8% | 0,2960 | +0,0462 | 0,2989 | +0,0433 |
| lighting | pedestrian | 4.869 | 0,2853 | 0,2157 | +0,0697 (+0,0502; +0,0901) | +24,4% | 0,2527 | +0,0326 | 0,2473 | +0,0381 |
| lighting | car | 4.869 | 0,4747 | 0,3326 | +0,1421 (+0,1346; +0,1493) | +29,9% | 0,4015 | +0,0733 | 0,4055 | +0,0692 |
| lighting | traffic light | 4.869 | 0,2728 | 0,1321 | +0,1407 (+0,1290; +0,1524) | +51,6% | 0,1822 | +0,0906 | 0,1899 | +0,0829 |
| lighting | traffic sign | 4.869 | 0,3359 | 0,2948 | +0,0411 (+0,0311; +0,0514) | +12,2% | 0,3478 | −0,0119 | 0,3530 | −0,0171 |
| lighting | all (10 lớp) | 4.869 | 0,2666 | 0,1866 | +0,0801 (+0,0679; +0,0928) | +30,0% | 0,2412 | +0,0254 | 0,2383 | +0,0283 |
| weather | reliable | 933 | 0,3422 | 0,3201 | +0,0221 (+0,0121; +0,0321) | +6,5% | 0,3355 | +0,0067 | 0,3310 | +0,0112 |
| weather | pedestrian | 933 | 0,2853 | 0,2821 | +0,0032 (−0,0229; +0,0312) | +1,1% | 0,3038 | −0,0185 | 0,2976 | −0,0122 |
| weather | car | 933 | 0,4747 | 0,4651 | +0,0096 (−0,0023; +0,0213) | +2,0% | 0,4832 | −0,0085 | 0,4798 | −0,0050 |
| weather | traffic light | 933 | 0,2728 | 0,2232 | +0,0496 (+0,0317; +0,0681) | +18,2% | 0,2363 | +0,0365 | 0,2331 | +0,0398 |
| weather | traffic sign | 933 | 0,3359 | 0,3099 | +0,0260 (+0,0084; +0,0411) | +7,7% | 0,3188 | +0,0171 | 0,3135 | +0,0224 |
| weather | all (10 lớp) | 933 | 0,2666 | 0,2852 | −0,0186 (−0,0423; +0,0015) | −7,0% | 0,2983 | −0,0317 | 0,2894 | −0,0228 |
| compound | reliable | 756 | 0,3422 | 0,2194 | +0,1228 (+0,1119; +0,1334) | +35,9% | 0,2572 | +0,0850 | 0,2578 | +0,0844 |
| compound | pedestrian | 756 | 0,2853 | 0,1541 | +0,1313 (+0,1008; +0,1607) | +46,0% | 0,1718 | +0,1136 | 0,1705 | +0,1149 |
| compound | car | 756 | 0,4747 | 0,3136 | +0,1611 (+0,1483; +0,1751) | +33,9% | 0,3771 | +0,0977 | 0,3751 | +0,0996 |
| compound | traffic light | 756 | 0,2728 | 0,1176 | +0,1553 (+0,1408; +0,1702) | +56,9% | 0,1497 | +0,1232 | 0,1528 | +0,1200 |
| compound | traffic sign | 756 | 0,3359 | 0,2923 | +0,0436 (+0,0256; +0,0625) | +13,0% | 0,3304 | +0,0055 | 0,3326 | +0,0033 |
| compound | all (10 lớp) | 756 | 0,2666 | 0,1864 | +0,0803 (+0,0454; +0,1032) | +30,1% | 0,2253 | +0,0413 | 0,2163 | +0,0504 |

- Trên metric chính, compound làm source model mất nhiều nhất (0,123 AP, 35,9%), lighting ít hơn một chút (0,098 AP, 28,8%), weather mất ít (0,022 AP, CI 0,012–0,032; 6,5%).
- Không ceiling nào khép được gap về source: gap còn lại theo ceiling E=3 là 0,046 / 0,007 / 0,085 (lighting / weather / compound), theo ceiling E=12 là 0,043 / 0,011 / 0,084.
- Ở weather, drop của pedestrian và car có CI chứa 0; drop của trung bình 10 lớp là âm (CI chứa 0). Đây là lý do weather luôn phải đọc kèm CI.

**Tương tác của shift kép** (`summary.json`, khóa `interaction`):

| Đại lượng | Giá trị |
|---|---|
| Ước lượng điểm drop(compound) − drop(lighting) − drop(weather) | +0,0023 AP |
| CI 95% | (−0,0118; +0,0158) |
| SE (độ lệch chuẩn bootstrap) | 0,0072 |
| Nửa độ rộng CI | 0,0138 AP = 62,6% drop của weather |
| Tương tác nhỏ nhất phát hiện được với power 80% | 0,0201 AP = 91,0% drop của weather |
| Tương tác lớn nhất (trị tuyệt đối) còn tương thích với CI | 0,0158 AP = 71,7% drop của weather |

Ước lượng điểm gần 0 nhưng phép kiểm yếu. Kết luận được phép viết là: **dữ liệu này không phát hiện được tương tác nhỏ hơn khoảng 0,014–0,020 AP.** Đây không phải bằng chứng rằng shift kép cộng tính.

### 4.3. Mẫu số của recovery (độ nhạy của recovery với ceiling − zero-shot)

Mẫu số là ceiling − zero-shot. Nếu nó không vượt 0,01 AP thì recovery không xác định. Cột cuối đếm số lần bootstrap mà mẫu số ≤ 0,01.

Metric chính, cả bốn phân tích:

| Shift | Lớp | Ceiling | mAP(0) | Ceiling (mAP) | Mẫu số (CI 95%) | So với ngưỡng 0,01 | Xác định? | Số lần bootstrap ≤ 0,01 |
|---|---|---|---:|---:|---:|---:|---|---:|
| lighting | reliable | toàn pool, E=3 | 0,2438 | 0,2960 | 0,0523 (0,0504; 0,0544) | 5,23 lần | có | 0/1.000 |
| lighting | reliable | toàn pool, E=12 | 0,2438 | 0,2989 | 0,0551 (0,0528; 0,0575) | 5,51 lần | có | 0/1.000 |
| lighting | reliable | pool 1.738, E=3 | 0,2438 | 0,2777 | 0,0339 (0,0315; 0,0362) | 3,39 lần | có | 0/1.000 |
| lighting | reliable | pool 1.738, E=12 | 0,2438 | 0,2756 | 0,0318 (0,0293; 0,0346) | 3,18 lần | có | 0/1.000 |
| weather | reliable | toàn pool, E=3 | 0,3201 | 0,3355 | 0,0154 (0,0125; 0,0183) | 1,54 lần | có | 0/1.000 |
| weather | reliable | toàn pool, E=12 | 0,3201 | 0,3310 | 0,0109 (0,0074; 0,0141) | 1,09 lần | có | 330/1.000 |
| weather | reliable | pool 1.738, E=3 | 0,3201 | 0,3344 | 0,0143 (0,0112; 0,0171) | 1,43 lần | có | 1/1.000 |
| weather | reliable | pool 1.738, E=12 | 0,3201 | 0,3300 | 0,0099 (0,0063; 0,0130) | 0,99 lần | **không** | 565/1.000 |
| compound | reliable | toàn pool, E=3 | 0,2194 | 0,2572 | 0,0378 (0,0340; 0,0424) | 3,78 lần | có | 0/1.000 |
| compound | reliable | toàn pool, E=12 | 0,2194 | 0,2578 | 0,0384 (0,0343; 0,0434) | 3,84 lần | có | 0/1.000 |
| compound | reliable | pool 1.738, E=3 | 0,2194 | 0,2572 | 0,0378 (0,0340; 0,0424) | 3,78 lần | có | 0/1.000 |
| compound | reliable | pool 1.738, E=12 | 0,2194 | 0,2578 | 0,0384 (0,0343; 0,0434) | 3,84 lần | có | 0/1.000 |

Theo từng lớp và trung bình 10 lớp, toàn pool:

| Shift | Lớp | Ceiling | mAP(0) | Ceiling (mAP) | Mẫu số (CI 95%) | So với ngưỡng 0,01 | Xác định? | Số lần bootstrap ≤ 0,01 |
|---|---|---|---:|---:|---:|---:|---|---:|
| lighting | pedestrian | toàn pool, E=3 | 0,2157 | 0,2527 | 0,0371 (0,0312; 0,0436) | 3,71 lần | có | 0/1.000 |
| lighting | pedestrian | toàn pool, E=12 | 0,2157 | 0,2473 | 0,0316 (0,0254; 0,0393) | 3,16 lần | có | 0/1.000 |
| lighting | car | toàn pool, E=3 | 0,3326 | 0,4015 | 0,0689 (0,0667; 0,0712) | 6,89 lần | có | 0/1.000 |
| lighting | car | toàn pool, E=12 | 0,3326 | 0,4055 | 0,0729 (0,0706; 0,0752) | 7,29 lần | có | 0/1.000 |
| lighting | traffic light | toàn pool, E=3 | 0,1321 | 0,1822 | 0,0501 (0,0465; 0,0537) | 5,01 lần | có | 0/1.000 |
| lighting | traffic light | toàn pool, E=12 | 0,1321 | 0,1899 | 0,0578 (0,0530; 0,0615) | 5,78 lần | có | 0/1.000 |
| lighting | traffic sign | toàn pool, E=3 | 0,2948 | 0,3478 | 0,0530 (0,0496; 0,0562) | 5,30 lần | có | 0/1.000 |
| lighting | traffic sign | toàn pool, E=12 | 0,2948 | 0,3530 | 0,0583 (0,0543; 0,0619) | 5,83 lần | có | 0/1.000 |
| lighting | all (10 lớp) | toàn pool, E=3 | 0,1866 | 0,2412 | 0,0546 (0,0492; 0,0610) | 5,46 lần | có | 0/1.000 |
| lighting | all (10 lớp) | toàn pool, E=12 | 0,1866 | 0,2383 | 0,0517 (0,0458; 0,0591) | 5,17 lần | có | 0/1.000 |
| weather | pedestrian | toàn pool, E=3 | 0,2821 | 0,3038 | 0,0217 (0,0135; 0,0302) | 2,17 lần | có | 4/1.000 |
| weather | pedestrian | toàn pool, E=12 | 0,2821 | 0,2976 | 0,0155 (0,0056; 0,0252) | 1,55 lần | có | 147/1.000 |
| weather | car | toàn pool, E=3 | 0,4651 | 0,4832 | 0,0181 (0,0143; 0,0224) | 1,81 lần | có | 0/1.000 |
| weather | car | toàn pool, E=12 | 0,4651 | 0,4798 | 0,0146 (0,0113; 0,0187) | 1,46 lần | có | 3/1.000 |
| weather | traffic light | toàn pool, E=3 | 0,2232 | 0,2363 | 0,0131 (0,0080; 0,0178) | 1,31 lần | có | 115/1.000 |
| weather | traffic light | toàn pool, E=12 | 0,2232 | 0,2331 | 0,0099 (0,0045; 0,0151) | 0,99 lần | **không** | 585/1.000 |
| weather | traffic sign | toàn pool, E=3 | 0,3099 | 0,3188 | 0,0089 (0,0036; 0,0134) | 0,89 lần | **không** | 713/1.000 |
| weather | traffic sign | toàn pool, E=12 | 0,3099 | 0,3135 | 0,0036 (−0,0020; 0,0085) | 0,36 lần | **không** | 997/1.000 |
| weather | all (10 lớp) | toàn pool, E=3 | 0,2852 | 0,2983 | 0,0131 (0,0044; 0,0240) | 1,31 lần | có | 223/1.000 |
| weather | all (10 lớp) | toàn pool, E=12 | 0,2852 | 0,2894 | 0,0042 (−0,0054; 0,0160) | 0,42 lần | **không** | 844/1.000 |
| compound | pedestrian | toàn pool, E=3 | 0,1541 | 0,1718 | 0,0177 (0,0052; 0,0305) | 1,77 lần | có | 116/1.000 |
| compound | pedestrian | toàn pool, E=12 | 0,1541 | 0,1705 | 0,0164 (0,0040; 0,0306) | 1,64 lần | có | 135/1.000 |
| compound | car | toàn pool, E=3 | 0,3136 | 0,3771 | 0,0634 (0,0583; 0,0685) | 6,34 lần | có | 0/1.000 |
| compound | car | toàn pool, E=12 | 0,3136 | 0,3751 | 0,0615 (0,0553; 0,0663) | 6,15 lần | có | 0/1.000 |
| compound | traffic light | toàn pool, E=3 | 0,1176 | 0,1497 | 0,0321 (0,0260; 0,0395) | 3,21 lần | có | 0/1.000 |
| compound | traffic light | toàn pool, E=12 | 0,1176 | 0,1528 | 0,0353 (0,0286; 0,0431) | 3,53 lần | có | 0/1.000 |
| compound | traffic sign | toàn pool, E=3 | 0,2923 | 0,3304 | 0,0381 (0,0314; 0,0456) | 3,81 lần | có | 0/1.000 |
| compound | traffic sign | toàn pool, E=12 | 0,2923 | 0,3326 | 0,0403 (0,0334; 0,0488) | 4,03 lần | có | 0/1.000 |
| compound | all (10 lớp) | toàn pool, E=3 | 0,1864 | 0,2253 | 0,0390 (0,0263; 0,0537) | 3,90 lần | có | 0/1.000 |
| compound | all (10 lớp) | toàn pool, E=12 | 0,1864 | 0,2163 | 0,0299 (0,0196; 0,0433) | 2,99 lần | có | 0/1.000 |

- Lighting và compound cách ngưỡng xa (5,2 và 3,8 lần theo E=3; 5,5 và 3,8 lần theo E=12).
- **Ô weather gần như rỗng:** mẫu số 0,0154 AP (1,5 lần ngưỡng) theo ceiling E=3 và 0,0109 AP (1,09 lần) theo ceiling E=12; ở pool 1.738 theo E=12 nó là 0,0099, dưới ngưỡng. Con số 0,016 AP (1,6 lần) trong nhận xét của giảng viên lấy từ số đã làm tròn (0,336 − 0,320).
- Weather theo lớp, ceiling E=3: pedestrian 0,022 (2,2 lần), car 0,018 (1,8 lần), traffic light 0,013 (1,3 lần; 115 trong 1.000 lần bootstrap rơi dưới ngưỡng), traffic sign 0,009 (0,9 lần, không xác định; 713 trong 1.000).
- Compound pedestrian có mẫu số 0,018 (1,8 lần) với CI chạm 0,005, nên đường recovery của lớp này cũng không trích dẫn được (mục 4.8).
- Hai bộ đếm khác nhau một chút: bảng mẫu số dùng một lần lấy lại seed riêng, còn đường recovery đếm trên bootstrap của chính nó (weather E=12: 330 so với 339; weather traffic light E=3: 115 so với 105; compound pedestrian E=3: 116 so với 120). Luật 5% áp dụng trên số đếm của đường recovery.

### 4.4. RQ2 — mAP và recovery theo ngân sách N

Mỗi điểm là trung bình các seed. Cột E=12 dùng cùng các run ladder (E=3), chỉ đổi ceiling; khi đó bậc toàn pool E=3 là một phép đo, không còn bằng 1 theo định nghĩa.

**Lighting** (zero-shot 0,2438; ceiling E=3 0,2960; ceiling E=12 0,2989; pool 18.015):

| N | Số seed | reliable mAP (trung bình seed) | Recovery theo ceiling E=3 (CI 95%) | Recovery theo ceiling E=12 (CI 95%) |
|---|---:|---:|---:|---:|
| 10 | 3 | 0,1826 | −1,171 (−1,228; −1,103) | −1,109 (−1,175; −1,043) |
| 25 | 3 | 0,2032 | −0,777 (−0,828; −0,719) | −0,736 (−0,789; −0,682) |
| 50 | 3 | 0,2248 | −0,363 (−0,432; −0,293) | −0,344 (−0,408; −0,282) |
| 100 | 3 | 0,2444 | 0,012 (−0,027; 0,053) | 0,011 (−0,022; 0,051) |
| 250 | 3 | 0,2609 | 0,327 (0,282; 0,364) | 0,310 (0,268; 0,344) |
| 500 | 3 | 0,2666 | 0,436 (0,405; 0,461) | 0,414 (0,384; 0,440) |
| 1.000 | 3 | 0,2726 | 0,552 (0,525; 0,571) | 0,523 (0,497; 0,548) |
| 2.000 | 3 | 0,2783 | 0,660 (0,633; 0,686) | 0,625 (0,595; 0,655) |
| 5.000 | 3 | 0,2858 | 0,804 (0,779; 0,825) | 0,762 (0,733; 0,790) |
| 10.000 | 3 | 0,2914 | 0,911 (0,895; 0,928) | 0,863 (0,842; 0,891) |
| 18.015 (toàn pool, E=3) | 2 | 0,2960 | 1 (theo định nghĩa) | 0,948 (0,926; 0,974) |

**Compound** (zero-shot 0,2194; ceiling E=3 0,2572; ceiling E=12 0,2578; pool 1.738):

| N | Số seed | reliable mAP (trung bình seed) | Recovery theo ceiling E=3 (CI 95%) | Recovery theo ceiling E=12 (CI 95%) |
|---|---:|---:|---:|---:|
| 10 | 3 | 0,1690 | −1,332 (−1,588; −1,072) | −1,313 (−1,574; −1,046) |
| 25 | 3 | 0,1853 | −0,901 (−1,108; −0,710) | −0,888 (−1,096; −0,685) |
| 50 | 3 | 0,2057 | −0,361 (−0,493; −0,223) | −0,356 (−0,489; −0,232) |
| 100 | 3 | 0,2229 | 0,092 (−0,012; 0,202) | 0,091 (−0,012; 0,204) |
| 250 | 3 | 0,2391 | 0,521 (0,462; 0,584) | 0,514 (0,442; 0,589) |
| 500 | 3 | 0,2443 | 0,658 (0,605; 0,713) | 0,649 (0,582; 0,719) |
| 1.000 | 3 | 0,2522 | 0,866 (0,820; 0,913) | 0,854 (0,776; 0,918) |
| 1.738 (toàn pool, E=3) | 2 | 0,2572 | 1 (theo định nghĩa) | 0,986 (0,907; 1,054) |

**Weather** (zero-shot 0,3201; ceiling E=3 0,3355; ceiling E=12 0,3310; pool 1.985). Recovery theo ceiling E=12 không được trích dẫn theo luật 5%:

| N | Số seed | reliable mAP (trung bình seed) | Recovery theo ceiling E=3 (CI 95%) | Recovery theo ceiling E=12 (CI 95%) |
|---|---:|---:|---:|---:|
| 10 | 3 | 0,2659 | −3,513 (−4,665; −2,708) | không xác định (339/1.000) |
| 25 | 3 | 0,2852 | −2,260 (−3,121; −1,604) | không xác định (339/1.000) |
| 50 | 3 | 0,2986 | −1,393 (−2,005; −0,961) | không xác định (339/1.000) |
| 100 | 3 | 0,3136 | −0,422 (−0,848; −0,104) | không xác định (339/1.000) |
| 250 | 3 | 0,3236 | 0,224 (0,048; 0,352) | không xác định (339/1.000) |
| 500 | 3 | 0,3279 | 0,504 (0,391; 0,603) | không xác định (339/1.000) |
| 1.000 | 3 | 0,3319 | 0,765 (0,662; 0,856) | không xác định (339/1.000) |
| 1.985 (toàn pool, E=3) | 2 | 0,3355 | 1 (theo định nghĩa) | không xác định (339/1.000) |

**Weather theo AP thô** (so với zero-shot 0,3201; CI chỉ có ở ba bậc được tính trong phân tích RQ5):

| N | reliable mAP | So với zero-shot (CI 95%) |
|---:|---:|---:|
| 10 | 0,2659 | −0,0542 (−0,0641; −0,0443) |
| 25 | 0,2852 | −0,0349 |
| 50 | 0,2986 | −0,0215 |
| 100 | 0,3136 | −0,0065 (−0,0118; −0,0017) |
| 250 | 0,3236 | +0,0035 |
| 500 | 0,3279 | +0,0078 |
| 1.000 | 0,3319 | +0,0118 (+0,0088; +0,0142) |
| toàn pool, E=3 | 0,3355 | +0,0154 |
| toàn pool, E=12 | 0,3310 | +0,0109 |

Ở weather, bậc N = 1.000 đã ngang ceiling E=12, và bậc toàn pool E=3 cao hơn ceiling E=12 0,0045 AP.

**Đọc đường cong:**

- **Với N nhỏ, fine-tune làm model tệ hơn zero-shot.** Recovery âm ở N ≤ 50 ở cả ba shift, và ở N = 100 với weather. Ở N = 100, lighting (0,012; CI chứa 0) và compound (0,092; CI chứa 0) chỉ hòa vốn sát nút.
- Nguyên nhân là schedule cố định: 10 ảnh nhận 500 update, tức khoảng 100 epoch. Pilot đã báo trước điều này (N = 10 trên lighting val thấp hơn N0 0,050–0,063 AP).
- Từ N = 250 trở lên recovery dương ở cả ba shift với cận dưới CI trên 0 (theo ceiling E=3; với lighting và compound cũng vậy theo ceiling E=12).
- Đường cong vì vậy đo "dữ liệu cộng với lượng huấn luyện tương ứng", không phải riêng dữ liệu.

### 4.5. Ceiling E=3, ceiling E=12 và ceiling matched-pool

Giảng viên nêu khả năng ceiling 3 epoch chưa được huấn luyện đủ. Ceiling được chạy lại với 12 epoch (bằng số epoch của source model), 2 seed, cho toàn pool của ba shift và cho pool 1.738 của lighting và weather (pool của compound vốn là 1.738). Luật ghi **trước khi chấm**: ceiling E=12 thay ceiling E=3 làm mẫu số bất kể kết quả; "cao hơn đáng kể" nghĩa là chênh lệch ghép cặp ≥ 0,005 AP với cận dưới CI trên 0; cả hai bảng ngưỡng đều công bố. Tiêu chí đối xứng "thấp hơn" (thấp hơn ít nhất 0,005 với cận trên CI dưới 0) chỉ mang tính mô tả.

| Shift | Lớp | Pool | Ceiling E=3 | Ceiling E=12 | Chênh lệch ghép cặp E12 − E3 (CI 95%) | Kết luận theo luật δ = 0,005 |
|---|---|---|---:|---:|---:|---|
| lighting | reliable | toàn pool (18.015) | 0,2960 | 0,2989 | +0,0029 (+0,0014; +0,0041) | không |
| lighting | reliable | pool (1.738) | 0,2777 | 0,2756 | −0,0021 (−0,0031; −0,0007) | không |
| lighting | pedestrian | toàn pool (18.015) | 0,2527 | 0,2473 | −0,0055 (−0,0096; −0,0006) | thấp hơn (mô tả) |
| lighting | pedestrian | pool (1.738) | 0,2383 | 0,2347 | −0,0036 (−0,0075; +0,0007) | không |
| lighting | car | toàn pool (18.015) | 0,4015 | 0,4055 | +0,0040 (+0,0027; +0,0056) | không |
| lighting | car | pool (1.738) | 0,3802 | 0,3760 | −0,0042 (−0,0052; −0,0027) | không |
| lighting | traffic light | toàn pool (18.015) | 0,1822 | 0,1899 | +0,0077 (+0,0048; +0,0096) | cao hơn đáng kể |
| lighting | traffic light | pool (1.738) | 0,1625 | 0,1658 | +0,0033 (+0,0014; +0,0058) | không |
| lighting | traffic sign | toàn pool (18.015) | 0,3478 | 0,3530 | +0,0053 (+0,0034; +0,0069) | cao hơn đáng kể |
| lighting | traffic sign | pool (1.738) | 0,3298 | 0,3260 | −0,0038 (−0,0070; −0,0007) | không |
| lighting | all (10 lớp) | toàn pool (18.015) | 0,2412 | 0,2383 | −0,0029 (−0,0072; +0,0017) | không |
| lighting | all (10 lớp) | pool (1.738) | 0,2153 | 0,2077 | −0,0075 (−0,0113; −0,0033) | thấp hơn (mô tả) |
| weather | reliable | toàn pool (1.985) | 0,3355 | 0,3310 | −0,0045 (−0,0067; −0,0025) | không |
| weather | reliable | pool (1.738) | 0,3344 | 0,3300 | −0,0044 (−0,0067; −0,0022) | không |
| weather | pedestrian | toàn pool (1.985) | 0,3038 | 0,2976 | −0,0062 (−0,0119; −0,0009) | thấp hơn (mô tả) |
| weather | pedestrian | pool (1.738) | 0,3030 | 0,2959 | −0,0071 (−0,0132; −0,0015) | thấp hơn (mô tả) |
| weather | car | toàn pool (1.985) | 0,4832 | 0,4798 | −0,0035 (−0,0058; −0,0014) | không |
| weather | car | pool (1.738) | 0,4826 | 0,4793 | −0,0033 (−0,0059; −0,0009) | không |
| weather | traffic light | toàn pool (1.985) | 0,2363 | 0,2331 | −0,0033 (−0,0070; +0,0006) | không |
| weather | traffic light | pool (1.738) | 0,2349 | 0,2344 | −0,0005 (−0,0053; +0,0037) | không |
| weather | traffic sign | toàn pool (1.985) | 0,3188 | 0,3135 | −0,0053 (−0,0101; −0,0004) | thấp hơn (mô tả) |
| weather | traffic sign | pool (1.738) | 0,3172 | 0,3105 | −0,0067 (−0,0103; −0,0033) | thấp hơn (mô tả) |
| weather | all (10 lớp) | toàn pool (1.985) | 0,2983 | 0,2894 | −0,0089 (−0,0161; −0,0023) | thấp hơn (mô tả) |
| weather | all (10 lớp) | pool (1.738) | 0,2972 | 0,2886 | −0,0086 (−0,0143; −0,0025) | thấp hơn (mô tả) |
| compound | reliable | toàn pool (1.738) | 0,2572 | 0,2578 | +0,0005 (−0,0021; +0,0037) | không |
| compound | pedestrian | toàn pool (1.738) | 0,1718 | 0,1705 | −0,0013 (−0,0095; +0,0091) | không |
| compound | car | toàn pool (1.738) | 0,3771 | 0,3751 | −0,0019 (−0,0052; +0,0004) | không |
| compound | traffic light | toàn pool (1.738) | 0,1497 | 0,1528 | +0,0031 (−0,0012; +0,0072) | không |
| compound | traffic sign | toàn pool (1.738) | 0,3304 | 0,3326 | +0,0022 (−0,0023; +0,0070) | không |
| compound | all (10 lớp) | toàn pool (1.738) | 0,2253 | 0,2163 | −0,0091 (−0,0170; +0,0005) | không |

- **Không ceiling nào cao hơn đáng kể trên metric chính.** Lighting toàn pool: +0,0029 (+0,0014; +0,0041), có ý nghĩa thống kê nhưng dưới mức 0,005. Compound: +0,0005 (CI chứa 0).
- **Ở các pool nhỏ, 12 epoch không giúp gì hoặc làm thấp đi:** weather −0,0045 (toàn pool) và −0,0044 (pool 1.738); lighting pool 1.738 −0,0021. Đều dưới mức 0,005. Điều này phù hợp với việc 12 epoch bắt đầu overfit ở cỡ pool này, nhưng chưa được kiểm chứng, và compound (cũng 1.738 ảnh) không giảm.
- **Theo lớp,** hai ô cao hơn đáng kể: traffic light (+0,0077) và traffic sign (+0,0053) của lighting toàn pool. Chiều ngược lại (mô tả) có năm ô trên bốn lớp reliable: pedestrian của lighting toàn pool (−0,0055), pedestrian của weather (−0,0062; −0,0071) và traffic sign của weather (−0,0053; −0,0067). Trung bình 10 lớp cũng thấp hơn ở weather (cả hai pool) và ở pool 1.738 của lighting.
- Ceiling E=12 của lighting là 108.096 update × 2 ảnh ≈ 216.000 lượt ảnh, so với khoảng 54.000 của ceiling E=3 và 118.000 của source model.
- **Kết luận cho nhận xét về ceiling:** ceiling E=3 không bị undertrain đáng kể: 12 epoch chỉ thêm 0,003 AP ở pool lớn nhất và không thêm gì ở các pool nhỏ. Hai ceiling vẫn được trình bày cạnh nhau; không bên nào được chọn là tốt hơn sau khi thấy kết quả.
- **Phạm vi của phép kiểm này:** ceiling E=12 của lighting (khoảng 216.000 lượt ảnh) vẫn ngắn hơn nhiều so với schedule 1× chuẩn. Phép kiểm chỉ loại trừ undertrain trong khoảng 3 đến 12 epoch ở LR đã chốt; nó không loại trừ mọi khả năng.

### 4.6. RQ3 — Ngưỡng N_BE, N75, N90 theo hai ceiling

Ngưỡng tính theo kiểu bền vững: bậc N nhỏ nhất mà từ đó trở lên recovery luôn đạt mức yêu cầu (0 / 0,75 / 0,90). Dải CI lấy từ dải CI 95% của đường recovery. Khoảng ladder (a; b] là bậc cuối chưa đạt và bậc đầu đạt. N95 đã bị bỏ. Ngưỡng nào chỉ đạt ở chính bậc ceiling được ghi "không xác định trong pool", vì bậc đó bằng 1 theo định nghĩa.

| Shift | Ceiling | N_BE | N75 | N90 |
|---|---|---|---|---|
| lighting | toàn pool, E=3 | 100 (dải CI 100–250; khoảng ladder (50; 100]) | 5.000 (dải CI 5.000; khoảng ladder (2.000; 5.000]) | 10.000 (dải CI 10.000–18.015; khoảng ladder (5.000; 10.000]) |
| lighting | toàn pool, E=12 | 100 (dải CI 100–250; khoảng ladder (50; 100]) | 5.000 (dải CI 5.000–10.000; khoảng ladder (2.000; 5.000]) | 18.015 (dải CI 18.015; khoảng ladder (10.000; 18.015]) |
| lighting | pool 1.738, E=3 | 100 (dải CI 100–250; khoảng ladder (50; 100]) | 1.000 (dải CI 1.000; khoảng ladder (500; 1.000]) | không xác định trong pool (> 1.000) |
| lighting | pool 1.738, E=12 | 100 (dải CI 100–250; khoảng ladder (50; 100]) | 1.000 (dải CI 500–1.000; khoảng ladder (500; 1.000]) | 1.000 (dải CI 1.000–1.738; khoảng ladder (500; 1.000]) |
| weather | toàn pool, E=3 | 250 (dải CI 250; khoảng ladder (100; 250]) | 1.000 (dải CI 1.000–1.985; khoảng ladder (500; 1.000]) | không xác định trong pool (> 1.000) |
| weather | toàn pool, E=12 | không xác định | không xác định | không xác định |
| weather | pool 1.738, E=3 | 250 (dải CI 250; khoảng ladder (100; 250]) | 1.000 (dải CI 1.000–1.738; khoảng ladder (500; 1.000]) | không xác định trong pool (> 1.000) |
| weather | pool 1.738, E=12 | không xác định | không xác định | không xác định |
| compound | toàn pool, E=3 | 100 (dải CI 100–250; khoảng ladder (50; 100]) | 1.000 (dải CI 1.000; khoảng ladder (500; 1.000]) | không xác định trong pool (> 1.000) |
| compound | toàn pool, E=12 | 100 (dải CI 100–250; khoảng ladder (50; 100]) | 1.000 (dải CI 1.000; khoảng ladder (500; 1.000]) | 1.738 (dải CI 1.000–1.738; khoảng ladder (1.000; 1.738]) |
| compound | pool 1.738, E=3 | 100 (dải CI 100–250; khoảng ladder (50; 100]) | 1.000 (dải CI 1.000; khoảng ladder (500; 1.000]) | không xác định trong pool (> 1.000) |
| compound | pool 1.738, E=12 | 100 (dải CI 100–250; khoảng ladder (50; 100]) | 1.000 (dải CI 1.000; khoảng ladder (500; 1.000]) | 1.738 (dải CI 1.000–1.738; khoảng ladder (1.000; 1.738]) |

Tóm tắt toàn pool, hai ceiling cạnh nhau:

| Shift | Ngưỡng | Theo ceiling E=3 | Theo ceiling E=12 |
|---|---|---|---|
| lighting | N_BE | 100 | 100 |
|  | N75 | 5.000 | 5.000 |
|  | N90 | 10.000 | toàn pool (18.015) |
| weather | N_BE | 250 | không xác định |
|  | N75 | 1.000 | không xác định |
|  | N90 | không xác định trong pool (> 1.000) | không xác định |
| compound | N_BE | 100 | 100 |
|  | N75 | 1.000 | 1.000 |
|  | N90 | không xác định trong pool (> 1.000) | toàn pool (1.738) |

- **Lighting:** N_BE = 100 ở cả hai ceiling, nhưng recovery tại N = 100 là 0,012 với CI chứa 0, tức hòa vốn sát nút chứ không phải lợi ích rõ ràng. N75 giữ bậc 5.000; theo E=12 nó sát nút (recovery 0,762; CI 0,733–0,790), nên dải CI là 5.000–10.000. N90 dời từ 10.000 lên toàn pool, vì recovery tại N = 10.000 giảm từ 0,911 (0,895; 0,928) xuống 0,863 (0,842; 0,891). Ngay theo E=3, cận dưới CI tại N = 10.000 là 0,895, dưới mức 0,90, nên dải CI của N90 kéo tới toàn pool.
- **Compound:** N_BE và N75 không đổi. N90 theo E=3 không xác định trong pool (bậc đo lớn nhất N = 1.000 đạt 0,866; cận trên CI 0,913). Theo E=12, bậc toàn pool E=3 là một phép đo và đạt 0,986 (0,907; 1,054), nên N90 = 1.738 (dải CI 1.000–1.738).
- **Weather theo E=3:** N_BE = 250; N75 = 1.000 với recovery 0,765 vừa qua 0,75 và cận dưới CI 0,662, nên dải CI kéo tới toàn pool; N90 không xác định trong pool.
- **Weather theo E=12: không xác định** (339 trong 1.000 lần bootstrap không xác định; mẫu số 0,0109 AP). Weather được đọc bằng AP thô ở mục 4.4.
- Ngưỡng theo E=3 là cận dưới; theo E=12 là cận trên ở những bậc lớn mà chính bậc đó có thể chưa được huấn luyện đủ, vì các bậc ladder vẫn chỉ huấn luyện 3 epoch.
- Mỗi ngưỡng là của **một schedule cụ thể** (S = 500, E = 3), không phải của riêng dữ liệu.

### 4.7. Fit log-tuyến tính và kiểm tra ngoài mẫu

Fit Recovery = α + β·ln N (bình phương tối thiểu) thay cho fit lũy thừa của bản trước; fit lũy thừa có R² cao chủ yếu nhờ các điểm âm ở N nhỏ và cho ngưỡng lạc quan (lighting N75 = 2.530, trong khi bậc N = 2.000 mới đạt recovery 0,66). Luật chọn vùng fit được viết **sau khi đã thấy đường cong**, nên fit chỉ mang tính mô tả và chỉ dùng để nội suy giữa các bậc.

- **Vùng fit:** từ bậc đầu tiên có cận dưới CI 95% lớn hơn 0 (và giữ như vậy ở mọi bậc lớn hơn) tới bậc lớn nhất dưới ceiling. Cả ba shift bắt đầu từ N = 250.
- **Cần ít nhất 4 bậc.** Theo ceiling E=3 chỉ lighting đủ (6 bậc); weather và compound chỉ có 3 bậc (250, 500, 1.000) nên không fit. Theo ceiling E=12, bậc toàn pool E=3 thuộc vùng fit nên compound có đủ 4 bậc.
- Ngưỡng từ fit chỉ được báo khi là nội suy trong vùng fit và nằm trong khoảng ladder tương ứng; cận CI bị chặn được viết "> bậc lớn nhất của vùng".
- Fit của weather theo ceiling E=12 không được trích dẫn (luật 5%).

| Shift | Ceiling | Vùng fit theo | Vùng fit | α | β | R² | RMSE | N75 từ fit (CI 95%) | N90 từ fit (CI 95%) | Recovery dự đoán tại bậc ceiling |
|---|---|---|---|---:|---:|---:|---:|---|---|---:|
| lighting | toàn pool, E=3 | luật CI (chính) | 250–10.000, 6 bậc | −0,5470 | 0,1585 | 0,9999 | 0,0021 | 3.570 (3.250–3.960); 1.000/1.000 lần bootstrap xác định | 9.200 (8.280–> 10.000); 891/1.000 lần bootstrap xác định | 1,007 |
| lighting | toàn pool, E=3 | từ N_BE điểm (độ nhạy) | 100–10.000, 7 bậc | −0,7438 | 0,1834 | 0,9727 | 0,0466 | 3.450 (3.180–3.780); 1.000/1.000 lần bootstrap xác định | 7.820 (7.180–8.720); 1.000/1.000 lần bootstrap xác định | 1,053 |
| lighting | toàn pool, E=12 | luật CI (chính) | 250–18.015, 7 bậc | −0,5125 | 0,1494 | 0,9999 | 0,0026 | 4.690 (4.070–5.340); 1.000/1.000 lần bootstrap xác định | 12.800 (10.870–14.970); 1.000/1.000 lần bootstrap xác định | 0,951 |
| lighting | toàn pool, E=12 | từ N_BE điểm (độ nhạy) | 100–18.015, 8 bậc | −0,6716 | 0,1683 | 0,9775 | 0,0435 | 4.650 (4.100–5.220); 1.000/1.000 lần bootstrap xác định | 11.330 (9.760–13.010); 1.000/1.000 lần bootstrap xác định | 0,978 |
| compound | toàn pool, E=12 | luật CI (chính) | 250–1.738, 4 bậc | −0,8721 | 0,2487 | 0,9937 | 0,0144 | 680 (530–880); 1.000/1.000 lần bootstrap xác định | 1.240 (980–1.630); 985/1.000 lần bootstrap xác định | 0,983 |
| compound | toàn pool, E=12 | từ N_BE điểm (độ nhạy) | 100–1.738, 5 bậc | −1,2471 | 0,3038 | 0,9752 | 0,0489 | 720 (590–880); 1.000/1.000 lần bootstrap xác định | 1.170 (960–1.500); 998/1.000 lần bootstrap xác định | 1,020 |
| lighting | pool 1.738, E=12 | luật CI (chính) | 250–1.738, 4 bậc | −0,9717 | 0,2724 | 0,9995 | 0,0045 | 560 (440–690); 1.000/1.000 lần bootstrap xác định | 960 (760–1.260); 1.000/1.000 lần bootstrap xác định | 1,060 |

- **Lighting:** N75 nằm trong khoảng 3.570–4.690 ảnh và N90 trong khoảng 9.200–12.800 ảnh, tùy ceiling. Theo E=3, chỉ 891 trong 1.000 lần bootstrap cho N90 nằm trong vùng fit, nên cận trên chỉ viết được là "> 10.000".
- **Compound, E=12:** N75 khoảng 680 (530–880), N90 khoảng 1.240 (980–1.630).
- Dòng lighting pool 1.738 theo E=12 chỉ có trong `fits.csv`; ghi chú kết quả không diễn giải dòng này.
- **R² cao không phải bằng chứng mạnh ở đây:** vùng fit chỉ có 4–7 điểm gần như thẳng hàng theo ln N. Vì vậy mới cần kiểm tra ngoài mẫu bên dưới.
- **Độ nhạy với cách chọn vùng:** nếu vùng fit bắt đầu từ N_BE điểm (N = 100), R² giảm còn 0,973–0,977 và RMSE tăng lên 0,044–0,049. Bậc N = 100 chưa thuộc vùng log-tuyến tính.

**Kiểm tra ngoài mẫu** (fit trên ba bậc thấp nhất của vùng, dự đoán các bậc còn lại):

| Shift | Ceiling | Bậc dùng để fit | Bậc dự đoán | Đo được | Dự đoán | Sai số |
|---|---|---|---:|---:|---:|---:|
| compound | toàn pool, E=12 | 250, 500, 1.000 | 1.738 | 0,986 | 0,978 | −0,008 |
| compound | pool 1.738, E=12 | 250, 500, 1.000 | 1.738 | 0,986 | 0,978 | −0,008 |
| lighting | toàn pool, E=3 | 250, 500, 1.000 | 2.000 | 0,660 | 0,663 | +0,003 |
| lighting | toàn pool, E=3 | 250, 500, 1.000 | 5.000 | 0,804 | 0,812 | +0,008 |
| lighting | toàn pool, E=3 | 250, 500, 1.000 | 10.000 | 0,911 | 0,924 | +0,013 |
| lighting | toàn pool, E=3 | 250, 500, 1.000 | 18.015 (bậc ceiling) | 1,000 | 1,020 | +0,020 |
| lighting | toàn pool, E=12 | 250, 500, 1.000 | 2.000 | 0,625 | 0,628 | +0,003 |
| lighting | toàn pool, E=12 | 250, 500, 1.000 | 5.000 | 0,762 | 0,769 | +0,008 |
| lighting | toàn pool, E=12 | 250, 500, 1.000 | 10.000 | 0,863 | 0,876 | +0,013 |
| lighting | toàn pool, E=12 | 250, 500, 1.000 | 18.015 | 0,948 | 0,966 | +0,019 |
| lighting | pool 1.738, E=12 | 250, 500, 1.000 | 1.738 | 1,065 | 1,051 | −0,014 |

- Fit trên ba bậc 250, 500, 1.000 dự đoán cao hơn các bậc lớn của lighting: +0,003; +0,008; +0,013 và +0,020 tại bậc ceiling (E=3); +0,003; +0,008; +0,013; +0,019 theo E=12. Sai số tăng dần theo N. Câu "dự đoán đúng tới ba chữ số" của plan cũ đã bị rút lại.
- **Đường cong lighting chưa bão hòa theo dữ liệu:** fit trên cả vùng dự đoán 1,007 tại toàn pool (theo định nghĩa là 1), tức thêm dữ liệu vẫn làm recovery tăng theo cùng độ dốc. Phần còn thiếu do schedule thì nhỏ: so với ceiling E=12, điểm toàn pool E=3 đã đạt recovery 0,948 (0,926; 0,974).

Để so sánh, cùng phép kiểm với vùng bắt đầu từ N = 100 (fit trên 100, 250, 500; lighting, ceiling E=3) cho sai số lớn hơn nhiều:

| Bậc dự đoán | Đo được | Dự đoán | Sai số |
|---|---:|---:|---:|
| 1.000 | 0,552 | 0,650 | +0,098 |
| 2.000 | 0,660 | 0,835 | +0,175 |
| 5.000 | 0,804 | 1,081 | +0,277 |
| 10.000 | 0,911 | 1,266 | +0,355 |
| 18.015 (bậc ceiling) | 1,000 | 1,424 | +0,424 |

### 4.8. Recovery theo từng lớp

Recovery theo lớp được báo với mục đích tách việc học lại prior của lớp khỏi việc học đặc trưng thị giác mới; như kết quả dưới đây cho thấy, thứ tự giữa các lớp phụ thuộc vào ceiling nên tự nó chưa đủ để tách hai điều này. Ô "không xác định (k/1.000)" là ô có quá 5% lần bootstrap không xác định. Cột `all` là trung bình 10 lớp (độ nhạy).

**Lighting, theo ceiling E=3** (recovery, CI 95%):

| N | pedestrian | car | traffic light | traffic sign | all (10 lớp) |
|---|---:|---:|---:|---:|---:|
| 10 | −1,69 (−2,26; −1,15) | −0,94 (−1,01; −0,88) | −1,01 (−1,30; −0,71) | −1,25 (−1,40; −1,13) | −1,00 (−1,18; −0,82) |
| 25 | −1,35 (−1,75; −0,94) | −0,61 (−0,65; −0,57) | −0,65 (−0,78; −0,53) | −0,71 (−0,84; −0,59) | −0,69 (−0,90; −0,48) |
| 50 | −0,85 (−1,34; −0,36) | −0,22 (−0,25; −0,18) | −0,27 (−0,35; −0,19) | −0,30 (−0,40; −0,21) | −0,39 (−0,50; −0,27) |
| 100 | −0,31 (−0,60; 0,01) | 0,10 (0,07; 0,15) | 0,06 (−0,02; 0,17) | 0,07 (−0,03; 0,17) | −0,14 (−0,28; −0,02) |
| 250 | 0,16 (−0,13; 0,41) | 0,39 (0,36; 0,41) | 0,33 (0,29; 0,37) | 0,37 (0,30; 0,41) | 0,23 (0,15; 0,30) |
| 500 | 0,32 (0,20; 0,43) | 0,48 (0,46; 0,50) | 0,43 (0,38; 0,46) | 0,47 (0,42; 0,49) | 0,36 (0,29; 0,42) |
| 1.000 | 0,46 (0,35; 0,56) | 0,60 (0,58; 0,62) | 0,51 (0,46; 0,55) | 0,58 (0,54; 0,62) | 0,46 (0,38; 0,53) |
| 2.000 | 0,62 (0,51; 0,74) | 0,70 (0,67; 0,73) | 0,64 (0,60; 0,68) | 0,65 (0,61; 0,68) | 0,55 (0,48; 0,62) |
| 5.000 | 0,75 (0,66; 0,84) | 0,83 (0,82; 0,85) | 0,79 (0,76; 0,82) | 0,81 (0,77; 0,85) | 0,74 (0,68; 0,79) |
| 10.000 | 0,87 (0,79; 0,97) | 0,94 (0,92; 0,96) | 0,90 (0,87; 0,93) | 0,91 (0,89; 0,94) | 0,87 (0,82; 0,91) |
| 18.015 | 1 | 1 | 1 | 1 | 1 |

**Lighting, theo ceiling E=12:**

| N | pedestrian | car | traffic light | traffic sign | all (10 lớp) |
|---|---:|---:|---:|---:|---:|
| 10 | −1,99 (−2,73; −1,36) | −0,89 (−0,95; −0,83) | −0,88 (−1,14; −0,64) | −1,14 (−1,27; −1,03) | −1,05 (−1,27; −0,86) |
| 25 | −1,59 (−2,14; −1,07) | −0,58 (−0,61; −0,54) | −0,57 (−0,68; −0,47) | −0,64 (−0,77; −0,54) | −0,73 (−0,96; −0,51) |
| 50 | −1,00 (−1,61; −0,41) | −0,21 (−0,24; −0,18) | −0,23 (−0,32; −0,16) | −0,27 (−0,37; −0,19) | −0,41 (−0,53; −0,28) |
| 100 | −0,36 (−0,72; 0,01) | 0,10 (0,06; 0,14) | 0,06 (−0,02; 0,13) | 0,07 (−0,03; 0,15) | −0,14 (−0,28; −0,02) |
| 250 | 0,19 (−0,14; 0,47) | 0,36 (0,34; 0,39) | 0,29 (0,25; 0,32) | 0,33 (0,27; 0,38) | 0,24 (0,16; 0,32) |
| 500 | 0,38 (0,23; 0,53) | 0,46 (0,44; 0,47) | 0,37 (0,33; 0,41) | 0,42 (0,39; 0,46) | 0,38 (0,31; 0,45) |
| 1.000 | 0,54 (0,40; 0,69) | 0,57 (0,55; 0,59) | 0,44 (0,41; 0,48) | 0,53 (0,49; 0,57) | 0,48 (0,40; 0,57) |
| 2.000 | 0,72 (0,57; 0,90) | 0,66 (0,63; 0,69) | 0,56 (0,52; 0,60) | 0,59 (0,56; 0,63) | 0,58 (0,50; 0,67) |
| 5.000 | 0,88 (0,73; 1,05) | 0,79 (0,77; 0,80) | 0,69 (0,65; 0,73) | 0,74 (0,69; 0,78) | 0,78 (0,70; 0,86) |
| 10.000 | 1,02 (0,88; 1,19) | 0,89 (0,87; 0,91) | 0,78 (0,75; 0,83) | 0,83 (0,80; 0,87) | 0,91 (0,84; 0,99) |
| 18.015 | 1,17 (1,03; 1,34) | 0,94 (0,93; 0,96) | 0,87 (0,84; 0,91) | 0,91 (0,88; 0,95) | 1,06 (0,98; 1,14) |

**Compound, theo ceiling E=3:**

| N | pedestrian | car | traffic light | traffic sign | all (10 lớp) |
|---|---:|---:|---:|---:|---:|
| 10 | không xác định (120/1.000) | −0,74 (−0,86; −0,62) | −1,36 (−1,74; −0,99) | −1,23 (−1,62; −0,89) | −1,28 (−2,14; −0,86) |
| 25 | không xác định (120/1.000) | −0,33 (−0,43; −0,23) | −0,85 (−1,14; −0,58) | −0,81 (−1,11; −0,55) | −0,94 (−1,72; −0,55) |
| 50 | không xác định (120/1.000) | −0,04 (−0,14; 0,04) | −0,25 (−0,49; −0,02) | −0,29 (−0,47; −0,11) | −0,53 (−1,06; −0,22) |
| 100 | không xác định (120/1.000) | 0,32 (0,25; 0,37) | 0,11 (−0,16; 0,35) | 0,17 (0,03; 0,32) | 0,05 (−0,31; 0,28) |
| 250 | không xác định (120/1.000) | 0,61 (0,57; 0,65) | 0,52 (0,43; 0,63) | 0,60 (0,48; 0,70) | 0,47 (0,25; 0,66) |
| 500 | không xác định (120/1.000) | 0,74 (0,71; 0,78) | 0,68 (0,59; 0,79) | 0,67 (0,58; 0,76) | 0,61 (0,37; 0,79) |
| 1.000 | không xác định (120/1.000) | 0,88 (0,84; 0,92) | 0,88 (0,77; 0,97) | 0,82 (0,74; 0,91) | 0,85 (0,66; 1,07) |
| 1.738 | không xác định (120/1.000) | 1 | 1 | 1 | 1 |

**Compound, theo ceiling E=12:**

| N | pedestrian | car | traffic light | traffic sign | all (10 lớp) |
|---|---:|---:|---:|---:|---:|
| 10 | không xác định (130/1.000) | −0,77 (−0,90; −0,64) | −1,24 (−1,60; −0,90) | −1,16 (−1,56; −0,81) | −1,67 (−2,96; −1,03) |
| 25 | không xác định (130/1.000) | −0,34 (−0,45; −0,24) | −0,77 (−1,02; −0,53) | −0,77 (−1,04; −0,51) | −1,23 (−2,37; −0,69) |
| 50 | không xác định (130/1.000) | −0,04 (−0,14; 0,04) | −0,22 (−0,45; 0,00) | −0,27 (−0,46; −0,11) | −0,70 (−1,51; −0,29) |
| 100 | không xác định (130/1.000) | 0,33 (0,27; 0,39) | 0,10 (−0,16; 0,32) | 0,16 (0,03; 0,29) | 0,06 (−0,44; 0,34) |
| 250 | không xác định (130/1.000) | 0,63 (0,58; 0,68) | 0,48 (0,38; 0,60) | 0,56 (0,45; 0,68) | 0,61 (0,28; 0,90) |
| 500 | không xác định (130/1.000) | 0,77 (0,72; 0,83) | 0,62 (0,51; 0,76) | 0,63 (0,52; 0,74) | 0,80 (0,45; 1,11) |
| 1.000 | không xác định (130/1.000) | 0,91 (0,86; 0,97) | 0,81 (0,68; 0,93) | 0,77 (0,67; 0,90) | 1,11 (0,77; 1,50) |
| 1.738 | không xác định (130/1.000) | 1,03 (0,99; 1,10) | 0,91 (0,81; 1,04) | 0,95 (0,84; 1,06) | 1,30 (0,96; 1,71) |

**Weather, theo ceiling E=3** (theo ceiling E=12 không trích dẫn):

| N | pedestrian | car | traffic light | traffic sign | all (10 lớp) |
|---|---:|---:|---:|---:|---:|
| 10 | −2,93 (−4,93; −1,78) | −2,59 (−3,42; −1,94) | không xác định (105/1.000) | không xác định (mẫu số ≤ 0,01) | không xác định (208/1.000) |
| 25 | −1,78 (−3,29; −0,93) | −1,55 (−2,20; −0,96) | không xác định (105/1.000) | không xác định (mẫu số ≤ 0,01) | không xác định (208/1.000) |
| 50 | −0,94 (−1,98; −0,39) | −1,02 (−1,49; −0,56) | không xác định (105/1.000) | không xác định (mẫu số ≤ 0,01) | không xác định (208/1.000) |
| 100 | −0,31 (−1,04; 0,14) | −0,13 (−0,45; 0,15) | không xác định (105/1.000) | không xác định (mẫu số ≤ 0,01) | không xác định (208/1.000) |
| 250 | 0,29 (−0,03; 0,52) | 0,40 (0,25; 0,53) | không xác định (105/1.000) | không xác định (mẫu số ≤ 0,01) | không xác định (208/1.000) |
| 500 | 0,61 (0,38; 0,87) | 0,70 (0,57; 0,82) | không xác định (105/1.000) | không xác định (mẫu số ≤ 0,01) | không xác định (208/1.000) |
| 1.000 | 0,82 (0,62; 1,03) | 0,82 (0,70; 0,93) | không xác định (105/1.000) | không xác định (mẫu số ≤ 0,01) | không xác định (208/1.000) |
| 1.985 | 1 | 1 | không xác định (105/1.000) | không xác định (mẫu số ≤ 0,01) | không xác định (208/1.000) |

Tóm tắt tại N = 1.000 theo ceiling E=3, như ghi chú kết quả:

| Shift | pedestrian | car | traffic light | traffic sign |
|---|---:|---:|---:|---:|
| lighting | 0,46 | 0,60 | 0,51 | 0,58 |
| weather | 0,82 | 0,82 | không xác định (105/1.000) | không xác định |
| compound | không xác định (120/1.000) | 0,88 | 0,88 | 0,82 |

- Ở lighting, theo ceiling E=3 pedestrian hồi phục chậm nhất (0,46 tại N = 1.000). Theo ceiling E=12 thì traffic light chậm nhất (0,44) và pedestrian đạt 0,54 (0,40; 0,69), vì 12 epoch nâng ceiling của traffic light và hạ ceiling của pedestrian. **Thứ tự giữa các lớp phụ thuộc vào ceiling.**
- Ở compound và weather tại N = 1.000, các lớp còn trích dẫn được đi gần nhau.
- Weather traffic sign không xác định: ceiling chỉ hơn zero-shot 0,0089 AP.
- Ở lighting tại N = 100, chỉ car có recovery với CI nằm trên 0 (0,10; CI 0,07–0,15); ba lớp còn lại có CI chứa 0.

**AP thô theo lớp** (trung bình seed; dùng khi recovery không trích dẫn được).

Lighting:

| N | reliable | pedestrian | car | traffic light | traffic sign | all (10 lớp) |
|---|---:|---:|---:|---:|---:|---:|
| 0 (zero-shot) | 0,2438 | 0,2157 | 0,3326 | 0,1321 | 0,2948 | 0,1866 |
| 10 | 0,1826 | 0,1529 | 0,2677 | 0,0814 | 0,2285 | 0,1320 |
| 25 | 0,2032 | 0,1656 | 0,2905 | 0,0995 | 0,2573 | 0,1489 |
| 50 | 0,2248 | 0,1841 | 0,3175 | 0,1188 | 0,2788 | 0,1653 |
| 100 | 0,2444 | 0,2041 | 0,3396 | 0,1354 | 0,2986 | 0,1791 |
| 250 | 0,2609 | 0,2215 | 0,3591 | 0,1487 | 0,3142 | 0,1989 |
| 500 | 0,2666 | 0,2276 | 0,3658 | 0,1534 | 0,3195 | 0,2062 |
| 1.000 | 0,2726 | 0,2327 | 0,3742 | 0,1578 | 0,3258 | 0,2116 |
| 2.000 | 0,2783 | 0,2385 | 0,3807 | 0,1644 | 0,3294 | 0,2164 |
| 5.000 | 0,2858 | 0,2435 | 0,3900 | 0,1718 | 0,3379 | 0,2268 |
| 10.000 | 0,2914 | 0,2478 | 0,3974 | 0,1771 | 0,3432 | 0,2339 |
| 18.015 (toàn pool, E=3) | 0,2960 | 0,2527 | 0,4015 | 0,1822 | 0,3478 | 0,2412 |
| toàn pool, E=12 | 0,2989 | 0,2473 | 0,4055 | 0,1899 | 0,3530 | 0,2383 |

Compound:

| N | reliable | pedestrian | car | traffic light | traffic sign | all (10 lớp) |
|---|---:|---:|---:|---:|---:|---:|
| 0 (zero-shot) | 0,2194 | 0,1541 | 0,3136 | 0,1176 | 0,2923 | 0,1864 |
| 10 | 0,1690 | 0,0900 | 0,2666 | 0,0740 | 0,2455 | 0,1366 |
| 25 | 0,1853 | 0,0965 | 0,2930 | 0,0904 | 0,2614 | 0,1496 |
| 50 | 0,2057 | 0,1209 | 0,3110 | 0,1096 | 0,2813 | 0,1655 |
| 100 | 0,2229 | 0,1380 | 0,3337 | 0,1211 | 0,2987 | 0,1883 |
| 250 | 0,2391 | 0,1546 | 0,3524 | 0,1344 | 0,3150 | 0,2046 |
| 500 | 0,2443 | 0,1594 | 0,3608 | 0,1394 | 0,3177 | 0,2103 |
| 1.000 | 0,2522 | 0,1694 | 0,3697 | 0,1460 | 0,3235 | 0,2196 |
| 1.738 (toàn pool, E=3) | 0,2572 | 0,1718 | 0,3771 | 0,1497 | 0,3304 | 0,2253 |
| toàn pool, E=12 | 0,2578 | 0,1705 | 0,3751 | 0,1528 | 0,3326 | 0,2163 |

Weather (CSV không có AP theo bậc của traffic sign, vì đường recovery của lớp này không xác định):

| N | reliable | pedestrian | car | traffic light | traffic sign | all (10 lớp) |
|---|---:|---:|---:|---:|---:|---:|
| 0 (zero-shot) | 0,3201 | 0,2821 | 0,4651 | 0,2232 | 0,3099 | 0,2852 |
| 10 | 0,2659 | 0,2186 | 0,4183 | 0,1761 | không có trong CSV | 0,2180 |
| 25 | 0,2852 | 0,2436 | 0,4372 | 0,1937 | không có trong CSV | 0,2409 |
| 50 | 0,2986 | 0,2618 | 0,4468 | 0,2055 | không có trong CSV | 0,2540 |
| 100 | 0,3136 | 0,2754 | 0,4627 | 0,2203 | không có trong CSV | 0,2701 |
| 250 | 0,3236 | 0,2885 | 0,4724 | 0,2272 | không có trong CSV | 0,2784 |
| 500 | 0,3279 | 0,2954 | 0,4779 | 0,2282 | không có trong CSV | 0,2826 |
| 1.000 | 0,3319 | 0,3000 | 0,4799 | 0,2335 | không có trong CSV | 0,2937 |
| 1.985 (toàn pool, E=3) | 0,3355 | 0,3038 | 0,4832 | 0,2363 | 0,3188 | 0,2983 |
| toàn pool, E=12 | 0,3310 | 0,2976 | 0,4798 | 0,2331 | 0,3135 | 0,2894 |

### 4.9. RQ4 — So sánh giữa các shift ở cùng cỡ pool (1.738 ảnh)

Các kết luận so sánh shift của RQ4 dựa trên ceiling matched-pool ở 1.738 ảnh. Ceiling E=3 ở pool 1.738 có 2 seed cho mỗi shift (seed thứ hai của lighting và weather thuộc đợt revision). Các bậc ladder là cùng các run như ở mục 4.4.

| Shift | Ceiling pool 1.738 | mAP ceiling | Mẫu số (CI 95%) | So với ngưỡng 0,01 |
|---|---|---:|---:|---:|
| lighting | E=3 | 0,2777 | 0,0339 (0,0315; 0,0362) | 3,39 lần |
| lighting | E=12 | 0,2756 | 0,0318 (0,0293; 0,0346) | 3,18 lần |
| weather | E=3 | 0,3344 | 0,0143 (0,0112; 0,0171) | 1,43 lần |
| weather | E=12 | 0,3300 | 0,0099 (0,0063; 0,0130) | 0,99 lần |
| compound | E=3 | 0,2572 | 0,0378 (0,0340; 0,0424) | 3,78 lần |
| compound | E=12 | 0,2578 | 0,0384 (0,0343; 0,0434) | 3,84 lần |

Recovery theo ceiling E=3 của pool 1.738 (CI 95%):

| N | lighting | weather | compound |
|---|---:|---:|---:|
| 10 | −1,804 (−1,964; −1,671) | −3,782 (−5,068; −2,883) | −1,332 (−1,588; −1,072) |
| 25 | −1,197 (−1,312; −1,092) | −2,433 (−3,497; −1,702) | −0,901 (−1,108; −0,710) |
| 50 | −0,559 (−0,670; −0,450) | −1,500 (−2,173; −1,024) | −0,361 (−0,493; −0,223) |
| 100 | 0,019 (−0,044; 0,080) | −0,454 (−0,941; −0,110) | 0,092 (−0,012; 0,202) |
| 250 | 0,504 (0,442; 0,568) | 0,241 (0,050; 0,383) | 0,521 (0,462; 0,584) |
| 500 | 0,673 (0,625; 0,719) | 0,543 (0,420; 0,648) | 0,658 (0,605; 0,713) |
| 1.000 | 0,850 (0,805; 0,904) | 0,824 (0,709; 0,920) | 0,866 (0,820; 0,913) |
| 1.738 (toàn pool 1.738, E=3) | 1 (theo định nghĩa) | 1 (theo định nghĩa) | 1 (theo định nghĩa) |

Recovery theo ceiling E=12 của pool 1.738:

| N | lighting | compound | weather |
|---|---:|---:|---:|
| 10 | −1,921 (−2,120; −1,751) | −1,313 (−1,574; −1,046) | không xác định (mẫu số 0,0099 ≤ 0,01) |
| 25 | −1,275 (−1,412; −1,144) | −0,888 (−1,096; −0,685) | không xác định (mẫu số 0,0099 ≤ 0,01) |
| 50 | −0,596 (−0,726; −0,482) | −0,356 (−0,489; −0,232) | không xác định (mẫu số 0,0099 ≤ 0,01) |
| 100 | 0,020 (−0,044; 0,089) | 0,091 (−0,012; 0,204) | không xác định (mẫu số 0,0099 ≤ 0,01) |
| 250 | 0,536 (0,468; 0,612) | 0,514 (0,442; 0,589) | không xác định (mẫu số 0,0099 ≤ 0,01) |
| 500 | 0,716 (0,655; 0,777) | 0,649 (0,582; 0,719) | không xác định (mẫu số 0,0099 ≤ 0,01) |
| 1.000 | 0,906 (0,840; 0,974) | 0,854 (0,776; 0,918) | không xác định (mẫu số 0,0099 ≤ 0,01) |
| 1.738 (run E=3 trên pool 1.738) | 1,065 (0,976; 1,168) | 0,986 (0,907; 1,054) | không xác định (mẫu số 0,0099 ≤ 0,01) |

Ngưỡng ở pool 1.738 nằm trong bảng ngưỡng của mục 4.6 (các dòng "pool 1.738").

- **Theo ceiling E=3:** lighting và compound hồi phục gần như cùng tốc độ (N = 500: 0,67 và 0,66; N = 1.000: 0,85 và 0,87). Weather chậm hơn ở N = 500 (0,54; CI 0,42–0,65) nhưng bắt kịp ở N = 1.000 (0,82; CI 0,71–0,92). Cả ba shift có N75 = 1.000 (weather: dải CI 1.000–1.738) và N90 không xác định trong pool (> 1.000).
- **Kết luận RQ4 (theo ceiling E=3):** khác biệt giữa các shift ở RQ3 chủ yếu đến từ **độ lớn ceiling và cỡ pool**, không phải tốc độ học.
- **Theo ceiling E=12:** lighting có N75 = N90 = 1.000 (dải CI: N75 500–1.000, N90 1.000–1.738; recovery tại N = 1.000 là 0,91, CI 0,84–0,97); compound có N75 = 1.000 và N90 = 1.738; weather không xác định (mẫu số 0,0099 AP). Run E=3 ở pool 1.738 của lighting đạt recovery 1,07 (0,98; 1,17), tức ngang hoặc hơn ceiling E=12.
- Ở pool 1.738 theo ceiling E=3, vùng dương chỉ có 3 bậc nên không shift nào đủ điều kiện fit.

### 4.10. Quên source (forgetting)

Thay đổi reliable mAP trên source test so với source model (0,3422), trung bình các seed có trong `forgetting.csv` và `forgetting_e12.csv`:

| N | lighting | weather | compound |
|---|---:|---:|---:|
| 10 | −0,0551 (3 seed) | −0,0579 (3 seed) | −0,0547 (3 seed) |
| 25 | −0,0521 (3 seed) | −0,0395 (3 seed) | −0,0499 (3 seed) |
| 50 | −0,0355 (3 seed) | −0,0293 (3 seed) | −0,0339 (3 seed) |
| 100 | −0,0192 (3 seed) | −0,0176 (3 seed) | −0,0216 (3 seed) |
| 250 | −0,0106 (3 seed) | −0,0104 (3 seed) | −0,0138 (3 seed) |
| 500 | −0,0114 (3 seed) | −0,0077 (3 seed) | −0,0142 (3 seed) |
| 1.000 | −0,0123 (3 seed) | −0,0061 (3 seed) | −0,0157 (3 seed) |
| 2.000 | −0,0156 (3 seed) |  |  |
| 5.000 | −0,0195 (3 seed) |  |  |
| 10.000 | −0,0227 (3 seed) |  |  |
| pool 1.738, E=3 | −0,0144 (2 seed) | −0,0053 (2 seed) | −0,0182 (2 seed) |
| toàn pool, E=3 | −0,0260 (2 seed) | −0,0054 (2 seed) | −0,0182 (2 seed) |
| pool 1.738, E=12 | −0,0307 (2 seed) | −0,0151 (2 seed) | −0,0324 (2 seed) |
| toàn pool, E=12 | −0,0429 (2 seed) | −0,0147 (2 seed) | −0,0324 (2 seed) |

- Fine-tune làm mất độ chính xác trên source ở mọi ngân sách, nặng nhất ở N = 10 (−0,055 / −0,058 / −0,055).
- Ở lighting và compound mức quên nhẹ nhất ở N = 250 (−0,011 và −0,014) rồi tăng lại khi N lớn vì số update tăng (toàn pool E=3: −0,026 và −0,018). Ở weather nó giảm dần tới toàn pool (−0,005).
- **Quên nặng hơn ở 12 epoch:** −0,043 / −0,015 / −0,032 (lighting / weather / compound, toàn pool) so với −0,026 / −0,005 / −0,018 của ceiling E=3.

### 4.11. Đối chứng khởi tạo COCO

Fine-tune ở N = 100 và N = 1.000 từ trọng số COCO thay vì source model (`controls.csv`, reliable mAP):

| Shift | N | COCO-init | Source-init (trung bình seed) | Zero-shot |
|---|---:|---:|---:|---:|
| lighting | 100 | 0,1715 | 0,2444 | 0,2438 |
| lighting | 1.000 | 0,2199 | 0,2726 | 0,2438 |
| weather | 100 | 0,2091 | 0,3136 | 0,3201 |
| weather | 1.000 | 0,2673 | 0,3319 | 0,3201 |
| compound | 100 | 0,1489 | 0,2229 | 0,2194 |
| compound | 1.000 | 0,1983 | 0,2522 | 0,2194 |

Pretrain trên source chiếm phần lớn hiệu năng: với 1.000 ảnh target, COCO-init vẫn thấp hơn zero-shot ở cả ba shift. Mọi ngân sách trong nghiên cứu này vì vậy là ngân sách **đặt trên một source model**; chúng không cho biết một detector không có source model cần bao nhiêu ảnh target.

### 4.12. Tóm tắt và giới hạn của phần RQ1–RQ4

- Shift làm giảm reliable mAP 0,098 AP (lighting), 0,123 AP (compound) và 0,022 AP (weather, CI 0,012–0,032). Tương tác của shift kép không phát hiện được dưới khoảng 0,014–0,020 AP.
- Fine-tune với schedule cố định tệ hơn zero-shot ở N ≤ 50 và hòa vốn quanh N = 100–250. Ceiling 12 epoch không làm đổi bức tranh này.
- Đạt 75% recovery cần khoảng 5.000 ảnh (lighting) và 1.000 ảnh (compound), theo cả hai ceiling. N90 của lighting là 10.000 (E=3) hoặc toàn pool 18.015 (E=12); của compound là không xác định trong pool (E=3) hoặc 1.738 (E=12).
- Weather: theo ceiling E=3 có N_BE = 250 và N75 = 1.000 (dải CI tới toàn pool); theo ceiling E=12 là không xác định. Mức tăng thô lớn nhất so với zero-shot chỉ +0,0154 AP (toàn pool, E=3).
- Ở cùng cỡ pool 1.738 và theo ceiling E=3, ba shift hồi phục với tốc độ gần nhau.

Giới hạn cần nêu cùng các con số trên:

1. E = 3 được chọn với biên 0,0001 AP. Với E = 2, mọi bậc N ≥ 500 sẽ nhận số update ít hơn một phần ba.
2. Schedule cố định gây recovery âm ở N nhỏ, và số update tăng theo N khi N ≥ 500.
3. Ceiling là ceiling của schedule; các bậc ladder chỉ huấn luyện 3 epoch.
4. Fit log-tuyến tính chỉ mang tính mô tả; luật 5% và cách trình bày hai ceiling cạnh nhau được đặt sau khi đã thấy kết quả.
5. Phép kiểm tương tác ở RQ1 yếu (chỉ phát hiện được từ khoảng 63–91% hiệu ứng weather).
6. Một detector, một schedule, nhãn BDD100K bản 2018. Ceiling E=12 vẫn ngắn hơn nhiều so với schedule 1× chuẩn. Ảnh gần trùng lặp và phụ thuộc địa lý giữa các split chưa được kiểm tra; các hash chỉ loại trừ trùng lặp chính xác.


## 5. Kết quả nhánh main — RQ5: phân tách lợi ích của domain adaptation (ALDI++)

Mục này trình bày kết quả của RQ5 trên nhánh `main` với phương pháp ALDI++ (Kay et al., *Align and Distill*, CVPR 2024). Nguồn: `docs/results_rq5_vi.md`, các bảng `docs/results/rq5/rq5_*.csv` và `summary.json` (bản sao của `runs/local/rq5/analysis_rev2/`), `docs/overleaf/sections/03_main_results.tex` và các luật trong `.agent/DECISIONS.md`. Mọi con số là reliable mAP50:95 (trung bình trên pedestrian, car, traffic light, traffic sign) trên final test, trừ khi ghi khác. Các bảng dưới đây ghi 4 chữ số thập phân lấy trực tiếp từ CSV; phần lời dùng cách làm tròn 3 chữ số của ghi chú kết quả.

### 5.1. Câu hỏi và vị trí của kết quả

**Câu hỏi gốc (luật 2026-11-03):** một phương pháp domain adaptation thật sự có giúp tiết kiệm nhãn target so với fine-tune thường (FT) không, và nếu có thì tới N bao nhiêu FT đuổi kịp?

**Cách đặt lại sau nhận xét của giảng viên (2026-11-21):** kết quả chính của RQ5 là phép phân tách bằng nhánh đối chứng `replay`, không phải vị trí crossover. Luận điểm: ở ngân sách nhãn nhỏ (hai mức được thử là N = 10 và N = 100), phần lớn lợi thế của ALDI++ **so với fine-tune** không phải là adaptation. Luận điểm này nối với luận điểm của ALDI rằng mức lợi thế được báo cáo của DAOD phụ thuộc vào lựa chọn triển khai và cách dựng baseline. Các đường cong hiệu quả dữ liệu (RQ1–RQ4) là bối cảnh để đo luận điểm; weather là lần lặp lại thứ ba của phép phân tách, không phải phép đo ngưỡng thứ ba.

**Tính chất của các luật.** Luật phân tích gốc (Δ, N×, N_eq, attribution) được ghi ngày 2026-11-03, trước mọi kết quả. Luật về tỉ lệ replay và luận điểm chính được ghi ngày 2026-11-21 và hai phần bổ sung, trước khi các run bổ sung được chấm nhưng **sau** khi đã thấy kết quả của grid gốc, kể cả tỉ lệ ở seed 0 (0,82–0,95 ở N = 10 và 0,78–0,86 ở N = 100). Vì vậy các luật này mang tính mô tả, không phải kiểm định xác nhận; dữ liệu mới so với luật chỉ là seed 1 và 2 của nhánh replay và các run cân bằng.

### 5.2. Grid, lần chấm và thiết lập các nhánh

- **Grid gốc: 46 run**, chạy trên máy local (RTX 3060), xong lúc 2026-11-07 07:11. Gồm `adapt` N = 0 (seed 0/1, mỗi shift); `adapt` N = 10/100/1.000 cho mỗi shift và thêm N = 5.000 cho lighting (seed 0/1/2, dùng đúng các subset lồng nhau của FT); `replay` đối chứng ở N = 0, 10, 100, 1.000 (seed 0). Run `replay` ở N = 0 chỉ train trên ảnh source nên là một run duy nhất dùng chung cho cả ba shift (`scripts/bdd_adapt/grid.py`); tổng cộng 6 + 30 + 1 + 9 = 46 run.
- **30 run bổ sung** (đợt revision): `replay` thêm seed 1 và 2 ở N = 10 và N = 100 với số update gốc; `adapt` và `replay` ở N = 1.000 với 3.000 update, 3 seed (thí nghiệm cân bằng lượt ảnh có nhãn).
- **Pilot** trên lighting val (subset 1.000 ảnh) chốt EMA α = 0,9996 và T = 2.000 update. Lợi ích UDA trên lighting val nhỏ (+0,009 AP) và test xác nhận mức tương tự.
- **Mỗi plan đóng băng được chấm đúng một lần.** Grid 46 run: `runs/local/rq5/final_plan.json`, sha256 `3df3d788…b4b7`, chấm ngày 2026-11-07. 30 run bổ sung: `runs/local/revision/final_plan.json` (42 bộ prediction, trong đó 30 bộ của RQ5), sha256 `de135bcc…0282`, chấm ngày 2026-11-23. Campaign FT dùng để so sánh được chấm ngày 2026-11-06 qua plan của nó.
- **Bootstrap:** 1.000 lần lấy mẫu lại, seed 20261030, dùng chung danh sách ảnh test với campaign FT, nên mọi so sánh DA − FT được ghép cặp trên cùng các lần lấy mẫu lại. Số ảnh test: lighting 4.869, weather 933, compound 756, source 2.650. Tổng số lượt chấm được dùng trong phân tích (ba plan): 354.

Thành phần của từng nhánh (FT, `adapt` ở N = 0 và N > 0, `replay`), các khác biệt đã khai báo so với ALDI++ gốc, và định nghĩa của Δ(N), lợi thế có ý nghĩa, crossover N×, N_eq, attribution và tỉ lệ replay nằm ở mục 3.10. Ba điểm cần nhớ khi đọc các bảng dưới:

- Mọi nhánh khởi tạo từ cùng source model và giữ model cuối; với `adapt`/`replay`, model cuối là EMA teacher. Nhánh `replay` giữ nguyên công thức huấn luyện của ALDI++ (trộn ảnh source, augmentation mạnh, EMA teacher) và bỏ luồng target không nhãn cùng distillation; nó không bao giờ thấy một ảnh target không nhãn nào.
- Các run cân bằng (`adapt` và `replay` ở N = 1.000) chạy 3.000 update thay cho 2.000 của luật max(2.000, 2N); mọi thiết lập khác giữ nguyên.
- Tỉ lệ replay không xác định khi |adapt − FT| < 0,005 (cho giá trị điểm và cho từng lần bootstrap), và không được trích dẫn khi quá 5% số lần bootstrap rơi vào trường hợp đó.

### 5.3. mAP tuyệt đối của FT, ALDI++ (`adapt`) và `replay`

Mốc của mỗi shift (`summary.json`):

| Shift | zero-shot mAP(0) | FT toàn pool, 3 epoch | Mẫu số recovery (3 epoch − zero-shot) |
|---|---:|---:|---:|
| lighting | 0,2438 | 0,2960 | 0,0523 |
| weather | 0,3201 | 0,3355 | 0,0154 |
| compound | 0,2194 | 0,2572 | 0,0378 |

Mốc "FT toàn pool, 3 epoch" là trung bình seed của FT trên toàn pool với 3 epoch, tức mốc của các luật 2026-11-03. Nó không phải mAP_c 12 epoch (0,299 / 0,331 / 0,258 cho lighting / weather / compound) dùng ở RQ1–RQ4; theo luật 2026-11-23 các bảng và hình của RQ5 giữ mốc 3 epoch và gọi nó là "FT full pool, 3 epochs", không gọi là "ceiling".

mAP theo nhánh và ngân sách (số seed trong ngoặc; `rq5_vs_zero_shot.csv`, `rq5_delta.csv`):

| Shift | N | FT | ALDI++ (`adapt`) | `replay` | ALDI++ cân bằng (3.000 update) | `replay` cân bằng (3.000 update) |
|---|---:|---:|---:|---:|---:|---:|
| lighting | 0 | 0,2438 (zero-shot) | 0,2529 (2) | 0,2476 (1) |  |  |
| lighting | 10 | 0,1826 (3) | 0,2531 (3) | 0,2442 (3) |  |  |
| lighting | 100 | 0,2444 (3) | 0,2599 (3) | 0,2577 (3) |  |  |
| lighting | 1.000 | 0,2726 (3) | 0,2616 (3) | 0,2616 (1) | 0,2650 (3) | 0,2662 (3) |
| lighting | 5.000 | 0,2858 (3) | 0,2762 (3) |  |  |  |
| weather | 0 | 0,3201 (zero-shot) | 0,3256 (2) | 0,3232 (1) |  |  |
| weather | 10 | 0,2659 (3) | 0,3232 (3) | 0,3197 (3) |  |  |
| weather | 100 | 0,3136 (3) | 0,3272 (3) | 0,3258 (3) |  |  |
| weather | 1.000 | 0,3319 (3) | 0,3287 (3) | 0,3286 (1) | 0,3298 (3) | 0,3304 (3) |
| compound | 0 | 0,2194 (zero-shot) | 0,2304 (2) | 0,2212 (1) |  |  |
| compound | 10 | 0,1690 (3) | 0,2303 (3) | 0,2202 (3) |  |  |
| compound | 100 | 0,2229 (3) | 0,2385 (3) | 0,2348 (3) |  |  |
| compound | 1.000 | 0,2522 (3) | 0,2405 (3) | 0,2399 (1) | 0,2447 (3) | 0,2463 (3) |

Ở N = 0 và N = 1.000 nhánh `replay` với số update gốc chỉ có seed 0; ở N = 10 và N = 100 có 3 seed. Lighting N = 5.000 không có run `replay`.

Đường FT đầy đủ (trung bình seed, dùng để nội suy N_eq; cột `ft_curve` của `rq5_equivalent_budget.csv`):

| lighting: N | 10 | 25 | 50 | 100 | 250 | 500 | 1.000 | 2.000 | 5.000 | 10.000 | 18.015 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FT mAP | 0,1826 | 0,2032 | 0,2248 | 0,2444 | 0,2609 | 0,2666 | 0,2726 | 0,2783 | 0,2858 | 0,2914 | 0,2960 |

| weather: N | 10 | 25 | 50 | 100 | 250 | 500 | 1.000 | 1.985 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FT mAP | 0,2659 | 0,2852 | 0,2986 | 0,3136 | 0,3236 | 0,3279 | 0,3319 | 0,3355 |

| compound: N | 10 | 25 | 50 | 100 | 250 | 500 | 1.000 | 1.738 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FT mAP | 0,1690 | 0,1853 | 0,2057 | 0,2229 | 0,2391 | 0,2443 | 0,2522 | 0,2572 |

Hai đường có hình dạng khác nhau. Đường ALDI++ gần như phẳng: từ N = 0 tới N = 1.000 chỉ tăng thêm khoảng 0,003–0,010 AP. Đường FT bắt đầu dưới zero-shot (FT với lịch cố định làm model **tệ hơn zero-shot** ở N ≤ 50 ở cả ba shift, và ở weather cả ở N = 100: 10 ảnh nhận 500 update, khoảng 100 epoch) rồi dốc hơn nhiều sau khi qua vùng overfit.

### 5.4. Δ(N) = ALDI++ − FT (luật 2026-11-03)

| Shift | N | Số seed | mAP ALDI++ | mAP FT (N = 0: zero-shot) | Δ (CI 95%) | Có ý nghĩa theo luật | Δ theo đơn vị recovery (mẫu số 3 epoch) |
|---|---:|---:|---:|---:|---:|---|---:|
| lighting | 0 | 2 | 0,2529 | 0,2438 | +0,0091 (+0,0076; +0,0109) | có | +0,17 |
| lighting | 10 | 3 | 0,2531 | 0,1826 | +0,0704 (+0,0677; +0,0730) | có | +1,35 |
| lighting | 100 | 3 | 0,2599 | 0,2444 | +0,0154 (+0,0138; +0,0174) | có | +0,30 |
| lighting | 1.000 | 3 | 0,2616 | 0,2726 | −0,0111 (−0,0122; −0,0093) | không | −0,21 |
| lighting | 5.000 | 3 | 0,2762 | 0,2858 | −0,0096 (−0,0108; −0,0081) | không | −0,18 |
| weather | 0 | 2 | 0,3256 | 0,3201 | +0,0055 (+0,0033; +0,0074) | có | +0,36 |
| weather | 10 | 3 | 0,3232 | 0,2659 | +0,0573 (+0,0496; +0,0655) | có | +3,71 |
| weather | 100 | 3 | 0,3272 | 0,3136 | +0,0137 (+0,0091; +0,0187) | có | +0,88 |
| weather | 1.000 | 3 | 0,3287 | 0,3319 | −0,0032 (−0,0053; −0,0009) | không | −0,21 |
| compound | 0 | 2 | 0,2304 | 0,2194 | +0,0111 (+0,0084; +0,0141) | có | +0,29 |
| compound | 10 | 3 | 0,2303 | 0,1690 | +0,0613 (+0,0539; +0,0677) | có | +1,62 |
| compound | 100 | 3 | 0,2385 | 0,2229 | +0,0157 (+0,0118; +0,0195) | có | +0,41 |
| compound | 1.000 | 3 | 0,2405 | 0,2522 | −0,0117 (−0,0142; −0,0092) | không | −0,31 |

- **Lợi thế có ý nghĩa ở N ≤ 100 ở cả ba shift.** Weather N = 0 chỉ vừa qua ngưỡng (0,0055 ≥ 0,005).
- **Từ N = 1.000 trở lên ALDI++ không còn lợi thế** và thấp hơn FT với CI hoàn toàn dưới 0; lighting N = 5.000 cũng vậy.
- **Crossover N× theo luật đã đăng ký: trong khoảng (100; 1.000] ở cả ba shift.** Vị trí này là của cấu hình đã đăng ký: ở N = 1.000, FT thấy khoảng 3.000 lượt ảnh target có nhãn còn ALDI++ chỉ khoảng 2.000, nên con số gốc chưa đủ để nói fine-tune dẫn trước (xem 5.8 và 5.12).
- Cột đơn vị recovery dùng mẫu số "FT toàn pool 3 epoch − zero-shot". Với mẫu số theo ceiling 12 epoch thì weather không xác định, nên cột này không được đọc cho weather theo ceiling E = 12.

**Δ(N) theo từng lớp reliable** (`rq5_delta_per_class.csv`; "có" = lợi thế có ý nghĩa theo luật):

| Shift | N | pedestrian | car | traffic light | traffic sign |
|---|---:|---:|---:|---:|---:|
| lighting | 0 | +0,0103 (+0,0073; +0,0145) — có | +0,0209 (+0,0194; +0,0224) — có | −0,0002 (−0,0037; +0,0031) | +0,0053 (+0,0028; +0,0079) — có |
| lighting | 10 | +0,0699 (+0,0548; +0,0832) — có | +0,0850 (+0,0809; +0,0887) — có | +0,0554 (+0,0389; +0,0673) — có | +0,0714 (+0,0679; +0,0756) — có |
| lighting | 100 | +0,0241 (+0,0146; +0,0331) — có | +0,0211 (+0,0190; +0,0227) — có | +0,0077 (+0,0045; +0,0115) — có | +0,0089 (+0,0044; +0,0135) — có |
| lighting | 1.000 | −0,0019 (−0,0061; +0,0029) | −0,0109 (−0,0128; −0,0088) | −0,0146 (−0,0168; −0,0117) | −0,0168 (−0,0188; −0,0139) |
| lighting | 5.000 | −0,0082 (−0,0120; −0,0040) | −0,0053 (−0,0073; −0,0036) | −0,0121 (−0,0141; −0,0098) | −0,0126 (−0,0147; −0,0096) |
| weather | 0 | +0,0090 (+0,0033; +0,0138) — có | +0,0095 (+0,0069; +0,0121) — có | +0,0043 (+0,0011; +0,0080) | −0,0006 (−0,0047; +0,0028) |
| weather | 10 | +0,0680 (+0,0567; +0,0800) — có | +0,0566 (+0,0501; +0,0639) — có | +0,0489 (+0,0357; +0,0668) — có | +0,0557 (+0,0470; +0,0646) — có |
| weather | 100 | +0,0154 (+0,0072; +0,0242) — có | +0,0158 (+0,0116; +0,0197) — có | +0,0090 (+0,0019; +0,0175) — có | +0,0144 (+0,0097; +0,0198) — có |
| weather | 1.000 | −0,0067 (−0,0132; +0,0003) | −0,0004 (−0,0029; +0,0020) | −0,0036 (−0,0072; +0,0007) | −0,0022 (−0,0061; +0,0014) |
| compound | 0 | +0,0055 (−0,0029; +0,0149) | +0,0284 (+0,0250; +0,0317) — có | +0,0053 (+0,0018; +0,0097) — có | +0,0051 (+0,0006; +0,0102) — có |
| compound | 10 | +0,0633 (+0,0416; +0,0849) — có | +0,0766 (+0,0711; +0,0815) — có | +0,0506 (+0,0442; +0,0570) — có | +0,0546 (+0,0455; +0,0651) — có |
| compound | 100 | +0,0230 (+0,0113; +0,0347) — có | +0,0200 (+0,0166; +0,0232) — có | +0,0112 (+0,0048; +0,0185) — có | +0,0085 (+0,0032; +0,0138) — có |
| compound | 1.000 | −0,0050 (−0,0132; +0,0031) | −0,0132 (−0,0166; −0,0098) | −0,0133 (−0,0182; −0,0071) | −0,0152 (−0,0204; −0,0109) |

- Ở N = 0, car hưởng lợi nhiều nhất: +0,021 (lighting), +0,028 (compound), +0,009 (weather). Traffic light đổi ít nhất: 0,000 (lighting), +0,004 (weather), +0,005 (compound; vừa qua ngưỡng có ý nghĩa).
- Ở N = 1.000, cả bốn lớp đều âm hoặc ≈ 0 ở cả ba shift.

### 5.5. Phân tách theo từng ô (attribution, seed 0)

Bảng này theo luật 2026-11-03 và chỉ dùng seed 0; CI của nó chỉ tính nhiễu ảnh test (`rq5_attribution.csv`). Ở N = 0, "replay" là source model train tiếp trên ảnh source với augmentation mạnh và EMA, nên replay − FT ở dòng đó là replay − zero-shot.

| Shift | N | mAP adapt | mAP replay | mAP FT | adapt − replay (CI 95%) | replay − FT (CI 95%) | adapt − FT (CI 95%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| lighting | 0 | 0,2537 | 0,2476 | 0,2438 | +0,0060 (+0,0053; +0,0074) | +0,0038 (+0,0027; +0,0048) | +0,0099 (+0,0088; +0,0113) |
| lighting | 10 | 0,2532 | 0,2443 | 0,1825 | +0,0089 (+0,0080; +0,0102) | +0,0618 (+0,0598; +0,0636) | +0,0707 (+0,0687; +0,0730) |
| lighting | 100 | 0,2600 | 0,2577 | 0,2462 | +0,0023 (+0,0018; +0,0037) | +0,0115 (+0,0097; +0,0127) | +0,0138 (+0,0122; +0,0156) |
| lighting | 1.000 | 0,2621 | 0,2616 | 0,2719 | +0,0005 (−0,0005; +0,0014) | −0,0103 (−0,0114; −0,0089) | −0,0098 (−0,0111; −0,0083) |
| weather | 0 | 0,3258 | 0,3232 | 0,3201 | +0,0026 (+0,0010; +0,0044) | +0,0031 (+0,0012; +0,0045) | +0,0057 (+0,0035; +0,0076) |
| weather | 10 | 0,3222 | 0,3187 | 0,2548 | +0,0035 (+0,0021; +0,0054) | +0,0638 (+0,0595; +0,0675) | +0,0674 (+0,0630; +0,0717) |
| weather | 100 | 0,3271 | 0,3244 | 0,3083 | +0,0027 (+0,0011; +0,0043) | +0,0161 (+0,0137; +0,0188) | +0,0188 (+0,0160; +0,0217) |
| weather | 1.000 | 0,3286 | 0,3286 | 0,3319 | 0,0000 (−0,0017; +0,0014) | −0,0033 (−0,0052; −0,0004) | −0,0033 (−0,0056; −0,0006) |
| compound | 0 | 0,2300 | 0,2212 | 0,2194 | +0,0088 (+0,0066; +0,0113) | +0,0018 (−0,0004; +0,0043) | +0,0106 (+0,0081; +0,0138) |
| compound | 10 | 0,2302 | 0,2204 | 0,1745 | +0,0098 (+0,0076; +0,0120) | +0,0458 (+0,0408; +0,0498) | +0,0557 (+0,0503; +0,0605) |
| compound | 100 | 0,2379 | 0,2343 | 0,2216 | +0,0037 (+0,0018; +0,0059) | +0,0127 (+0,0094; +0,0157) | +0,0163 (+0,0129; +0,0202) |
| compound | 1.000 | 0,2395 | 0,2399 | 0,2524 | −0,0004 (−0,0023; +0,0017) | −0,0125 (−0,0152; −0,0090) | −0,0129 (−0,0154; −0,0093) |

- adapt − replay (distillation) là 0,003–0,010 AP ở N ≤ 10, ≤ 0,004 ở N = 100 và ≈ 0 ở N = 1.000 (CI chứa 0 ở cả ba shift).
- replay − FT mang gần hết khoảng cách ở N = 10 (0,046–0,064 AP, do FT overfit) và cũng mang phần thua ở N = 1.000 (−0,003 đến −0,012).
- Ở compound N = 0, replay − zero-shot có CI chứa 0.

### 5.6. Tỉ lệ đóng góp của replay (so với fine-tune)

Tỉ lệ = (replay − FT) / (adapt − FT): phần lợi thế của ALDI++ so với FT mà một nhánh **không có adaptation** tái tạo được (`rq5_replay_share.csv`). Ở N = 10 và N = 100 cả ba nhánh có 3 seed lấy mẫu; ở N = 0 và N = 1.000 nhánh replay với số update gốc chỉ có seed 0.

| Shift | N | Seed | adapt − FT (CI 95%) | Phần replay (CI 95%) | Phần distillation = adapt − replay (CI 95%) | Tỉ lệ replay (CI 95%) | Số lần bootstrap không xác định | Hướng |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| lighting | 10 | 3 | +0,0704 (+0,0674; +0,0731) | +0,0616 (+0,0598; +0,0632) | +0,0088 (+0,0066; +0,0108) | 0,8746 (0,8498–0,9023) | 0/1.000 | lợi thế |
| lighting | 100 | 3 | +0,0154 (+0,0136; +0,0173) | +0,0133 (+0,0108; +0,0151) | +0,0021 (+0,0014; +0,0034) | 0,8615 (0,7822–0,9047) | 0/1.000 | lợi thế |
| lighting | 1.000 | 1 | −0,0098 (−0,0111; −0,0083) | −0,0103 (−0,0114; −0,0089) | +0,0005 (−0,0005; +0,0014) | 1,0483 (0,9493–1,1588) | 0/1.000 | phần thua |
| lighting | 0 | 1 | +0,0099 (+0,0088; +0,0113) | +0,0038 (+0,0027; +0,0048) | +0,0060 (+0,0053; +0,0074) | 0,3875 (0,2837–0,4539) | 0/1.000 | lợi thế |
| weather | 10 | 3 | +0,0573 (+0,0495; +0,0666) | +0,0538 (+0,0458; +0,0629) | +0,0035 (+0,0022; +0,0050) | 0,9385 (0,9101–0,9617) | 0/1.000 | lợi thế |
| weather | 100 | 3 | +0,0137 (+0,0092; +0,0187) | +0,0123 (+0,0091; +0,0164) | +0,0014 (−0,0004; +0,0031) | 0,8975 (0,8077–1,0371) | 0/1.000 | lợi thế |
| weather | 1.000 | 1 | −0,0033 (−0,0056; −0,0006) | −0,0033 (−0,0052; −0,0004) | 0,0000 (−0,0017; +0,0014) | không xác định (926/1.000) | 926/1.000 | phần thua |
| weather | 0 | 1 | +0,0057 (+0,0035; +0,0076) | +0,0031 (+0,0012; +0,0045) | +0,0026 (+0,0010; +0,0044) | không xác định (287/1.000); giá trị điểm 0,5452 không được trích dẫn | 287/1.000 | lợi thế |
| compound | 10 | 3 | +0,0613 (+0,0546; +0,0678) | +0,0512 (+0,0448; +0,0571) | +0,0101 (+0,0082; +0,0121) | 0,8346 (0,8046–0,8628) | 0/1.000 | lợi thế |
| compound | 100 | 3 | +0,0157 (+0,0117; +0,0195) | +0,0119 (+0,0077; +0,0152) | +0,0038 (+0,0023; +0,0057) | 0,7590 (0,6193–0,8534) | 0/1.000 | lợi thế |
| compound | 1.000 | 1 | −0,0129 (−0,0154; −0,0093) | −0,0125 (−0,0152; −0,0090) | −0,0004 (−0,0023; +0,0017) | 0,9713 (0,8202–1,1471) | 0/1.000 | phần thua |
| compound | 0 | 1 | +0,0106 (+0,0081; +0,0138) | +0,0018 (−0,0004; +0,0043) | +0,0088 (+0,0066; +0,0113) | 0,1699 (−0,0430–0,3475) | 1/1.000 | lợi thế |

Bảng rút gọn (cách làm tròn của ghi chú kết quả):

| N | lighting | weather | compound |
|---:|---:|---:|---:|
| 10 (3 seed) | 0,87 (0,85–0,90) | 0,94 (0,91–0,96) | 0,83 (0,80–0,86) |
| 100 (3 seed) | 0,86 (0,78–0,90) | 0,90 (0,81–1,04) | 0,76 (0,62–0,85) |
| 1.000 (seed 0; phần thua) | 1,05 (0,95–1,16) | không xác định (926/1.000) | 0,97 (0,82–1,15) |
| 0 (seed 0; không có nhãn) | 0,39 (0,28–0,45) | không xác định (287/1.000) | 0,17 (−0,04 đến 0,35); 1/1.000 không xác định |

- **Ở N = 10 và N = 100, replay tái tạo 76–94% lợi thế của ALDI++ so với FT ở cả ba shift.** ALDI++ thật sự hơn FT ở cả sáu ô, mọi cận dưới CI đều trên 0,5, và không ô nào có lần bootstrap không xác định (tỉ lệ không xác định lớn nhất: 0,0 ở cả hai mức N, theo `summary.json`).
- Ở N = 1.000, adapt − FT là số âm, nên tỉ lệ nói rằng phần **thua** nằm gần như trọn ở replay. Đây không phải bằng chứng cho luận điểm chính. Weather không xác định vì |adapt − FT| chỉ 0,003.
- Ở N = 0 thì ngược lại với lighting và compound: phần lớn lợi ích đến từ distillation, nên luận điểm không được nêu cho trường hợp không nhãn. Weather không xác định vì 287 trong 1.000 lần bootstrap có lợi ích dưới 0,005.
- **Trạng thái của luận điểm chính.** Luật (2026-11-21 và phần bổ sung 2) đòi, ở cả ba shift và với 3 seed cho nhánh replay: ALDI++ hơn FT, tỉ lệ lớn hơn 0,5 với cận dưới CI trên 0,5, và không quá 5% lần bootstrap không xác định. Cả N = 10 và N = 100 đều thỏa (`headline_supported_all_shifts` = True ở cả hai mức). Phần xác nhận độc lập là hai seed mới của nhánh replay, vì luật được viết sau khi đã thấy tỉ lệ của seed 0.

### 5.7. Cùng phép tách, nhưng so với mô hình nguồn (zero-shot)

FT ở N ≤ 50 thấp hơn cả mô hình nguồn, nên tỉ lệ ở 5.6 đọc khác đi khi mốc so sánh là "không fine-tune". Luật bổ sung 2 yêu cầu báo cáo hai cách đọc cạnh nhau.

**mAP trừ zero-shot của mọi nhánh** (`rq5_vs_zero_shot.csv`; CI 95%):

| Shift | N | FT | ALDI++ (`adapt`) | `replay` | ALDI++ cân bằng | `replay` cân bằng |
|---|---:|---:|---:|---:|---:|---:|
| lighting | 0 | 0 (mốc: zero-shot) | +0,0091 (+0,0075; +0,0109) [2] | +0,0038 (+0,0027; +0,0048) [1] |  |  |
| lighting | 10 | −0,0612 (−0,0631; −0,0590) [3] | +0,0093 (+0,0079; +0,0110) [3] | +0,0004 (−0,0008; +0,0020) [3] |  |  |
| lighting | 100 | +0,0006 (−0,0014; +0,0029) [3] | +0,0161 (+0,0149; +0,0177) [3] | +0,0139 (+0,0127; +0,0150) [3] |  |  |
| lighting | 1.000 | +0,0288 (+0,0271; +0,0304) [3] | +0,0178 (+0,0166; +0,0194) [3] | +0,0178 (+0,0168; +0,0192) [1] | +0,0212 (+0,0197; +0,0229) [3] | +0,0224 (+0,0211; +0,0237) [3] |
| lighting | 5.000 | +0,0420 (+0,0399; +0,0440) [3] | +0,0324 (+0,0307; +0,0345) [3] |  |  |  |
| weather | 0 | 0 (mốc: zero-shot) | +0,0055 (+0,0033; +0,0074) [2] | +0,0031 (+0,0012; +0,0045) [1] |  |  |
| weather | 10 | −0,0542 (−0,0641; −0,0443) [3] | +0,0031 (+0,0002; +0,0059) [3] | −0,0004 (−0,0030; +0,0019) [3] |  |  |
| weather | 100 | −0,0065 (−0,0118; −0,0017) [3] | +0,0071 (+0,0048; +0,0093) [3] | +0,0057 (+0,0034; +0,0082) [3] |  |  |
| weather | 1.000 | +0,0118 (+0,0088; +0,0142) [3] | +0,0086 (+0,0063; +0,0105) [3] | +0,0085 (+0,0066; +0,0105) [1] | +0,0098 (+0,0072; +0,0122) [3] | +0,0103 (+0,0080; +0,0124) [3] |
| compound | 0 | 0 (mốc: zero-shot) | +0,0111 (+0,0085; +0,0141) [2] | +0,0018 (−0,0004; +0,0043) [1] |  |  |
| compound | 10 | −0,0504 (−0,0572; −0,0433) [3] | +0,0109 (+0,0081; +0,0140) [3] | +0,0008 (−0,0017; +0,0039) [3] |  |  |
| compound | 100 | +0,0035 (−0,0002; +0,0084) [3] | +0,0192 (+0,0167; +0,0225) [3] | +0,0154 (+0,0132; +0,0181) [3] |  |  |
| compound | 1.000 | +0,0328 (+0,0291; +0,0368) [3] | +0,0211 (+0,0181; +0,0245) [3] | +0,0205 (+0,0181; +0,0239) [1] | +0,0253 (+0,0222; +0,0291) [3] | +0,0269 (+0,0241; +0,0304) [3] |

Số trong ngoặc vuông là số seed. Ở N = 1.000 cột ALDI++ của bảng này là trung bình 3 seed, còn bảng tỉ lệ ngay dưới dùng seed 0 cho cả hai nhánh (vì replay gốc chỉ có seed 0), nên hai bảng lệch nhau ở chữ số cuối.

**Tỉ lệ replay / ALDI++ so với mô hình nguồn** (`rq5_replay_share_vs_source.csv`):

| Shift | N | Seed | ALDI++ − zero-shot (CI 95%) | Phần replay (CI 95%) | Phần distillation = adapt − replay (CI 95%) | Tỉ lệ replay (CI 95%) | Số lần bootstrap không xác định | Hướng |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| lighting | 10 | 3 | +0,0093 (+0,0077; +0,0109) | +0,0004 (−0,0009; +0,0020) | +0,0088 (+0,0066; +0,0108) | 0,0465 (−0,0899–0,2142) | 0/1.000 | lợi thế |
| lighting | 100 | 3 | +0,0161 (+0,0149; +0,0176) | +0,0139 (+0,0128; +0,0150) | +0,0021 (+0,0014; +0,0033) | 0,8669 (0,8048–0,9076) | 0/1.000 | lợi thế |
| lighting | 1.000 | 1 | +0,0183 (+0,0172; +0,0198) | +0,0178 (+0,0168; +0,0192) | +0,0005 (−0,0005; +0,0014) | 0,9740 (0,9245–1,0300) | 0/1.000 | lợi thế |
| weather | 10 | 3 | +0,0031 (+0,0003; +0,0056) | −0,0004 (−0,0030; +0,0018) | +0,0035 (+0,0023; +0,0051) | không xác định (908/1.000) | 908/1.000 | lợi thế |
| weather | 100 | 3 | +0,0071 (+0,0049; +0,0093) | +0,0057 (+0,0034; +0,0083) | +0,0014 (−0,0005; +0,0033) | 0,8042 (0,5711–1,0658) | 29/1.000 | lợi thế |
| weather | 1.000 | 1 | +0,0085 (+0,0061; +0,0105) | +0,0085 (+0,0066; +0,0105) | 0,0000 (−0,0017; +0,0014) | 1,0015 (0,8574–1,2365) | 1/1.000 | lợi thế |
| compound | 10 | 3 | +0,0109 (+0,0082; +0,0143) | +0,0008 (−0,0020; +0,0039) | +0,0101 (+0,0082; +0,0120) | 0,0712 (−0,2195–0,2872) | 0/1.000 | lợi thế |
| compound | 100 | 3 | +0,0192 (+0,0165; +0,0225) | +0,0154 (+0,0132; +0,0181) | +0,0038 (+0,0021; +0,0057) | 0,8030 (0,7209–0,8813) | 0/1.000 | lợi thế |
| compound | 1.000 | 1 | +0,0202 (+0,0174; +0,0236) | +0,0205 (+0,0181; +0,0239) | −0,0004 (−0,0023; +0,0017) | 1,0184 (0,9229–1,1232) | 0/1.000 | lợi thế |

Bốn kết luận từ các bảng 5.5–5.7 (theo ghi chú kết quả):

1. **Ở N = 10, lợi thế lớn của ALDI++ so với FT là thiệt hại mà FT tự gây ra, không phải adaptation.** FT với 10 ảnh và 500 update làm model tệ hơn mô hình nguồn 0,05–0,06 AP (−0,061 / −0,054 / −0,050 ở lighting / weather / compound). Replay chỉ cần không gây ra thiệt hại đó là đã tái tạo 83–94% lợi thế. So với mô hình nguồn, replay không được gì (0,000; 0,000; +0,001; CI đều chứa 0), còn ALDI++ được +0,003 đến +0,011 AP, không hơn mức của nó khi không có nhãn nào (+0,006 đến +0,011 ở N = 0). Nói cách khác, 10 ảnh có nhãn không thêm gì; phần lợi ích nhỏ còn lại là của distillation trên ảnh không nhãn. Tỉ lệ so với mô hình nguồn ở N = 10 vì vậy là 0,05 (−0,09 đến 0,21) ở lighting, 0,07 (−0,22 đến 0,29) ở compound và không xác định ở weather (908/1.000).
2. **Ở N = 100, hai mốc so sánh cho cùng một kết luận, và đây là bằng chứng sạch nhất.** FT lúc này xấp xỉ mô hình nguồn ở lighting (+0,001) và compound (+0,003), CI của cả hai chứa 0. Ở weather FT vẫn thấp hơn mô hình nguồn 0,007 AP (CI −0,012 đến −0,002), nên ở weather một phần lợi thế so với FT vẫn là thiệt hại của FT. Replay tái tạo 76–90% lợi thế so với FT và 80–87% lợi ích so với mô hình nguồn.
3. **Distillation trên ảnh không nhãn có giá trị thật nhưng nhỏ:** khoảng 0,003–0,010 AP khi N ≤ 10, giảm còn ≤ 0,004 ở N = 100 và về 0 ở N = 1.000. Ở weather N = 100, trung bình 3 seed là +0,001 với CI chứa 0 (cột phần distillation ở 5.6); riêng seed 0 là +0,003 với CI không chứa 0 (5.5).
4. **Phần thua ở N = 1.000 không do distillation.** Replay thua FT gần bằng mức đó, và so với mô hình nguồn thì replay bằng ALDI++ (tỉ lệ ≈ 1). Thí nghiệm cân bằng ở 5.8 cho cùng kết luận.

### 5.8. Thí nghiệm cân bằng lượt ảnh có nhãn ở N = 1.000 (matched passes)

Ở grid gốc, tại N = 1.000 FT chạy 1.500 update với 2 ảnh target có nhãn mỗi step (khoảng 3.000 lượt ảnh có nhãn), còn `adapt`/`replay` chạy 2.000 update với 1 ảnh target có nhãn mỗi step (khoảng 2.000 lượt). ALDI++ và replay được chạy lại ở N = 1.000 với 3.000 update, 3 seed, để số lượt ảnh target có nhãn bằng của FT; mọi thiết lập khác giữ nguyên. Các run gốc vẫn là kết quả đã đăng ký; các run cân bằng là phép kiểm soát yếu tố gây nhiễu.

**Luật đọc** (ghi trước khi chấm): "FT dẫn trước từ N = 1.000" đứng vững khi chênh lệch ≤ −0,005 và cận trên CI dưới 0; nếu không thì rút lại và nói rằng không có khác biệt có ý nghĩa ở N = 1.000. Văn bản luật không nói rõ áp dụng gộp hay theo từng shift; nó được áp dụng cho từng shift, và cách áp dụng này được ghi ở DECISIONS 2026-11-23.

**Kết quả tổng thể** (`rq5_matched_passes.csv`; trái − phải, CI 95%):

| Shift | So sánh | Số seed | mAP trái | mAP phải | Chênh lệch (CI 95%) |
|---|---|---:|---:|---:|---:|
| lighting | ALDI++ gốc − FT | 3 | 0,2616 | 0,2726 | −0,0111 (−0,0123; −0,0092) |
| lighting | ALDI++ cân bằng − FT | 3 | 0,2650 | 0,2726 | −0,0076 (−0,0091; −0,0058) |
| lighting | replay cân bằng − FT | 3 | 0,2662 | 0,2726 | −0,0064 (−0,0077; −0,0049) |
| lighting | ALDI++ − replay, cân bằng | 3 | 0,2650 | 0,2662 | −0,0012 (−0,0021; −0,0002) |
| lighting | ALDI++ cân bằng − ALDI++ gốc | 3 | 0,2650 | 0,2616 | +0,0034 (+0,0026; +0,0041) |
| lighting | replay cân bằng − replay gốc | 1 | 0,2666 | 0,2616 | +0,0050 (+0,0042; +0,0058) |
| weather | ALDI++ gốc − FT | 3 | 0,3287 | 0,3319 | −0,0032 (−0,0053; −0,0009) |
| weather | ALDI++ cân bằng − FT | 3 | 0,3298 | 0,3319 | −0,0021 (−0,0038; +0,0002) |
| weather | replay cân bằng − FT | 3 | 0,3304 | 0,3319 | −0,0015 (−0,0034; +0,0006) |
| weather | ALDI++ − replay, cân bằng | 3 | 0,3298 | 0,3304 | −0,0005 (−0,0022; +0,0011) |
| weather | ALDI++ cân bằng − ALDI++ gốc | 3 | 0,3298 | 0,3287 | +0,0012 (+0,0001; +0,0023) |
| weather | replay cân bằng − replay gốc | 1 | 0,3309 | 0,3286 | +0,0023 (+0,0010; +0,0035) |
| compound | ALDI++ gốc − FT | 3 | 0,2405 | 0,2522 | −0,0117 (−0,0143; −0,0091) |
| compound | ALDI++ cân bằng − FT | 3 | 0,2447 | 0,2522 | −0,0074 (−0,0097; −0,0047) |
| compound | replay cân bằng − FT | 3 | 0,2463 | 0,2522 | −0,0058 (−0,0082; −0,0035) |
| compound | ALDI++ − replay, cân bằng | 3 | 0,2447 | 0,2463 | −0,0016 (−0,0035; +0,0007) |
| compound | ALDI++ cân bằng − ALDI++ gốc | 3 | 0,2447 | 0,2405 | +0,0043 (+0,0027; +0,0059) |
| compound | replay cân bằng − replay gốc | 1 | 0,2459 | 0,2399 | +0,0060 (+0,0042; +0,0074) |

| Shift | Kết luận theo luật đã ghi |
|---|---|
| lighting | "FT dẫn trước từ N = 1.000" đứng vững (ALDI++ cân bằng − FT = −0,0076 (−0,0091; −0,0058)) |
| weather | rút lại: không có khác biệt có ý nghĩa ở N = 1.000 (ALDI++ cân bằng − FT = −0,0021 (−0,0038; +0,0002)) |
| compound | "FT dẫn trước từ N = 1.000" đứng vững (ALDI++ cân bằng − FT = −0,0074 (−0,0097; −0,0047)) |

- **Thêm 1.000 update thu hẹp khoảng một phần ba khoảng cách (31% / 36% / 36% ở lighting / weather / compound) nhưng không xóa được nó ở lighting và compound.** Thêm 1.000 update giúp ALDI++ +0,0034 / +0,0012 / +0,0043 AP (lighting / weather / compound). Dòng "replay cân bằng − replay gốc" chỉ có seed 0.
- **Lighting và compound:** kết luận "fine-tune dẫn trước ALDI++ từ N = 1.000" đứng vững sau khi cân bằng. **Weather:** kết luận được rút lại; sau khi cân bằng không còn khác biệt có ý nghĩa với FT (CI chứa 0).
- **Distillation không đóng góp gì trên reliable mAP ở N = 1.000.** Sau khi cân bằng, ALDI++ ngang hoặc thấp hơn replay một chút: −0,0012 / −0,0005 / −0,0016; ở lighting CI của chênh lệch không chứa 0.
- **N× theo luật 2026-11-03 không đổi:** (100; 1.000] ở cả ba shift. Ở weather, N× chỉ nói rằng lợi thế của ALDI++ mất đi, không nói rằng FT vượt lên.

**Theo từng lớp** (`rq5_matched_passes_per_class.csv`; 3 seed, CI 95%):

| Shift | Lớp | ALDI++ cân bằng − FT | replay cân bằng − FT | ALDI++ − replay, cân bằng | ALDI++ cân bằng − ALDI++ gốc |
|---|---|---:|---:|---:|---:|
| lighting | pedestrian | −0,0014 (−0,0058; +0,0035) | −0,0019 (−0,0057; +0,0020) | +0,0005 (−0,0026; +0,0036) | +0,0005 (−0,0019; +0,0025) |
| lighting | car | −0,0043 (−0,0059; −0,0026) | −0,0076 (−0,0089; −0,0062) | +0,0033 (+0,0023; +0,0042) | +0,0066 (+0,0056; +0,0074) |
| lighting | traffic light | −0,0114 (−0,0138; −0,0083) | −0,0074 (−0,0095; −0,0049) | −0,0039 (−0,0055; −0,0022) | +0,0032 (+0,0018; +0,0047) |
| lighting | traffic sign | −0,0135 (−0,0152; −0,0111) | −0,0086 (−0,0106; −0,0066) | −0,0049 (−0,0062; −0,0025) | +0,0034 (+0,0023; +0,0043) |
| weather | pedestrian | −0,0044 (−0,0101; +0,0028) | −0,0026 (−0,0086; +0,0045) | −0,0017 (−0,0069; +0,0034) | +0,0023 (−0,0009; +0,0061) |
| weather | car | +0,0016 (−0,0004; +0,0039) | +0,0002 (−0,0018; +0,0023) | +0,0014 (−0,0003; +0,0031) | +0,0019 (+0,0004; +0,0036) |
| weather | traffic light | −0,0022 (−0,0055; +0,0019) | −0,0037 (−0,0065; −0,0001) | +0,0015 (−0,0014; +0,0042) | +0,0015 (−0,0007; +0,0038) |
| weather | traffic sign | −0,0033 (−0,0071; +0,0003) | 0,0000 (−0,0034; +0,0032) | −0,0033 (−0,0067; 0,0000) | −0,0011 (−0,0028; +0,0008) |
| compound | pedestrian | −0,0032 (−0,0118; +0,0054) | −0,0001 (−0,0082; +0,0068) | −0,0031 (−0,0104; +0,0040) | +0,0018 (−0,0039; +0,0079) |
| compound | car | −0,0055 (−0,0089; −0,0022) | −0,0078 (−0,0109; −0,0045) | +0,0023 (+0,0001; +0,0045) | +0,0077 (+0,0056; +0,0101) |
| compound | traffic light | −0,0104 (−0,0152; −0,0044) | −0,0079 (−0,0122; −0,0036) | −0,0025 (−0,0054; +0,0010) | +0,0029 (+0,0008; +0,0051) |
| compound | traffic sign | −0,0105 (−0,0150; −0,0057) | −0,0075 (−0,0119; −0,0030) | −0,0030 (−0,0061; 0,0000) | +0,0047 (+0,0027; +0,0071) |

| Shift | Lớp | mAP ALDI++ cân bằng | mAP replay cân bằng | mAP FT | mAP ALDI++ gốc | ALDI++ gốc − FT (3 seed) | replay cân bằng − replay gốc (seed 0) |
|---|---|---:|---:|---:|---:|---:|---:|
| lighting | pedestrian | 0,2313 | 0,2308 | 0,2327 | 0,2308 | −0,0019 (−0,0062; +0,0029) | +0,0044 (+0,0023; +0,0066) |
| lighting | car | 0,3699 | 0,3665 | 0,3742 | 0,3633 | −0,0109 (−0,0128; −0,0087) | +0,0072 (+0,0062; +0,0078) |
| lighting | traffic light | 0,1464 | 0,1504 | 0,1578 | 0,1432 | −0,0146 (−0,0168; −0,0116) | +0,0039 (+0,0021; +0,0053) |
| lighting | traffic sign | 0,3123 | 0,3172 | 0,3258 | 0,3089 | −0,0168 (−0,0186; −0,0140) | +0,0046 (+0,0027; +0,0060) |
| weather | pedestrian | 0,2956 | 0,2973 | 0,3000 | 0,2933 | −0,0067 (−0,0129; +0,0002) | +0,0055 (+0,0020; +0,0088) |
| weather | car | 0,4815 | 0,4801 | 0,4799 | 0,4796 | −0,0004 (−0,0029; +0,0022) | +0,0039 (+0,0024; +0,0056) |
| weather | traffic light | 0,2313 | 0,2298 | 0,2335 | 0,2298 | −0,0036 (−0,0071; +0,0005) | −0,0013 (−0,0036; +0,0011) |
| weather | traffic sign | 0,3110 | 0,3142 | 0,3143 | 0,3120 | −0,0022 (−0,0061; +0,0012) | +0,0012 (−0,0011; +0,0034) |
| compound | pedestrian | 0,1662 | 0,1694 | 0,1694 | 0,1644 | −0,0050 (−0,0137; +0,0025) | +0,0037 (−0,0012; +0,0092) |
| compound | car | 0,3642 | 0,3619 | 0,3697 | 0,3565 | −0,0132 (−0,0163; −0,0093) | +0,0097 (+0,0081; +0,0114) |
| compound | traffic light | 0,1356 | 0,1380 | 0,1460 | 0,1327 | −0,0133 (−0,0182; −0,0075) | +0,0069 (+0,0028; +0,0087) |
| compound | traffic sign | 0,3130 | 0,3160 | 0,3235 | 0,3083 | −0,0152 (−0,0205; −0,0106) | +0,0038 (+0,0018; +0,0064) |

Theo lớp, phần "distillation không đóng góp" là một phép bù trừ: car được +0,003 (lighting) và +0,002 (compound) khi có distillation, còn traffic light và traffic sign ở lighting thay đổi −0,004 và −0,005. Ở pedestrian, mọi CI của ALDI++ − replay đều chứa 0.

**Tỉ lệ replay sau khi cân bằng** (`rq5_replay_share_matched.csv`; 3 seed):

| Shift | Mốc so sánh | ALDI++ cân bằng − mốc (CI 95%) | Phần replay (CI 95%) | Phần distillation (CI 95%) | Tỉ lệ replay (CI 95%) | Số lần bootstrap không xác định | Hướng |
|---|---|---:|---:|---:|---:|---:|---|
| lighting | FT | −0,0076 (−0,0092; −0,0057) | −0,0064 (−0,0077; −0,0050) | −0,0012 (−0,0021; −0,0001) | 0,8366 (0,7401–0,9790) | 2/1.000 | phần thua |
| lighting | mô hình nguồn | +0,0212 (+0,0197; +0,0230) | +0,0224 (+0,0211; +0,0237) | −0,0012 (−0,0021; −0,0001) | 1,0589 (1,0056–1,1037) | 0/1.000 | lợi thế |
| weather | FT | −0,0021 (−0,0039; +0,0003) | −0,0015 (−0,0032; +0,0006) | −0,0005 (−0,0021; +0,0012) | không xác định (999/1.000) | 999/1.000 | phần thua |
| weather | mô hình nguồn | +0,0098 (+0,0071; +0,0122) | +0,0103 (+0,0079; +0,0125) | −0,0005 (−0,0022; +0,0012) | 1,0531 (0,8893–1,2637) | 1/1.000 | lợi thế |
| compound | FT | −0,0074 (−0,0097; −0,0047) | −0,0058 (−0,0081; −0,0035) | −0,0016 (−0,0034; +0,0005) | 0,7868 (0,5575–1,0603) | 40/1.000 | phần thua |
| compound | mô hình nguồn | +0,0253 (+0,0220; +0,0292) | +0,0269 (+0,0240; +0,0304) | −0,0016 (−0,0036; +0,0005) | 1,0624 (0,9819–1,1507) | 0/1.000 | lợi thế |

- So với mô hình nguồn, replay tái tạo toàn bộ lợi ích của ALDI++ sau khi cân bằng: tỉ lệ 1,06 (1,01–1,10) / 1,05 (0,89–1,26) / 1,06 (0,98–1,15) (lighting / weather / compound).
- So với FT, replay chiếm 0,84 (0,74–0,98) phần thua ở lighting và 0,79 (0,56–1,06) ở compound; ở compound 40 trong 1.000 lần bootstrap không xác định, sát giới hạn 5% (tỉ lệ kỳ vọng 4,2%). Weather không xác định (999 trong 1.000). Đây là tỉ lệ của một phần thua, không phải bằng chứng cho luận điểm chính.
- **Giới hạn của phép cân bằng:** nó cân bằng số lượt ảnh có nhãn mà student thấy. Model được chấm là EMA teacher; sau 3.000 update teacher vẫn mang trọng số 0,9996^3000 ≈ 0,30 của khởi tạo từ source (sau 2.000 update là 0,45). Độ trễ của teacher là một cách giải thích khác cho phần thua còn lại, và phần thu hẹp một phần ba không tách được giữa số lượt ảnh có nhãn và độ trễ này.

### 5.9. Ngân sách nhãn tương đương N_eq

N_eq là số ảnh FT cần để đạt cùng mAP với ALDI++ (số update gốc). Nội suy tuyến tính theo log N trên đường FT ở 5.3, lấy điểm cắt bền vững (lần cắt lên cuối cùng của đường FT); CI 95% lấy từ bootstrap. Chi tiết "điểm cắt bền vững" không có trong luật 2026-11-03; nó được thêm khi phân tích vì đường FT xuống dưới mAP(0) ở N nhỏ, và được công bố như vậy (`rq5_equivalent_budget.csv`).

| Shift | N của ALDI++ | mAP ALDI++ | N_eq (CI 95%) | Số lần bootstrap vượt pool / chạm bậc nhỏ nhất |
|---|---:|---:|---:|---:|
| lighting | 0 | 0,2529 | 160 (142–184) | 0 / 0 trên 1.000 |
| lighting | 10 | 0,2531 | 162 (145–183) | 0 / 0 trên 1.000 |
| lighting | 100 | 0,2599 | 236 (215–287) | 0 / 0 trên 1.000 |
| lighting | 1.000 | 0,2616 | 272 (235–344) | 0 / 0 trên 1.000 |
| lighting | 5.000 | 0,2762 | 1.556 (1.343–1.894) | 0 / 0 trên 1.000 |
| weather | 0 | 0,3256 | 349 (240–511) | 0 / 0 trên 1.000 |
| weather | 10 | 0,3232 | 242 (184–379) | 0 / 0 trên 1.000 |
| weather | 100 | 0,3272 | 451 (313–672) | 0 / 0 trên 1.000 |
| weather | 1.000 | 0,3287 | 575 (413–834) | 0 / 0 trên 1.000 |
| compound | 0 | 0,2304 | 153 (123–182) | 0 / 0 trên 1.000 |
| compound | 10 | 0,2303 | 152 (121–180) | 0 / 0 trên 1.000 |
| compound | 100 | 0,2385 | 242 (209–332) | 0 / 0 trên 1.000 |
| compound | 1.000 | 0,2405 | 300 (233–410) | 0 / 0 trên 1.000 |

- **ALDI++ không nhãn (UDA)** đáng giá khoảng **150–350 ảnh có nhãn** khi dùng FT với schedule này. Theo đơn vị recovery với mẫu số FT toàn pool 3 epoch trừ zero-shot: 0,17 (lighting), 0,36 (weather), 0,29 (compound); với mẫu số theo ceiling 12 epoch thì weather không xác định.
- ALDI++ với 10 ảnh có nhãn **không hơn** ALDI++ không nhãn: 10 ảnh đó gần như không thêm gì.
- Với số update đã đăng ký, ALDI++ với 1.000 ảnh có nhãn chỉ tương đương FT với 270–575 ảnh. Con số này lẫn với chênh lệch số lượt ảnh có nhãn, nên chưa thể đọc là ALDI++ dùng nhãn kém hiệu quả hơn FT. N_eq không được tính lại cho thí nghiệm cân bằng. Ở weather, sau khi cân bằng không còn khác biệt có ý nghĩa với FT ở N = 1.000, nên con số 575 (413–834) không được đọc là ALDI++ thua FT.

### 5.10. Quên source

Thay đổi reliable mAP trên **source test** so với source model (trung bình seed; âm = quên).

**Bảng gốc** (`rq5_forgetting.csv`; grid 46 run và campaign FT):

| Shift | N | FT | ALDI++ (`adapt`) | `replay` |
|---|---:|---:|---:|---:|
| lighting | 0 |  | 0,3421 / −0,0001 [2] |  |
| lighting | 10 | 0,2871 / −0,0551 [3] | 0,3383 / −0,0039 [3] | 0,3390 / −0,0032 [1] |
| lighting | 100 | 0,3230 / −0,0192 [3] | 0,3404 / −0,0018 [3] | 0,3414 / −0,0008 [1] |
| lighting | 1.000 | 0,3299 / −0,0123 [3] | 0,3412 / −0,0010 [3] | 0,3434 / +0,0012 [1] |
| lighting | 5.000 | 0,3227 / −0,0195 [3] | 0,3318 / −0,0104 [3] |  |
| weather | 0 |  | 0,3426 / +0,0004 [2] |  |
| weather | 10 | 0,2843 / −0,0579 [3] | 0,3396 / −0,0026 [3] | 0,3394 / −0,0028 [1] |
| weather | 100 | 0,3246 / −0,0176 [3] | 0,3413 / −0,0009 [3] | 0,3419 / −0,0003 [1] |
| weather | 1.000 | 0,3361 / −0,0061 [3] | 0,3421 / −0,0001 [3] | 0,3440 / +0,0017 [1] |
| compound | 0 |  | 0,3423 / +0,0001 [2] |  |
| compound | 10 | 0,2875 / −0,0547 [3] | 0,3390 / −0,0032 [3] | 0,3390 / −0,0032 [1] |
| compound | 100 | 0,3206 / −0,0216 [3] | 0,3404 / −0,0018 [3] | 0,3420 / −0,0002 [1] |
| compound | 1.000 | 0,3265 / −0,0157 [3] | 0,3408 / −0,0014 [3] | 0,3427 / +0,0005 [1] |

Mỗi ô: mAP trên source test / thay đổi so với source model [số seed]. Nhánh `replay` trong bảng gốc chỉ có seed 0.

**Bảng bổ sung** (`rq5_forgetting_revision.csv`; replay 3 seed và các run cân bằng 3.000 update):

| Shift | N | `replay` (3 seed, số update gốc) | ALDI++ cân bằng | `replay` cân bằng |
|---|---:|---:|---:|---:|
| lighting | 10 | 0,3389 / −0,0033 [3] |  |  |
| lighting | 100 | 0,3415 / −0,0007 [3] |  |  |
| lighting | 1.000 |  | 0,3384 / −0,0038 [3] | 0,3421 / −0,0001 [3] |
| weather | 10 | 0,3391 / −0,0031 [3] |  |  |
| weather | 100 | 0,3423 / +0,0001 [3] |  |  |
| weather | 1.000 |  | 0,3398 / −0,0024 [3] | 0,3430 / +0,0008 [3] |
| compound | 10 | 0,3390 / −0,0032 [3] |  |  |
| compound | 100 | 0,3418 / −0,0004 [3] |  |  |
| compound | 1.000 |  | 0,3382 / −0,0040 [3] | 0,3418 / −0,0004 [3] |

Tóm tắt theo ghi chú kết quả:

| N | FT | ALDI++ | replay |
|---:|---:|---:|---:|
| 10 | −0,055 đến −0,058 | −0,003 đến −0,004 | −0,003 |
| 100 | −0,018 đến −0,022 | −0,001 đến −0,002 | ≈ 0 |
| 1.000 | −0,006 đến −0,016 | ≈ 0 | ≈ 0 |
| 5.000 (lighting) | −0,020 | −0,010 | (không có run) |

- ALDI++ và replay gần như không quên source, vì mỗi update luôn có ảnh source có nhãn trong batch. Đây là một lợi thế thực tế của công thức huấn luyện khi cần giữ hiệu năng trên domain cũ, và cũng **không phải của adaptation**: replay giữ source ít nhất ngang ALDI++.
- Với 3.000 update ở N = 1.000, thay đổi trên source test của ALDI++ là −0,004 / −0,002 / −0,004 AP (lighting / weather / compound), còn replay là 0,000 / +0,001 / 0,000.
- Theo phân tích hai trục (target và giữ source) của hướng 1 (mục 6.6), mang tính mô tả: ở N = 10 và N = 100 ALDI++ và replay hơn FT trên cả hai trục ở cả ba shift; ở N = 1.000 (và lighting N = 5.000) đó là một sự đánh đổi, FT cao hơn trên target 0,003 đến 0,012 AP còn ALDI++ và replay giữ source tốt hơn.

### 5.11. Điều được nêu và điều không được nêu

**Được nêu:**

- Ở ngân sách nhãn nhỏ (hai mức được thử: N = 10 và N = 100), một nhánh đối chứng không có adaptation tái tạo 76–94% lợi thế của ALDI++ **so với fine-tune**, ở cả ba shift và với 3 seed; điều kiện đã ghi trước để nêu luận điểm được thỏa ở cả hai mức.
- Ở N = 10 luận điểm phải đi kèm cách đọc so với mô hình nguồn: lợi thế chủ yếu là việc tránh được thiệt hại do fine-tune overfit; so với mô hình nguồn, replay gần như không được gì và ALDI++ chỉ hơn +0,003 đến +0,011 AP, không hơn mức khi không có nhãn nào.
- Ở N = 100 kết luận giữ nguyên với cả hai mốc so sánh.
- Distillation trên ảnh không nhãn có giá trị thật nhưng nhỏ (0,003–0,010 AP khi N ≤ 10), và không đóng góp gì trên reliable mAP ở N = 1.000.
- Ở N = 1.000, sau khi cân bằng số lượt ảnh có nhãn, fine-tune vẫn dẫn trước ALDI++ ở lighting và compound; ở weather không có khác biệt có ý nghĩa.
- Weather là lần lặp lại thứ ba của phép phân tách (tỉ lệ 0,94 ở N = 10 và 0,90 ở N = 100, cận dưới CI trên 0,5); phép phân tách không cần mẫu số recovery. Mọi con số weather đi kèm CI và thay đổi AP thô.

**Không được nêu:**

- Không nêu luận điểm cho N = 0: ở lighting và compound phần lớn lợi ích không nhãn đến từ distillation (tỉ lệ replay 0,39 và 0,17), weather không xác định.
- Không nêu luận điểm cho các mức N khác ngoài 10 và 100, và không nêu như một phát biểu về lợi ích so với mô hình nguồn.
- Tỉ lệ trên 0,5 của một **phần thua** (N = 1.000) không phải bằng chứng cho luận điểm chính.
- Không kết luận ALDI++ về bản chất kém FT ở N lớn. Kết luận đúng là: với lượng update đã đăng ký trước, nó không còn lợi thế từ N = 1.000; vị trí crossover (100; 1.000] là của cấu hình này. Ở lighting N = 5.000 chưa có thí nghiệm cân bằng.
- Không nói "fine-tune dẫn trước" ở weather; N× ở weather chỉ nói lợi thế của ALDI++ mất đi.
- Không đọc N_eq ở N = 1.000 là ALDI++ dùng nhãn kém hiệu quả hơn FT.
- Không trình bày các luật 2026-11-21 như kiểm định xác nhận: chúng được viết sau khi đã thấy kết quả grid gốc.
- Phát biểu chỉ áp dụng cho bản triển khai lại này của ALDI++ dưới protocol này; phần lặp lại với phương pháp thứ hai (Adaptive Teacher) được trình bày ở mục 7.

### 5.12. Hạn chế cần nêu

1. **Số lần thấy ảnh có nhãn không cân bằng ở N lớn.** Luật T_run = max(T, 2N) được ghi ngày 2026-11-03, trước khi pilot schedule chốt số epoch của FT, và giả định FT chạy 2 epoch; pilot chốt FT ở E = 3 (2026-11-05) và luật run length không được sửa. Phần thua ở N ≥ 1.000 vì vậy lẫn với chênh lệch lượng huấn luyện có nhãn. Thí nghiệm cân bằng chỉ có ở N = 1.000, và nó không tách được số lượt ảnh có nhãn khỏi độ trễ của EMA teacher.
2. **Lợi thế ở N nhỏ phụ thuộc vào schedule FT.** FT dùng 500 update cố định nên overfit ở N ≤ 50. Một FT có số update tỉ lệ theo N có thể cũng thu hẹp khoảng cách như replay, nhưng thí nghiệm này chưa được chạy trong phạm vi RQ5 trên nhánh `main`.
3. **Bản triển khai lại, không phải code gốc** (xem mục 3.10).
4. **Bảng attribution theo từng ô chỉ dùng seed 0;** bảng tỉ lệ dùng 3 seed ở N = 10 và 100. Ở N = 1.000 với số update gốc, replay chỉ có seed 0; 3 seed chỉ có ở thí nghiệm cân bằng.
5. **Weather:** trừ N = 10 (+0,057, chủ yếu do FT overfit), mọi Δ đều nhỏ về AP tuyệt đối (|Δ| ≤ 0,014). Δ(0) = 0,0055 chỉ vừa qua ngưỡng 0,005, và ở N = 1.000 sau khi cân bằng không còn khác biệt có ý nghĩa với FT.
6. **CI giữa các bảng lệch nhau ở chữ số cuối** khi cùng một chênh lệch được tính trong các phép bootstrap khác nhau (ví dụ ALDI++ gốc − FT ở N = 1.000 trong `rq5_delta.csv` và trong `rq5_matched_passes.csv`); giá trị điểm thì trùng nhau.



## 6. Hướng 1 (nhánh alt-1) — điều gì quyết định lượng dữ liệu đích cần thiết

### 6.1. Câu hỏi và phạm vi

Phần chính của dự án đo ngưỡng dữ liệu đích theo **số ảnh có nhãn** N. Hướng 1 trong góp ý tiếp theo của giảng viên (2026-11-24) hỏi ba điều về chính đại lượng đó: N có phải đơn vị đúng không, việc chọn ảnh nào có quan trọng không, và cái giá trên source của từng cách dùng N ảnh là bao nhiêu. Mỗi ý thành một phân tích, mỗi phân tích một script trên nhánh `alt-1`:

| Ý | Câu hỏi | Script | Điều giảng viên dự đoán hoặc muốn biết |
|---|---|---|---|
| (a) Mật độ instance | ΔAP của một class giữa hai bậc liền nhau đi theo Δ(số instance của class đó) hay theo Δ(số ảnh)? | `scripts/analyze_instances.py` | Pool source có 13.170 pedestrian trên 9.804 ảnh (1,34 mỗi ảnh), pool lighting có 12.265 trên 18.015 ảnh (0,68 mỗi ảnh). Pedestrian ban đêm recover chậm nhất (0,46 ở N = 1.000) có thể một phần do ít nhãn hơn, chứ không chỉ do khó về hình ảnh. Nếu AP đi theo instance thì ngưỡng tính bằng số ảnh là artefact mật độ nhãn của BDD100K, và đại lượng chuyển được sang dataset khác là số instance mỗi class. |
| (b) Độ phân tán theo seed | SD giữa các seed lấy mẫu thay đổi thế nào theo N? | `scripts/analyze_seed_spread.py` | SD giảm như 1/√N nghĩa là chọn ảnh ngẫu nhiên đã gần tối ưu; SD chững lại (plateau) nghĩa là còn chỗ cho active selection. Đây là câu trả lời bằng số cho "vì sao không dùng active learning". |
| (c) Source retention | Đặt (recovery trên target, retention trên source) của từng cặp (phương pháp, N) thành một điểm; các điểm tạo thành mặt đánh đổi nào? | `scripts/analyze_retention.py` | ALDI++/replay thắng hẳn ở N nhỏ; ở N lớn FT thắng trên target nhưng thua trên source. |

**Vì sao hướng này chỉ mang tính mô tả.**

- Nhánh `alt-1` **không huấn luyện thêm model nào và không chấm lại run nào**. Cả ba phân tích chỉ đọc các kết quả đã chấm một lần trong `runs/local/{campaign,rq5,revision}/scored/` (354 bộ kết quả đã chấm) cùng annotation của tập train; ba thư mục `scored/` này được theo dõi trong git từ commit `407d60d`. Ba script được chạy ngày 2026-11-25, sau khi được duyệt. Không mở nhãn test hay val; script từ chối mọi file annotation không phải train. Việc chạy chỉ dùng CPU, một lần, với `--seed 0`.
- Luật đọc từng kết quả (khi nào một hệ số "trên 0", khi nào một độ dốc "phủ −1/2", cờ "floor rõ ràng cao hơn nhiễu", định nghĩa "trội hơn" và "đánh đổi") được viết trong `.agent/plans/active/2026-11-24-direction-1-analyses.md` và commit cùng code **trước khi** ba phân tích chạy trên dữ liệu thật. Nhưng luật được viết **sau khi** đã biết kết quả từng bậc của RQ1–RQ5. Vì vậy, theo mục 2026-11-25 của `.agent/DECISIONS.md` trên nhánh, **mọi cách đọc ở đây là mô tả, không phải kiểm định xác nhận**.
- `scripts/bdd_pipeline/` và `scripts/bdd_adapt/` không bị sửa. Code mới chỉ nằm trong ba file `scripts/analyze_*.py` và ba file test (86 unit test trên dữ liệu tổng hợp: 27 cho instance, 35 cho seed spread, 24 cho retention).

### 6.2. Dữ liệu và quy ước chung

- **Thuật ngữ trong mục này** (theo ghi chú kết quả của hướng 1): "class" là lớp, "full pool" là toàn pool, "replicate" là một lần lấy mẫu lại của bootstrap, "key" là reliable hoặc một trong bốn class.
- **Metric:** reliable mAP50:95 (trung bình AP của pedestrian, car, traffic light, traffic sign) trên final test; phân tích theo class dùng AP50:95 của bốn class này. Trung bình 10 class không được dùng. Mọi khoảng trong ngoặc vuông là khoảng tin cậy 95%.
- **Bootstrap:** mọi bộ kết quả dùng chung bootstrap seed 20261030 và 1.000 lần lấy lại ảnh test, trên cùng số ảnh test: compound 756, weather 933, lighting 4.869, source 2.650. Lần lấy lại thứ t vì vậy là cùng một tập ảnh test cho mọi run. Phân tích (a) và (c) dùng bootstrap của dự án, tức bootstrap phân cấp ở mục 3.8, mà ghi chú kết quả của hướng 1 gọi là "phân tầng" (lấy lại ảnh test, rút lại seed lấy mẫu có hoàn lại; khoảng percentile 95% trên các replicate xác định). Phân tích (b) là ngoại lệ: khoảng của SD, của nhiễu huấn luyện và của độ dốc được tính giải tích (χ², phân phối chuẩn), khoảng của mô hình phương sai lấy từ bootstrap tham số 1.000 lần.
- **Ladder fine-tune:** N = 10, 25, 50, 100, 250, 500, 1.000, và với lighting thêm 2.000, 5.000, 10.000; 3 seed lấy mẫu (0, 1, 2), subset lồng nhau theo seed. Full pool E = 3 có seed 0 và 1 (compound 1.738, weather 1.985, lighting 18.015 ảnh). Lịch cố định max(500 update, 3 epoch), LR 1e-3, batch 2; bậc N = 10 vì vậy chạy 500 update, khoảng 100 epoch trên 10 ảnh.
- **Recovery** = (mAP(N) − mAP(0)) / (mAP_ref − mAP(0)); không xác định khi mẫu số không lớn hơn 0,01 (ngưỡng chặt: bằng 0,01 cũng là không xác định). Một recovery được báo là "không xác định" khi hơn 5% số replicate có mẫu số không vượt quá 0,01.

Các mốc tham chiếu của reliable mAP (`retention_summary.json`). Source model trên source test đạt 0,3422; đây là mẫu số của retention.

| Shift | mAP(0) (source model) | Mốc FT toàn pool 3 epoch | Mẫu số E = 3 | Ceiling FT toàn pool 12 epoch | Mẫu số E = 12 | Replicate có mẫu số E = 12 không vượt 0,01 | Tỉ lệ kỳ vọng chính xác | Recovery E = 12 xác định |
|---|---|---|---|---|---|---|---|---|
| compound | 0,2194 | 0,2572 | 0,0378 | 0,2578 | 0,0384 | 0,0% | 0,0% | có |
| weather | 0,3201 | 0,3355 | 0,0154 | 0,3310 | 0,0109 | 33,8% | 33,3% | không |
| lighting | 0,2438 | 0,2960 | 0,0523 | 0,2989 | 0,0551 | 0,0% | 0,0% | có |

Mẫu số E = 12 của weather (0,0109) chỉ vừa vượt 0,01: 33,8% số replicate rút được có mẫu số không vượt quá ngưỡng (kỳ vọng chính xác, tính trên mọi cách rút lại seed mốc và mọi lần lấy lại test, là 33,3%). Vì vậy recovery của weather so với ceiling 12 epoch **không xác định**, và kết luận này không phụ thuộc seed của bootstrap. Con số 338/1.000 là của lần rút bootstrap trong phân tích này; đường recovery ở mục 4 đếm 339/1.000 và bảng mẫu số ở mục 4.3 đếm 330/1.000, vì mỗi phân tích rút lại seed riêng. Ở mọi bảng dưới đây weather được báo kèm thay đổi thô (AP) và khoảng tin cậy.

### 6.3. Tóm tắt kết quả

| Ý của giảng viên | Kết quả, đọc theo luật đã ghi |
|---|---|
| (a) Instance hay ảnh | Mật độ khớp chính xác số của giảng viên. Phép đọc chính (`within`: cùng shift, cùng class, cùng bước ảnh, chỉ khác seed) **không phát hiện tác động của instance ở cùng bước ảnh**: +0,0055 [−0,0017; +0,0143] AP mỗi đơn vị Δln(instance). Độ nhạy thấp, nên điều này không loại trừ tác động của mật độ. Con số 0,46 tính so với ceiling full-pool 3 epoch (18.015 ảnh); so với ceiling matched-pool 3 epoch (1.738 ảnh) là 0,75 [0,56; 1,03], gần weather 0,85 [0,62; 1,07] (compound không xác định). Thứ tự giữa các class phụ thuộc ceiling: theo ceiling 12 epoch, traffic light mới chậm nhất ở lighting. |
| (b) SD theo N | Compound giảm phù hợp với −1/2 (độ dốc −0,65 [−0,96; −0,34]); weather giảm nhanh hơn (−0,87 [−1,18; −0,56]); lighting chững lại (−0,14 [−0,33; +0,04]) nhưng ở mức rất thấp ngay từ N = 10. Theo luật, floor của cả ba shift **không rõ ràng cao hơn nhiễu huấn luyện**. Floor của lighting (khoảng 0,03 đơn vị recovery) gấp khoảng 4 lần ước lượng điểm của nhiễu huấn luyện gộp, nhưng dữ liệu chưa phân biệt được. SD trên các subset ngẫu nhiên không cho biết active selection đạt được tới đâu. |
| (c) Retention | Khớp với dự đoán, ở mức mô tả. Ở N = 10 và 100, ALDI++ và replay **trội hơn** FT ở cả ba shift (cao hơn cả target lẫn retention). Ở N = 1.000 (và lighting N = 5.000) là **đánh đổi**: FT cao hơn trên target, ALDI++/replay giữ source tốt hơn. Retention cao của ALDI++ đến từ việc ôn lại ảnh source (replay giữ source ngang ALDI++), không phải từ adaptation. |

### 6.4. Phân tích (a): mức tăng AP đi theo số instance hay số ảnh

#### 6.4.1. Mật độ instance trong pool train

Số instance được đếm từ annotation train sau bước làm sạch nhãn chung của pipeline (`sanitize_labels`), tức đúng những box mà model nhìn thấy lúc train (`instance_pool_density.csv`).

| Pool | Class | Số ảnh | Số instance | Instance mỗi ảnh | Số ảnh có class đó |
|---|---|---|---|---|---|
| source | pedestrian | 9.804 | 13.170 | 1,34 | 3.476 |
| source | car | 9.804 | 109.545 | 11,17 | 9.713 |
| source | traffic light | 9.804 | 20.606 | 2,10 | 4.362 |
| source | traffic sign | 9.804 | 34.675 | 3,54 | 8.062 |
| compound | pedestrian | 1.738 | 980 | 0,56 | 346 |
| compound | car | 1.738 | 15.136 | 8,71 | 1.723 |
| compound | traffic light | 1.738 | 5.812 | 3,34 | 1.264 |
| compound | traffic sign | 1.738 | 5.159 | 2,97 | 1.376 |
| weather | pedestrian | 1.985 | 3.249 | 1,64 | 763 |
| weather | car | 1.985 | 19.707 | 9,93 | 1.969 |
| weather | traffic light | 1.985 | 5.957 | 3,00 | 1.169 |
| weather | traffic sign | 1.985 | 6.482 | 3,27 | 1.587 |
| lighting | pedestrian | 18.015 | 12.265 | 0,68 | 3.553 |
| lighting | car | 18.015 | 165.378 | 9,18 | 17.753 |
| lighting | traffic light | 18.015 | 53.397 | 2,96 | 11.710 |
| lighting | traffic sign | 18.015 | 58.543 | 3,25 | 14.708 |

Hai con số của giảng viên khớp chính xác, kể cả sau bước làm sạch nhãn: source 13.170 / 9.804 = 1,34 và lighting 12.265 / 18.015 = 0,68 pedestrian mỗi ảnh. Compound còn thưa pedestrian hơn lighting (0,56), còn weather dày hơn cả source (1,64). Car có mặt ở khoảng 99% số ảnh và traffic sign ở khoảng 80%, trong khi pedestrian chỉ có ở một phần nhỏ số ảnh.

#### 6.4.2. Số instance và recovery từng class dọc ladder

Ba bảng dưới lấy từ `instance_recovery.csv`. Mỗi ô ghi **số instance trung bình của class trong subset (trung bình 3 seed; full pool: 2 seed) / AP trung bình theo seed / recovery so với mốc FT toàn pool 3 epoch của chính class đó**. Recovery ở đây là ước lượng điểm theo trung bình seed, không kèm khoảng tin cậy (khoảng tin cậy theo class nằm trong `docs/results/campaign/recovery_points.csv`, xem 6.4.6). Hai cột có ước lượng điểm ở đây nhưng **không trích dẫn được** theo luật 5% của mục 4.8: pedestrian của compound (120/1.000 lần bootstrap không xác định) và traffic light của weather (105/1.000); chúng chỉ được in để đi cùng số instance. Subset của từng run được dựng lại bằng chính lệnh mà code train dùng, nên số instance là số instance trong đúng các ảnh run đó đã học. Số đếm theo từng seed nằm trong `instance_counts.csv`.

**Compound** (pool 1.738 ảnh):

| N (ảnh) | pedestrian | car | traffic light | traffic sign |
|---|---|---|---|---|
| N = 0 (source model) | 0 / 0,1541 / 0 | 0 / 0,3136 / 0 | 0 / 0,1176 / 0 | 0 / 0,2923 / 0 |
| 10 | 1,0 / 0,0900 / −3,62 | 89,0 / 0,2666 / −0,74 | 35,0 / 0,0740 / −1,36 | 32,3 / 0,2455 / −1,23 |
| 25 | 2,7 / 0,0965 / −3,25 | 209,0 / 0,2930 / −0,33 | 80,3 / 0,0904 / −0,85 | 77,0 / 0,2614 / −0,81 |
| 50 | 19,7 / 0,1209 / −1,87 | 427,0 / 0,3110 / −0,04 | 165,7 / 0,1096 / −0,25 | 149,0 / 0,2813 / −0,29 |
| 100 | 53,3 / 0,1380 / −0,90 | 882,7 / 0,3337 / +0,32 | 307,7 / 0,1211 / +0,11 | 296,7 / 0,2987 / +0,17 |
| 250 | 128,3 / 0,1546 / +0,03 | 2.112,0 / 0,3524 / +0,61 | 814,7 / 0,1344 / +0,52 | 747,0 / 0,3150 / +0,60 |
| 500 | 262,0 / 0,1594 / +0,30 | 4.291,3 / 0,3608 / +0,74 | 1.681,3 / 0,1394 / +0,68 | 1.558,0 / 0,3177 / +0,67 |
| 1.000 | 529,3 / 0,1694 / +0,87 | 8.696,0 / 0,3697 / +0,88 | 3.356,3 / 0,1460 / +0,88 | 2.983,0 / 0,3235 / +0,82 |
| full pool (1.738) | 980,0 / 0,1718 / +1,00 | 15.136,0 / 0,3771 / +1,00 | 5.812,0 / 0,1497 / +1,00 | 5.159,0 / 0,3304 / +1,00 |

**Weather** (pool 1.985 ảnh). Traffic sign không có recovery: mức tăng của mốc tham chiếu là 0,0089, không vượt 0,01, nên CSV chỉ ghi chú "undefined: ceiling gain 0.0089 <= 0.01" cho class này (AP trong bảng lấy từ `seed_spread.csv` và `seed_spread_floor.csv`; số instance theo từng seed nằm trong `instance_counts.csv`). Mẫu số của các class còn lại cũng nhỏ (xem bảng mẫu số ở 6.5.1), nên recovery của weather ở N nhỏ có giá trị tuyệt đối rất lớn.

| N (ảnh) | pedestrian | car | traffic light | traffic sign |
|---|---|---|---|---|
| N = 0 (source model) | 0 / 0,2821 / 0 | 0 / 0,4651 / 0 | 0 / 0,2232 / 0 | 0 / 0,3099 / không xác định |
| 10 | 10,0 / 0,2186 / −2,93 | 94,0 / 0,4183 / −2,59 | 26,0 / 0,1761 / −3,59 | – / 0,2506 / không xác định |
| 25 | 49,3 / 0,2436 / −1,78 | 255,3 / 0,4372 / −1,55 | 75,3 / 0,1937 / −2,25 | – / 0,2664 / không xác định |
| 50 | 106,0 / 0,2618 / −0,94 | 498,7 / 0,4468 / −1,02 | 150,7 / 0,2055 / −1,35 | – / 0,2803 / không xác định |
| 100 | 202,3 / 0,2754 / −0,31 | 995,7 / 0,4627 / −0,13 | 320,0 / 0,2203 / −0,22 | – / 0,2959 / không xác định |
| 250 | 494,0 / 0,2885 / +0,29 | 2.503,0 / 0,4724 / +0,40 | 817,3 / 0,2272 / +0,30 | – / 0,3062 / không xác định |
| 500 | 861,0 / 0,2954 / +0,61 | 5.011,0 / 0,4779 / +0,70 | 1.549,0 / 0,2282 / +0,38 | – / 0,3101 / không xác định |
| 1.000 | 1.674,0 / 0,3000 / +0,82 | 9.923,0 / 0,4799 / +0,82 | 3.000,3 / 0,2335 / +0,78 | – / 0,3143 / không xác định |
| full pool (1.985) | 3.249,0 / 0,3038 / +1,00 | 19.707,0 / 0,4832 / +1,00 | 5.957,0 / 0,2363 / +1,00 | 6.482,0 / 0,3188 / không xác định |

**Lighting** (pool 18.015 ảnh):

| N (ảnh) | pedestrian | car | traffic light | traffic sign |
|---|---|---|---|---|
| N = 0 (source model) | 0 / 0,2157 / 0 | 0 / 0,3326 / 0 | 0 / 0,1321 / 0 | 0 / 0,2948 / 0 |
| 10 | 5,0 / 0,1529 / −1,69 | 94,7 / 0,2677 / −0,94 | 15,3 / 0,0814 / −1,01 | 31,3 / 0,2285 / −1,25 |
| 25 | 20,3 / 0,1656 / −1,35 | 239,7 / 0,2905 / −0,61 | 68,7 / 0,0995 / −0,65 | 89,3 / 0,2573 / −0,71 |
| 50 | 38,0 / 0,1841 / −0,85 | 473,7 / 0,3175 / −0,22 | 158,3 / 0,1188 / −0,27 | 167,0 / 0,2788 / −0,30 |
| 100 | 80,7 / 0,2041 / −0,31 | 934,3 / 0,3396 / +0,10 | 286,7 / 0,1354 / +0,06 | 311,3 / 0,2986 / +0,07 |
| 250 | 200,7 / 0,2215 / +0,16 | 2.269,0 / 0,3591 / +0,39 | 733,3 / 0,1487 / +0,33 | 811,7 / 0,3142 / +0,37 |
| 500 | 368,7 / 0,2276 / +0,32 | 4.584,3 / 0,3658 / +0,48 | 1.486,3 / 0,1534 / +0,43 | 1.601,3 / 0,3195 / +0,47 |
| 1.000 | 723,7 / 0,2327 / +0,46 | 9.135,0 / 0,3742 / +0,60 | 2.959,7 / 0,1578 / +0,51 | 3.255,3 / 0,3258 / +0,58 |
| 2.000 | 1.414,0 / 0,2385 / +0,62 | 18.251,0 / 0,3807 / +0,70 | 6.001,7 / 0,1644 / +0,64 | 6.508,7 / 0,3294 / +0,65 |
| 5.000 | 3.402,7 / 0,2435 / +0,75 | 45.570,0 / 0,3900 / +0,83 | 14.878,7 / 0,1718 / +0,79 | 16.169,7 / 0,3379 / +0,81 |
| 10.000 | 6.886,7 / 0,2478 / +0,87 | 91.490,7 / 0,3974 / +0,94 | 29.538,3 / 0,1771 / +0,90 | 32.481,3 / 0,3432 / +0,91 |
| full pool (18.015) | 12.265,0 / 0,2527 / +1,00 | 165.378,0 / 0,4015 / +1,00 | 53.397,0 / 0,1822 / +1,00 | 58.543,0 / 0,3478 / +1,00 |

Hình `instance_recovery.png` vẽ các đường này theo hai trục: hàng trên là số ảnh, hàng dưới là số instance của class. Ở lighting N = 1.000, pedestrian có trung bình 723,7 instance và recovery 0,46; car có 9.135,0 instance và recovery 0,60. Recovery trên trục instance vẫn tính so với mốc full-pool 3 epoch riêng của từng shift, nên so sánh giữa các shift trên trục này mang cùng giới hạn như ở 6.4.6.

#### 6.4.3. Thiết kế: quan sát và các đặc tả hồi quy

- **Quan sát.** Với mỗi shift và seed lấy mẫu, các bậc tạo thành một chuỗi: N = 0, các bậc ladder, rồi full pool (chỉ seed 0 và 1 có full pool). Một quan sát là một cặp bậc liền nhau nhân với một class: ΔAP = AP(bậc sau) − AP(bậc trước), Δln N = ln(N_sau / N_trước), Δln I = ln(I_sau / I_trước), với I là số instance của class đó.
- **Bước từ N = 0 lên bậc đầu được ghi lại nhưng không đưa vào hồi quy**, vì Δln I không xác định khi xuất phát từ 0 và vì bậc N = 10 bị chi phối bởi negative transfer dưới sàn 500 update.
- **Dạng log bỏ 1 quan sát** có số instance ban đầu bằng 0: pedestrian ở compound, seed 2, bước 10 → 25 (0 → 2 instance). Còn 275 trên 276 quan sát.

Số bước theo shift và seed (`instance_transitions.csv`):

| Shift | Bước của seed 0 | seed 1 | seed 2 | Tổng số bước | Quan sát (× 4 class) | Bước 0 → bậc đầu (không vào hồi quy) |
|---|---|---|---|---|---|---|
| compound | 7 | 7 | 6 | 20 | 80 | 3 |
| weather | 7 | 7 | 6 | 20 | 80 | 3 |
| lighting | 10 | 10 | 9 | 29 | 116 | 3 |
| tổng |  |  |  | 69 | 276 | 9 |

| Đặc tả | Mô hình | Hỏi gì |
|---|---|---|
| `images` | ΔAP ~ 1 + x_N | Chỉ theo ảnh |
| `instances` | ΔAP ~ 1 + x_I | Chỉ theo instance |
| `both` | ΔAP ~ 1 + x_I + x_N | Hồi quy giảng viên đề xuất |
| `both+class` | ΔAP ~ class + x_I + x_N | Như trên, có intercept riêng cho mỗi class |
| `within` | ΔAP ~ ô + x_I, với ô = shift × class × bước | Ở cùng một bước ảnh, seed nào rút được nhiều instance hơn thì có tăng nhiều AP hơn không? |
| `both` theo class | ΔAP ~ 1 + x_I + x_N, từng class riêng | Bản theo class |

Dạng log dùng x_I = Δln I và x_N = Δln N; dạng thô dùng x_I = ΔI và x_N = ΔN. Khoảng tin cậy: cùng bootstrap đó, 1.000 lần (lấy lại ảnh test, rút lại seed theo cả chuỗi); không replicate nào không xác định.

**Vì sao `within` là phép đọc chính.** Subset lồng nhau giữ mật độ của một class gần như không đổi dọc một chuỗi, nên trong kỳ vọng Δln I ≈ Δln N. Trên dữ liệu thật hai biến chỉ tương quan 0,44 (VIF 1,2): Δln N gần như cố định theo bước, còn Δln I dao động do nhiễu lấy mẫu ở các bậc nhỏ, nơi có ít instance, nhất là pedestrian. Phần lệch giữa hai biến vì vậy trùng với vị trí trên ladder; một đặc tả gộp mà thấy instance "giải thích tốt hơn" có thể chỉ phản ánh việc ΔAP ở bậc nhỏ khác ΔAP ở bậc lớn. Vấn đề là **gây nhiễu, không phải đa cộng tuyến**. `within` giữ cố định shift, class và bước ảnh, nên chỉ còn khác biệt giữa các seed ở cùng một bước.

**Luật đọc** (hệ số x_I của `within`, dạng log): khoảng tin cậy trên 0 → "ở cùng bước ảnh, nhiều instance hơn cho class đó nhiều AP hơn"; phủ 0 → "không phát hiện tác động của instance ở cùng bước ảnh"; dưới 0 → "ở cùng bước ảnh, nhiều instance hơn đi kèm mức tăng AP thấp hơn" (giả thuyết mật độ không được ủng hộ). Các đặc tả gộp, VIF và RMSE bỏ-một-shift được báo bên cạnh, không kèm kết luận.

#### 6.4.4. Kết quả hồi quy

Dạng log (`instance_regression.csv`; hệ số tính bằng AP mỗi đơn vị Δln):

| Đặc tả | Quan sát | Hệ số instance [CI 95%] | Hệ số ảnh [CI 95%] | Hệ số chuẩn hóa instance | Hệ số chuẩn hóa ảnh | R² | Tương quan hai biến | VIF | RMSE bỏ-một-shift |
|---|---|---|---|---|---|---|---|---|---|
| images | 275 | – | +0,0242 [+0,0180; +0,0299] | – | +0,34 | 0,117 | – | – | 0,0075 |
| instances | 275 | +0,0116 [+0,0093; +0,0141] | – | +0,43 | – | 0,184 | – | – | 0,0073 |
| both | 275 | +0,0094 [+0,0049; +0,0128] | +0,0135 [+0,0072; +0,0207] | +0,35 | +0,19 | 0,214 | 0,44 | 1,2 | 0,0072 |
| both+class | 275 | +0,0099 [+0,0056; +0,0132] | +0,0129 [+0,0063; +0,0198] | +0,36 | +0,18 | 0,241 | 0,44 | 1,2 | 0,0071 |
| within | 275 | +0,0055 [−0,0017; +0,0143] | – | +0,26 | – | 0,067 (within) | – | – | – |
| both, pedestrian | 68 | +0,0107 [+0,0056; +0,0148] | +0,0105 [−0,0058; +0,0258] | +0,57 | +0,13 | 0,366 | 0,19 | 1,0 | 0,0072 |
| both, car | 69 | −0,0035 [−0,0357; +0,0165] | +0,0335 [+0,0085; +0,0615] | −0,06 | +0,47 | 0,181 | 0,84 | 3,4 | 0,0078 |
| both, traffic light | 69 | +0,0113 [+0,0011; +0,0257] | +0,0034 [−0,0223; +0,0247] | +0,42 | +0,05 | 0,213 | 0,65 | 1,7 | 0,0068 |
| both, traffic sign | 69 | +0,0024 [−0,0145; +0,0153] | +0,0241 [+0,0074; +0,0469] | +0,06 | +0,35 | 0,162 | 0,75 | 2,3 | 0,0071 |

Dạng thô (hệ số tính bằng AP mỗi instance hoặc mỗi ảnh). Dạng này có within-R² 0,002 và VIF theo class tới hàng nghìn, nên **không dùng để đọc**; bảng chỉ để đầy đủ:

| Đặc tả | Quan sát | Hệ số instance [CI 95%] | Hệ số ảnh [CI 95%] | Hệ số chuẩn hóa instance | Hệ số chuẩn hóa ảnh | R² | Tương quan hai biến | VIF | RMSE bỏ-một-shift |
|---|---|---|---|---|---|---|---|---|---|
| images | 276 | – | −1,62e−06 [−2,34e−06; −1,36e−06] | – | −0,35 | 0,121 | – | – | 0,0288 |
| instances | 276 | −2,10e−07 [−2,90e−07; −1,76e−07] | – | −0,24 | – | 0,058 | – | – | 0,0183 |
| both | 276 | 4,46e−08 [1,83e−08; 8,11e−08] | −1,80e−06 [−2,57e−06; −1,48e−06] | +0,05 | −0,39 | 0,122 | 0,7551 | 2,3 | 0,0288 |
| both+class | 276 | −2,04e−08 [−5,95e−08; 1,46e−08] | −1,54e−06 [−2,13e−06; −1,17e−06] | −0,02 | −0,33 | 0,140 | 0,7867 | 2,6 | 0,0288 |
| within | 276 | 2,52e−06 [−1,22e−06; 2,08e−05] | – | +0,05 | – | 0,002 (within) | – | – | – |
| both, pedestrian | 69 | −8,97e−06 [−1,49e−05; −3,86e−06] | 4,21e−06 [8,36e−07; 8,16e−06] | −1,19 | +0,82 | 0,160 | 0,9870 | 38,8 | 0,0330 |
| both, car | 69 | −7,20e−06 [−1,55e−05; −2,16e−06] | 6,45e−05 [1,81e−05; 1,40e−04] | −14,21 | +13,83 | 0,186 | 0,9999 | 5.090,4 | 0,0304 |
| both, traffic light | 69 | −1,06e−05 [−1,72e−05; −3,10e−06] | 3,00e−05 [7,93e−06; 4,97e−05] | −7,56 | +7,25 | 0,115 | 0,9998 | 2.686,5 | 0,0271 |
| both, traffic sign | 69 | 1,46e−05 [3,79e−06; 3,36e−05] | −4,93e−05 [−1,11e−04; −1,41e−05] | +10,64 | −11,00 | 0,158 | 0,9999 | 4.273,1 | 0,0266 |

#### 6.4.5. Cách đọc

- **Theo luật đã ghi:** khoảng tin cậy của hệ số `within` là [−0,0017; +0,0143], phủ 0, nên kết luận là **"không phát hiện tác động của instance ở cùng bước ảnh"**. Cận trên +0,0143 nghĩa là: ở cùng một bước ảnh, gấp đôi số instance của một class (Δln = 0,69) đi kèm tối đa khoảng +0,010 AP cho class đó. Phép đọc này gộp bốn class và chỉ dựa vào khác biệt giữa 3 seed, nên độ nhạy thấp; nó không loại trừ được tác động của mật độ.
- **Mô tả thêm, không có kết luận:** trong các đặc tả gộp, mô hình theo instance có R² 0,184 và RMSE bỏ-một-shift 0,0073; mô hình theo ảnh có 0,117 và 0,0075. Theo từng class, khoảng tin cậy của hệ số Δln(instance) nằm trên 0 ở pedestrian (+0,0107) và traffic light (+0,0113), còn khoảng của hệ số Δln(ảnh) nằm trên 0 ở car (+0,0335) và traffic sign (+0,0241). Hai hệ số của cùng một class không được so sánh trực tiếp (pedestrian: +0,0107 và +0,0105), nên **không nói class nào "đi theo" biến nào**. Với car và traffic sign, Δln(instance) bám sát Δln(ảnh) (tương quan 0,84 và 0,75, so với 0,19 ở pedestrian), nên hệ số tách riêng của hai class này kém tin cậy. Mọi đặc tả gộp đều lẫn với vị trí trên ladder.

#### 6.4.6. Về con số 0,46 của pedestrian ban đêm

Recovery theo class ở N = 1.000 so với bốn ceiling (`docs/results/campaign/recovery_points.csv`; trong ngoặc là số replicate không xác định khi khác 0). Với compound, pool đầy đủ chính là 1.738 ảnh nên hai cột full-pool và matched-pool trùng nhau.

| Shift | Class | Ceiling full-pool E = 3 | Ceiling matched-pool E = 3 (1.738 ảnh) | Ceiling full-pool E = 12 | Ceiling matched-pool E = 12 (1.738 ảnh) |
|---|---|---|---|---|---|
| lighting | pedestrian | 0,46 [0,35; 0,56] | 0,75 [0,56; 1,03] | 0,54 [0,40; 0,69] | 0,90 [0,67; 1,20] (1/1.000 không xác định) |
| lighting | car | 0,60 [0,58; 0,62] | 0,87 [0,84; 0,91] | 0,57 [0,55; 0,59] | 0,96 [0,91; 1,01] |
| lighting | traffic light | 0,51 [0,46; 0,55] | 0,85 [0,78; 0,90] | 0,44 [0,41; 0,48] | 0,76 [0,69; 0,82] |
| lighting | traffic sign | 0,58 [0,54; 0,62] | 0,89 [0,84; 0,93] | 0,53 [0,49; 0,57] | 0,99 [0,89; 1,11] |
| weather | pedestrian | 0,82 [0,62; 1,03] (5/1.000 không xác định) | 0,85 [0,62; 1,07] (8/1.000 không xác định) | không xác định (142/1.000) | không xác định (251/1.000) |
| weather | car | 0,82 [0,70; 0,93] | 0,85 [0,70; 0,99] | 1,01 [0,84; 1,21] (3/1.000 không xác định) | 1,04 [0,85; 1,27] (13/1.000 không xác định) |
| weather | traffic light | không xác định (105/1.000) | không xác định (284/1.000) | không xác định (ceiling gain 0,0099 ≤ 0,01) | không xác định (416/1.000) |
| weather | traffic sign | không xác định (ceiling gain 0,0089 ≤ 0,01) | không xác định (ceiling gain 0,0073 ≤ 0,01) | không xác định (ceiling gain 0,0036 ≤ 0,01) | không xác định (ceiling gain 0,0006 ≤ 0,01) |
| compound | pedestrian | không xác định (120/1.000) | không xác định (120/1.000) | không xác định (130/1.000) | không xác định (130/1.000) |
| compound | car | 0,88 [0,84; 0,92] | 0,88 [0,84; 0,92] | 0,91 [0,86; 0,97] | 0,91 [0,86; 0,97] |
| compound | traffic light | 0,88 [0,77; 0,97] | 0,88 [0,77; 0,97] | 0,81 [0,68; 0,93] | 0,81 [0,68; 0,93] |
| compound | traffic sign | 0,82 [0,74; 0,91] | 0,82 [0,74; 0,91] | 0,77 [0,67; 0,90] | 0,77 [0,67; 0,90] |

- 0,46 [0,35; 0,56] là recovery của pedestrian ban đêm ở N = 1.000 so với ceiling full-pool 3 epoch, tức model train trên toàn bộ 18.015 ảnh lighting.
- So với ceiling matched-pool 3 epoch (1.738 ảnh, chuẩn so sánh giữa các shift của RQ4), cùng các run đó đạt 0,75 [0,56; 1,03], gần weather 0,85 [0,62; 1,07] (8/1.000 replicate không xác định). Ô của compound không xác định: 120/1.000 replicate có mẫu số không vượt quá 0,01.
- Phần lớn khoảng cách về mức (0,46 so với 0,75) vì vậy đến từ việc ceiling của lighting được train trên một pool lớn gấp khoảng 10 lần. Nhưng với ceiling matched-pool 3 epoch, pedestrian vẫn thấp nhất trong các class của lighting (car 0,87, traffic light 0,85, traffic sign 0,89; các khoảng tin cậy chồng nhau).
- **Thứ tự giữa các class phụ thuộc ceiling.** Theo ceiling 12 epoch, pedestrian ban đêm là 0,54 [0,40; 0,69] (full pool) và 0,90 [0,67; 1,20] (matched pool), còn traffic light mới là class chậm nhất ở lighting (0,44 và 0,76). Hai ceiling được đặt cạnh nhau, không chọn cái nào là đúng hơn.
- Phép so sánh ceiling không kiểm tra mật độ instance. Phần chênh còn lại giữa lighting 0,75 (0,68 pedestrian mỗi ảnh) và weather 0,85 (1,64 mỗi ảnh) đi đúng chiều giả thuyết mật độ, nhưng các khoảng tin cậy chồng nhau, nên không đủ để kết luận.

**Kết luận cho câu hỏi của giảng viên:** dữ liệu hiện có **chưa đủ** để nói ngưỡng tính theo ảnh là một artefact mật độ của BDD100K, và cũng không loại trừ được điều đó.

### 6.5. Phân tích (b): độ phân tán giữa các seed theo N

#### 6.5.1. Cách tính

- **SD theo bậc:** với mỗi shift, mỗi key (reliable và bốn class) và mỗi bậc ladder, tính SD mẫu của AP giữa 3 seed lấy mẫu (ν = 2 bậc tự do). Khoảng 95% lấy từ phân phối χ². Mỗi hàng có thêm SD theo đơn vị recovery (SD chia cho mẫu số E = 3, chỉ tính khi mẫu số lớn hơn 0,01) và hệ số pool hữu hạn fpc = (M − N)/(M − 1), với M là kích thước pool.
- **Nhiễu huấn luyện:** hai run full pool E = 3 (seed 0 và 1) train trên cùng một tập ảnh, nên SD giữa chúng (ν = 1) chỉ là nhiễu huấn luyện (thứ tự ảnh, phép lật ảnh, tính không tất định của GPU). Bản gộp ba shift lấy trung bình các phương sai, ν = 3.
- **Luật lũy thừa:** ln s = a + b · ln N, bình phương tối thiểu có trọng số trên các bậc ladder (không gồm full pool), có hiệu chỉnh độ lệch của ln s. Hai cờ: độ dốc phủ −1/2, và độ dốc dưới 0 (cận trên dưới 0).
- **Hiệu chỉnh pool hữu hạn (`power_fpc`, phép đọc chính):** các subset được rút không hoàn lại từ một pool hữu hạn, nên với chọn ngẫu nhiên thuần s ∝ √(fpc/N) chứ không phải 1/√N; ở các bậc chiếm phần lớn pool, độ dốc chưa hiệu chỉnh của chọn ngẫu nhiên thuần đã là khoảng −0,54 đến −0,58 trên các ladder này. `power_fpc` trừ ½ ln(fpc) khỏi biến phụ thuộc, nên chọn ngẫu nhiên thuần cho đúng −1/2. Bản `power` không hiệu chỉnh (đúng dạng 1/√N trong góp ý) được giữ để tham khảo.
- **Mô hình phương sai có floor** (chỉ fit theo từng shift): s² = σ²_floor + c · (1/N − 1/M). N* = 1 / (σ²/c + 1/M) là ngân sách tại đó hai phần bằng nhau, chỉ tính khi σ² > 0 và c > 0. Khoảng tin cậy từ bootstrap tham số 1.000 lần. Cờ "floor rõ ràng cao hơn nhiễu" bật khi cận dưới của σ_floor cao hơn cận trên của SD nhiễu huấn luyện gộp.
- **Luật đọc:** độ dốc `power_fpc` phủ −1/2 và nằm dưới 0 → SD giảm đúng như khi lấy trung bình trên các ảnh rút ngẫu nhiên. Floor ở mức nhiễu huấn luyện → phần phân tán còn lại ở N lớn là nhiễu huấn luyện, mà không cách chọn ảnh nào loại được. Floor rõ ràng cao hơn nhiễu → còn một phần phân tán phụ thuộc subset, tức còn chỗ cho việc chọn ảnh.

Mẫu số E = 3 dùng để đổi SD sang đơn vị recovery (`seed_spread.csv`, cột `recovery_denominator`); weather traffic sign (0,0089) không vượt 0,01 nên không có SD theo đơn vị recovery:

| Shift | reliable | pedestrian | car | traffic light | traffic sign |
|---|---|---|---|---|---|
| compound | 0,0378 | 0,0177 | 0,0634 | 0,0321 | 0,0381 |
| weather | 0,0154 | 0,0217 | 0,0181 | 0,0131 | 0,0089 |
| lighting | 0,0523 | 0,0371 | 0,0689 | 0,0501 | 0,0530 |

#### 6.5.2. SD của reliable mAP theo bậc

| Shift | N | mAP trung bình 3 seed | SD (×10⁻³) | CI 95% của SD (×10⁻³) | SD theo đơn vị recovery E = 3 | fpc |
|---|---|---|---|---|---|---|
| compound | 10 | 0,1690 | 5,67 | [2,95; 35,65] | 0,150 | 0,9948 |
| compound | 25 | 0,1853 | 4,36 | [2,27; 27,41] | 0,115 | 0,9862 |
| compound | 50 | 0,2057 | 2,47 | [1,29; 15,54] | 0,065 | 0,9718 |
| compound | 100 | 0,2229 | 3,02 | [1,57; 18,97] | 0,080 | 0,9430 |
| compound | 250 | 0,2391 | 0,47 | [0,25; 2,98] | 0,013 | 0,8566 |
| compound | 500 | 0,2443 | 0,51 | [0,27; 3,21] | 0,014 | 0,7127 |
| compound | 1.000 | 0,2522 | 0,23 | [0,12; 1,42] | 0,006 | 0,4249 |
| weather | 10 | 0,2659 | 10,61 | [5,52; 66,67] | 0,687 | 0,9955 |
| weather | 25 | 0,2852 | 8,86 | [4,61; 55,69] | 0,574 | 0,9879 |
| weather | 50 | 0,2986 | 4,97 | [2,59; 31,27] | 0,322 | 0,9753 |
| weather | 100 | 0,3136 | 5,12 | [2,67; 32,21] | 0,332 | 0,9501 |
| weather | 250 | 0,3236 | 1,30 | [0,68; 8,15] | 0,084 | 0,8745 |
| weather | 500 | 0,3279 | 0,27 | [0,14; 1,68] | 0,017 | 0,7485 |
| weather | 1.000 | 0,3319 | 0,22 | [0,11; 1,38] | 0,014 | 0,4965 |
| lighting | 10 | 0,1826 | 1,19 | [0,62; 7,48] | 0,023 | 0,9995 |
| lighting | 25 | 0,2032 | 1,28 | [0,67; 8,04] | 0,024 | 0,9987 |
| lighting | 50 | 0,2248 | 3,32 | [1,73; 20,85] | 0,064 | 0,9973 |
| lighting | 100 | 0,2444 | 1,74 | [0,91; 10,97] | 0,033 | 0,9945 |
| lighting | 250 | 0,2609 | 1,98 | [1,03; 12,44] | 0,038 | 0,9862 |
| lighting | 500 | 0,2666 | 0,96 | [0,50; 6,04] | 0,018 | 0,9723 |
| lighting | 1.000 | 0,2726 | 0,63 | [0,33; 3,94] | 0,012 | 0,9445 |
| lighting | 2.000 | 0,2783 | 1,00 | [0,52; 6,31] | 0,019 | 0,8890 |
| lighting | 5.000 | 0,2858 | 0,78 | [0,41; 4,93] | 0,015 | 0,7225 |
| lighting | 10.000 | 0,2914 | 0,39 | [0,20; 2,45] | 0,007 | 0,4449 |

Ở N = 10, SD là 5,67 ×10⁻³ ở compound (0,150 đơn vị recovery), 10,61 ×10⁻³ ở weather (0,687) và chỉ 1,19 ×10⁻³ ở lighting (0,023). Ở N = 1.000, SD còn 0,23 ×10⁻³ ở compound và 0,22 ×10⁻³ ở weather. Với ν = 2, khoảng tin cậy của từng SD rất rộng.

#### 6.5.3. SD theo class

Đơn vị ×10⁻³ AP; trong ngoặc là SD theo đơn vị recovery E = 3 của class đó.

**Compound:**

| N | pedestrian | car | traffic light | traffic sign |
|---|---|---|---|---|
| 10 | 15,18 (0,857) | 5,41 (0,085) | 3,94 (0,123) | 7,04 (0,185) |
| 25 | 18,00 (1,017) | 4,87 (0,077) | 2,18 (0,068) | 3,78 (0,099) |
| 50 | 11,42 (0,645) | 4,58 (0,072) | 5,21 (0,162) | 2,25 (0,059) |
| 100 | 8,46 (0,477) | 2,96 (0,047) | 8,17 (0,254) | 2,37 (0,062) |
| 250 | 2,75 (0,155) | 1,31 (0,021) | 0,34 (0,010) | 2,02 (0,053) |
| 500 | 1,93 (0,109) | 0,74 (0,012) | 1,78 (0,055) | 0,29 (0,008) |
| 1.000 | 2,01 (0,113) | 1,45 (0,023) | 0,77 (0,024) | 1,13 (0,030) |

**Weather** (traffic sign không có đơn vị recovery):

| N | pedestrian | car | traffic light | traffic sign |
|---|---|---|---|---|
| 10 | 12,81 (0,591) | 7,01 (0,388) | 17,31 (1,320) | 7,82 (–) |
| 25 | 11,53 (0,532) | 8,86 (0,490) | 6,53 (0,498) | 12,52 (–) |
| 50 | 7,94 (0,366) | 6,37 (0,352) | 4,02 (0,306) | 5,81 (–) |
| 100 | 8,95 (0,413) | 4,54 (0,251) | 6,76 (0,515) | 2,68 (–) |
| 250 | 2,92 (0,134) | 1,43 (0,079) | 0,84 (0,064) | 3,37 (–) |
| 500 | 2,73 (0,126) | 1,41 (0,078) | 0,52 (0,040) | 0,47 (–) |
| 1.000 | 0,86 (0,040) | 1,50 (0,083) | 0,75 (0,057) | 0,62 (–) |

**Lighting:**

| N | pedestrian | car | traffic light | traffic sign |
|---|---|---|---|---|
| 10 | 17,05 (0,460) | 3,68 (0,053) | 14,47 (0,289) | 4,64 (0,087) |
| 25 | 10,63 (0,287) | 0,79 (0,011) | 5,30 (0,106) | 5,63 (0,106) |
| 50 | 17,85 (0,482) | 1,83 (0,027) | 3,42 (0,068) | 4,90 (0,092) |
| 100 | 11,10 (0,299) | 2,83 (0,041) | 4,36 (0,087) | 5,21 (0,098) |
| 250 | 10,27 (0,277) | 1,36 (0,020) | 0,28 (0,006) | 3,01 (0,057) |
| 500 | 3,02 (0,081) | 1,03 (0,015) | 0,11 (0,002) | 0,55 (0,010) |
| 1.000 | 2,33 (0,063) | 1,12 (0,016) | 1,35 (0,027) | 0,80 (0,015) |
| 2.000 | 2,90 (0,078) | 2,01 (0,029) | 1,10 (0,022) | 1,35 (0,025) |
| 5.000 | 0,65 (0,018) | 0,93 (0,013) | 0,51 (0,010) | 2,07 (0,039) |
| 10.000 | 2,00 (0,054) | 0,79 (0,011) | 1,00 (0,020) | 0,34 (0,006) |

#### 6.5.4. Nhiễu huấn luyện

SD giữa hai seed của run full pool E = 3 (×10⁻³; `seed_spread_floor.csv`):

| Key | compound (ν = 1) | weather (ν = 1) | lighting (ν = 1) | gộp (ν = 3) |
|---|---|---|---|---|
| reliable | 0,56 [0,25; 17,79] | 0,16 [0,07; 5,09] | 0,03 [0,01; 0,97] | 0,34 [0,19; 1,25] |
| pedestrian | 0,60 [0,27; 19,12] | 1,33 [0,59; 42,33] | 0,47 [0,21; 14,84] | 0,88 [0,50; 3,29] |
| car | 0,90 [0,40; 28,66] | 0,65 [0,29; 20,82] | 0,17 [0,07; 5,31] | 0,65 [0,37; 2,42] |
| traffic light | 0,64 [0,28; 20,31] | 0,56 [0,25; 17,79] | 0,29 [0,13; 9,18] | 0,52 [0,29; 1,92] |
| traffic sign | 1,29 [0,58; 41,30] | 2,06 [0,92; 65,73] | 0,80 [0,36; 25,45] | 1,48 [0,84; 5,51] |

Với ν = 1 mỗi shift, các khoảng này rất rộng; bản gộp (ν = 3) vẫn rộng. Nhiễu gộp của reliable mAP là 0,34 [0,19; 1,25] ×10⁻³.

#### 6.5.5. Độ dốc ln SD theo ln N

`seed_spread_fit.csv`. Sai số chuẩn của độ dốc là 0,158 với ladder 7 bậc, 0,093 với ladder 10 bậc và 0,072 khi gộp.

| Key | Shift | Số bậc | Độ dốc `power_fpc` (chính) [CI 95%] | χ²/df | Phủ −1/2 | Dưới 0 | Độ dốc `power` (chưa hiệu chỉnh) [CI 95%] | χ²/df | Phủ −1/2 | Dưới 0 |
|---|---|---|---|---|---|---|---|---|---|---|
| reliable | compound | 7 | −0,65 [−0,96; −0,34] | 0,39 | có | có | −0,73 [−1,04; −0,42] | 0,44 | có | có |
| reliable | weather | 7 | −0,87 [−1,18; −0,56] | 0,68 | không | có | −0,93 [−1,24; −0,62] | 0,77 | không | có |
| reliable | lighting | 10 | −0,14 [−0,33; +0,04] | 0,45 | không | không | −0,18 [−0,37; −0,00] | 0,52 | không | có |
| reliable | gộp | 24 | −0,40 [−0,54; −0,26] | 1,40 | có | có | −0,45 [−0,59; −0,31] | 1,54 | có | có |
| pedestrian | compound | 7 | −0,48 [−0,79; −0,17] | 0,31 | có | có | −0,56 [−0,87; −0,25] | 0,28 | có | có |
| pedestrian | weather | 7 | −0,50 [−0,81; −0,18] | 0,27 | có | có | −0,56 [−0,87; −0,25] | 0,38 | có | có |
| pedestrian | lighting | 10 | −0,39 [−0,57; −0,21] | 0,73 | có | có | −0,43 [−0,61; −0,25] | 0,66 | có | có |
| pedestrian | gộp | 24 | −0,43 [−0,57; −0,29] | 0,46 | có | có | −0,48 [−0,62; −0,34] | 0,47 | có | có |
| car | compound | 7 | −0,35 [−0,66; −0,04] | 0,45 | có | có | −0,42 [−0,73; −0,11] | 0,35 | có | có |
| car | weather | 7 | −0,40 [−0,71; −0,09] | 0,36 | có | có | −0,46 [−0,77; −0,15] | 0,32 | có | có |
| car | lighting | 10 | −0,09 [−0,27; +0,10] | 0,55 | không | không | −0,13 [−0,31; +0,05] | 0,56 | không | không |
| car | gộp | 24 | −0,20 [−0,34; −0,06] | 0,61 | không | có | −0,26 [−0,40; −0,11] | 0,62 | không | có |
| traffic light | compound | 7 | −0,31 [−0,62; −0,00] | 2,39 | có | có | −0,39 [−0,70; −0,08] | 2,42 | có | có |
| traffic light | weather | 7 | −0,69 [−1,01; −0,38] | 0,82 | có | có | −0,76 [−1,07; −0,45] | 0,74 | có | có |
| traffic light | lighting | 10 | −0,37 [−0,55; −0,19] | 3,81 | có | có | −0,41 [−0,59; −0,23] | 3,52 | có | có |
| traffic light | gộp | 24 | −0,43 [−0,57; −0,29] | 2,52 | có | có | −0,48 [−0,62; −0,34] | 2,39 | có | có |
| traffic sign | compound | 7 | −0,43 [−0,74; −0,12] | 1,07 | có | có | −0,50 [−0,81; −0,19] | 0,94 | có | có |
| traffic sign | weather | 7 | −0,61 [−0,93; −0,30] | 0,82 | có | có | −0,68 [−0,99; −0,37] | 0,86 | có | có |
| traffic sign | lighting | 10 | −0,31 [−0,49; −0,13] | 1,06 | không | có | −0,35 [−0,53; −0,17] | 1,08 | có | có |
| traffic sign | gộp | 24 | −0,40 [−0,54; −0,26] | 1,04 | có | có | −0,45 [−0,59; −0,31] | 1,05 | có | có |

- **Reliable:** compound −0,65 [−0,96; −0,34] phủ −1/2 và nằm dưới 0. Weather −0,87 [−1,18; −0,56] không phủ −1/2 vì dốc hơn. Lighting −0,14 [−0,33; +0,04] không phủ −1/2 và không nằm dưới 0, tức gần phẳng.
- **Độ dốc gộp** (−0,40 [−0,54; −0,26], χ²/df 1,40) là trung bình của các shift có độ dốc không tương thích với nhau (weather và lighting), nên **không đọc riêng**.
- **Theo class:** mọi class ở compound và weather đều có độ dốc dưới 0 và phủ −1/2. Ở lighting: pedestrian −0,39 [−0,57; −0,21] và traffic light −0,37 [−0,55; −0,19] phủ −1/2 (traffic light có χ²/df 3,81, đường lũy thừa không khớp tốt); traffic sign −0,31 [−0,49; −0,13] nông hơn −1/2; car gần phẳng (−0,09 [−0,27; +0,10]). Traffic light ở compound cũng khớp kém (χ²/df 2,39).

#### 6.5.6. Mô hình phương sai có floor

Đủ 15 hàng (3 shift × reliable và 4 class):

| Shift | Key | σ_floor (×10⁻³) [CI 95%] | c [CI 95%] | N* [CI 95%] | Số lần bootstrap N* không xác định | Nhiễu huấn luyện gộp (×10⁻³) | σ_floor / nhiễu gộp | Cờ "rõ ràng cao hơn nhiễu" |
|---|---|---|---|---|---|---|---|---|
| compound | reliable | 0,00 [0,00; 2,13] | 4,5e−04 [−1,2e−05; 1,0e−03] | không xác định | 450/1.000 | 0,34 [0,19; 1,25] | 0,0 | không |
| weather | reliable | 0,00 [0,00; 4,14] | 1,7e−03 [5,1e−07; 3,9e−03] | không xác định | 501/1.000 | 0,34 [0,19; 1,25] | 0,0 | không |
| lighting | reliable | 1,49 [0,95; 2,03] | 1,2e−05 [−3,0e−05; 7,9e−05] | 5,3 [0,2; 87,2] | 449/1.000 | 0,34 [0,19; 1,25] | 4,4 | không |
| compound | pedestrian | 2,22 [0,00; 7,35] | 5,0e−03 [−3,4e−03; 1,7e−02] | 640,1 [11,0; 1.559,6] | 248/1.000 | 0,88 [0,50; 3,29] | 2,5 | không |
| weather | pedestrian | 2,84 [0,00; 6,60] | 2,7e−03 [−4,6e−03; 1,0e−02] | 286,2 [4,9; 1.474,8] | 226/1.000 | 0,88 [0,50; 3,29] | 3,2 | không |
| lighting | pedestrian | 4,53 [2,04; 7,71] | 5,5e−03 [−1,0e−02; 2,0e−02] | 263,6 [8,1; 2.074,1] | 133/1.000 | 0,88 [0,50; 3,29] | 5,1 | không |
| compound | car | 1,34 [0,00; 3,09] | 5,0e−04 [−9,1e−04; 2,4e−03] | 238,5 [4,8; 1.321,1] | 196/1.000 | 0,65 [0,37; 2,42] | 2,1 | không |
| weather | car | 1,98 [0,00; 4,62] | 1,1e−03 [−2,5e−03; 3,9e−03] | 251,0 [3,1; 1.430,2] | 240/1.000 | 0,65 [0,37; 2,42] | 3,1 | không |
| lighting | car | 1,33 [0,75; 1,93] | 1,0e−04 [−4,7e−04; 4,9e−04] | 58,8 [2,8; 867,1] | 148/1.000 | 0,65 [0,37; 2,42] | 2,1 | không |
| compound | traffic light | 4,12 [2,22; 5,94] | −3,8e−06 [−2,8e−04; 4,3e−04] | không xác định | 591/1.000 | 0,52 [0,29; 1,92] | 8,0 | có |
| weather | traffic light | 0,31 [0,00; 1,72] | 2,4e−04 [−3,1e−04; 6,1e−04] | 1.099,5 [7,3; 1.695,8] | 272/1.000 | 0,52 [0,29; 1,92] | 0,6 | không |
| lighting | traffic light | 1,01 [0,51; 1,05] | −2,3e−04 [−9,5e−06; 1,1e−06] | không xác định | 911/1.000 | 0,52 [0,29; 1,92] | 2,0 | không |
| compound | traffic sign | 1,07 [0,41; 0,99] | −1,8e−04 [−8,9e−06; −1,7e−07] | không xác định | 987/1.000 | 1,48 [0,84; 5,51] | 0,7 | không |
| weather | traffic sign | 1,01 [0,00; 4,38] | 1,8e−03 [−7,5e−04; 4,6e−03] | 923,3 [9,5; 1.747,9] | 299/1.000 | 1,48 [0,84; 5,51] | 0,7 | không |
| lighting | traffic sign | 2,09 [1,12; 3,28] | 5,2e−04 [−1,6e−03; 2,9e−03] | 118,6 [2,5; 1.373,4] | 117/1.000 | 1,48 [0,84; 5,51] | 1,4 | không |

- **Reliable:** σ_floor của compound và weather bằng 0 (σ² ước lượng không dương, N* không xác định). Lighting có σ_floor 1,49 [0,95; 2,03] ×10⁻³, khoảng 0,03 đơn vị recovery, gấp 4,4 lần ước lượng điểm của nhiễu gộp (0,34 ×10⁻³). Nhưng cận dưới 0,95 không cao hơn cận trên 1,25 của nhiễu gộp, nên theo luật là **"không rõ ràng cao hơn nhiễu"**. N* ≈ 5 của lighting nghĩa là theo mô hình, phần floor đã trội hơn phần 1/N ngay từ bậc đầu tiên; khoảng tin cậy của N* rất rộng (0,2 đến 87,2) và khoảng của c phủ 0.
- **Chỉ compound traffic light được gắn cờ** trong 15 hàng. Nhưng ở hàng đó c ≈ 0 (−3,8 ×10⁻⁶), tức mô hình không tìm được thành phần giảm theo 1/N, dù độ dốc lũy thừa của chính hàng này vẫn dưới 0 (χ²/df của đường lũy thừa 2,39).
- **Ba hàng có c ≤ 0 không được đọc**, kể cả cờ của compound traffic light: compound traffic light, compound traffic sign (khoảng percentile của σ_floor, [0,41; 0,99], còn không chứa ước lượng điểm 1,07) và lighting traffic light. Ở đó mô hình phương sai không mô tả được dữ liệu.

#### 6.5.7. Cách đọc và lưu ý

- **Compound:** độ dốc phủ −1/2 và nằm dưới 0, phù hợp với việc lấy trung bình trên các ảnh rút ngẫu nhiên. **Weather:** giảm nhanh hơn −1/2. Ở cả hai shift, phần phân tán còn lại ở N = 1.000 (khoảng 0,2 ×10⁻³) nằm ở mức nhiễu huấn luyện đo được.
- **Lighting:** gần phẳng, nhưng ở mức rất thấp ngay từ N = 10 (SD 1,19 ×10⁻³, tức 0,023 đơn vị recovery, khoảng 95%: 0,012–0,143). Ở bậc này FT sụp dưới source model ở cả ba seed (recovery trung bình −1,17), nên SD thấp ở đây không có nghĩa là kết quả tốt.
- **Với câu hỏi "vì sao không dùng active learning":** theo cách đọc độ dốc của giảng viên, compound và weather cho thấy chọn ngẫu nhiên gần tối ưu *trong số các subset ngẫu nhiên*. Lighting chững lại, nhưng floor rất thấp (khoảng 0,03 đơn vị recovery) và theo luật không rõ ràng cao hơn nhiễu huấn luyện; nếu có chỗ cho active selection ở lighting thì chỗ đó rất nhỏ. Ở N nhỏ, compound và weather phân tán mạnh (SD 0,15 và 0,69 đơn vị recovery ở N = 10); ở đó việc chọn ảnh có thể quan trọng, hoặc nhiễu huấn luyện ở N nhỏ lớn hơn. Hai phần này chưa tách được.

Các lưu ý luôn đi kèm kết quả:

- **Khoảng tin cậy là xấp xỉ.** Các bậc của một seed là subset lồng nhau, nên SD ở các bậc kề nhau tương quan. Khoảng của độ dốc coi chúng là độc lập; trên dữ liệu tổng hợp có subset lồng nhau, khoảng 95% chỉ phủ khoảng 89% số lần. Khoảng của mô hình phương sai có cùng giới hạn.
- **Nhiễu huấn luyện chỉ đo từ 2 seed mỗi shift**, và chỉ ở run full pool.
- **Giả định nhiễu huấn luyện không phụ thuộc N chưa được kiểm tra.** Ở một bậc, seed đổi cả subset lẫn phần ngẫu nhiên của huấn luyện. Các bậc nhỏ chạy 500 update (khoảng 100 epoch ở N = 10), nên nhiễu huấn luyện ở đó có thể lớn hơn nhiều, và SD ở N nhỏ gồm cả phần đó. Một độ dốc dốc hơn −1/2 như ở weather cũng có thể xuất hiện nếu nhiễu huấn luyện giảm theo N. Mọi so sánh floor với nhiễu dựa trên giả định này.
- **Kích thước tập test khác nhau** (compound 756, weather 933, lighting 4.869 ảnh). SD giữa các seed gồm cả cách khác biệt giữa các model hiện ra trên một tập test hữu hạn; đây có thể là một phần lý do lighting phân tán ít hơn. Điều này chưa được kiểm tra.
- **SD trên các subset ngẫu nhiên không chặn được mức active selection có thể đạt.** Một subset được chọn có chủ đích có thể nằm ngoài phân bố của các subset ngẫu nhiên. Kết quả trả lời câu "subset ngẫu nhiên nào được chọn có quan trọng không", không trả lời câu "active learning có vô ích không". Muốn trả lời trực tiếp thì cần một run có active selection.

### 6.6. Phân tích (c): source retention như một trục thứ hai

#### 6.6.1. Hai trục, các phương pháp và luật

- **Trục target:** gain = mAP_target − mAP(0); recovery so với **mốc FT toàn pool 3 epoch**, cùng mốc với các bảng RQ5 (đây là mốc tham chiếu, không phải ceiling mAP_c 12 epoch); và recovery so với ceiling 12 epoch, đặt cạnh.
- **Trục source:** retention = mAP trên source test của model / mAP của source model trên source test (0,3422); kèm mức thay đổi tuyệt đối của mAP source.

| Phương pháp | N | Seed | Nguồn |
|---|---|---|---|
| source model | 0 | – | campaign |
| FT | các bậc ladder; full pool (E = 3) | 0/1/2; full pool 0/1 | campaign |
| FT 12 epoch | full pool | 0/1 | revision |
| ALDI++ (`adapt`) | 0, 10, 100, 1.000 (thêm 5.000 ở lighting) | 0/1 ở N = 0; 0/1/2 ở các N khác | RQ5 |
| replay | 0 (run replay chỉ có ảnh source), 10, 100, 1.000 | 0; thêm 1/2 ở N = 10 và 100 từ revision | RQ5 + revision |
| `adapt_matched`, `replay_matched` | 1.000, với 3.000 update (số lượt ảnh có nhãn cân bằng) | 0/1/2 | revision |

- **So sánh từng cặp:** ghép theo seed lấy mẫu, chỉ trên các seed hai nhánh cùng có; cùng một lần rút seed và cùng các lần lấy lại ảnh test cho cả hai trục.
- **Luật:** "trội hơn" khi cận dưới của cả hai hiệu (Δ target, Δ retention) đều trên 0; "đánh đổi" khi hai hiệu ngược dấu và cả hai khoảng tin cậy đều không chứa 0; không cờ nào bật thì "không rõ thứ tự".
- **Pareto front:** một điểm nằm trên front khi không có điểm nào khác của cùng shift có gain và retention đều ít nhất bằng nó, với ít nhất một trục cao hơn hẳn. Front chỉ dựa trên ước lượng điểm.
- **Lưu ý thiết kế, luôn nói kèm kết quả:** mỗi update của ALDI++ và replay có 1 ảnh source có nhãn cộng 1 ảnh target có nhãn; FT chỉ học ảnh target. Retention cao của hai nhánh này là do ôn lại source, có sẵn trong thiết kế. Bảng đo đánh đổi của **từng công thức huấn luyện như đã chạy**, không đo riêng phần adaptation. Nhánh replay có cùng luồng ảnh có nhãn nhưng không có adaptation, nên tách được hai phần, như trong RQ5.

#### 6.6.2. Mọi điểm (target, source)

`retention_points.csv`. Cột "Trên Pareto front" theo ước lượng điểm. Replay ở N = 0 và N = 1.000 chỉ có seed 0.

**Compound** (mAP(0) = 0,2194; mẫu số E = 3 là 0,0378, E = 12 là 0,0384):

| Phương pháp | N | Seed | mAP target | Gain target (AP) [CI 95%] | Recovery, mốc FT 3 epoch [CI 95%] | Recovery, ceiling 12 epoch [CI 95%] | mAP source | Retention [CI 95%] | Thay đổi mAP source [CI 95%] | Trên Pareto front |
|---|---|---|---|---|---|---|---|---|---|---|
| source model | 0 | 0 | 0,2194 | +0,0000 [+0,0000; +0,0000] | +0,00 [+0,00; +0,00] | +0,00 [+0,00; +0,00] | 0,3422 | 1,000 [1,000; 1,000] | +0,0000 [+0,0000; +0,0000] |  |
| FT | 10 | 0 1 2 | 0,1690 | −0,0504 [−0,0571; −0,0436] | −1,33 [−1,60; −1,09] | −1,31 [−1,58; −1,06] | 0,2875 | 0,840 [0,830; 0,850] | −0,0547 [−0,0582; −0,0511] |  |
| FT | 25 | 0 1 2 | 0,1853 | −0,0341 [−0,0398; −0,0282] | −0,90 [−1,10; −0,71] | −0,89 [−1,08; −0,69] | 0,2924 | 0,854 [0,846; 0,864] | −0,0499 [−0,0530; −0,0463] |  |
| FT | 50 | 0 1 2 | 0,2057 | −0,0137 [−0,0175; −0,0091] | −0,36 [−0,49; −0,23] | −0,36 [−0,48; −0,23] | 0,3083 | 0,901 [0,894; 0,910] | −0,0339 [−0,0362; −0,0309] |  |
| FT | 100 | 0 1 2 | 0,2229 | +0,0035 [−0,0004; +0,0082] | +0,09 [−0,01; +0,21] | +0,09 [−0,01; +0,21] | 0,3206 | 0,937 [0,930; 0,945] | −0,0216 [−0,0238; −0,0187] |  |
| FT | 250 | 0 1 2 | 0,2391 | +0,0197 [+0,0163; +0,0232] | +0,52 [+0,46; +0,58] | +0,51 [+0,44; +0,59] | 0,3284 | 0,960 [0,952; 0,968] | −0,0138 [−0,0163; −0,0111] |  |
| FT | 500 | 0 1 2 | 0,2443 | +0,0249 [+0,0218; +0,0287] | +0,66 [+0,60; +0,71] | +0,65 [+0,58; +0,72] | 0,3280 | 0,959 [0,953; 0,965] | −0,0142 [−0,0161; −0,0121] |  |
| FT | 1.000 | 0 1 2 | 0,2522 | +0,0328 [+0,0291; +0,0367] | +0,87 [+0,82; +0,91] | +0,85 [+0,78; +0,92] | 0,3265 | 0,954 [0,949; 0,960] | −0,0157 [−0,0177; −0,0136] | có |
| FT | 1.738 | 0 1 | 0,2572 | +0,0378 [+0,0339; +0,0423] | +1,00 [+1,00; +1,00] | +0,99 [+0,91; +1,06] | 0,3240 | 0,947 [0,941; 0,953] | −0,0182 [−0,0202; −0,0162] | có |
| FT 12 epoch | 1.738 | 0 1 | 0,2578 | +0,0384 [+0,0342; +0,0433] | +1,01 [+0,94; +1,10] | +1,00 [+1,00; +1,00] | 0,3098 | 0,905 [0,900; 0,911] | −0,0324 [−0,0344; −0,0302] | có |
| adapt (ALDI++) | 0 | 0 1 | 0,2304 | +0,0111 [+0,0083; +0,0141] | +0,29 [+0,23; +0,35] | +0,29 [+0,22; +0,35] | 0,3423 | 1,000 [0,997; 1,004] | +0,0001 [−0,0012; +0,0013] |  |
| adapt (ALDI++) | 10 | 0 1 2 | 0,2303 | +0,0109 [+0,0082; +0,0142] | +0,29 [+0,23; +0,36] | +0,28 [+0,22; +0,35] | 0,3390 | 0,991 [0,987; 0,994] | −0,0032 [−0,0045; −0,0021] |  |
| adapt (ALDI++) | 100 | 0 1 2 | 0,2385 | +0,0192 [+0,0165; +0,0226] | +0,51 [+0,45; +0,57] | +0,50 [+0,44; +0,57] | 0,3404 | 0,995 [0,991; 0,998] | −0,0018 [−0,0031; −0,0006] |  |
| adapt (ALDI++) | 1.000 | 0 1 2 | 0,2405 | +0,0211 [+0,0181; +0,0244] | +0,56 [+0,50; +0,62] | +0,55 [+0,49; +0,61] | 0,3408 | 0,996 [0,992; 0,999] | −0,0014 [−0,0027; −0,0002] |  |
| replay | 0 | 0 | 0,2212 | +0,0018 [−0,0004; +0,0043] | +0,05 [−0,01; +0,11] | +0,05 [−0,01; +0,11] | 0,3438 | 1,005 [1,002; 1,008] | +0,0016 [+0,0007; +0,0026] | có |
| replay | 10 | 0 1 2 | 0,2202 | +0,0008 [−0,0018; +0,0038] | +0,02 [−0,05; +0,10] | +0,02 [−0,05; +0,09] | 0,3390 | 0,991 [0,987; 0,995] | −0,0032 [−0,0044; −0,0018] |  |
| replay | 100 | 0 1 2 | 0,2348 | +0,0154 [+0,0132; +0,0181] | +0,41 [+0,36; +0,46] | +0,40 [+0,35; +0,45] | 0,3418 | 0,999 [0,996; 1,002] | −0,0004 [−0,0014; +0,0008] |  |
| replay | 1.000 | 0 | 0,2399 | +0,0205 [+0,0181; +0,0239] | +0,54 [+0,49; +0,61] | +0,53 [+0,48; +0,60] | 0,3427 | 1,001 [0,998; 1,006] | +0,0005 [−0,0007; +0,0019] | có |
| adapt_matched | 1.000 | 0 1 2 | 0,2447 | +0,0253 [+0,0222; +0,0292] | +0,67 [+0,61; +0,74] | +0,66 [+0,59; +0,73] | 0,3382 | 0,988 [0,985; 0,993] | −0,0040 [−0,0053; −0,0024] |  |
| replay_matched | 1.000 | 0 1 2 | 0,2463 | +0,0269 [+0,0239; +0,0304] | +0,71 [+0,66; +0,77] | +0,70 [+0,64; +0,77] | 0,3418 | 0,999 [0,995; 1,004] | −0,0004 [−0,0018; +0,0012] | có |

**Weather** (mAP(0) = 0,3201; mẫu số E = 3 là 0,0154). Recovery so với ceiling 12 epoch không xác định cho mọi điểm (338/1.000 replicate có mẫu số không vượt quá 0,01). Vì mẫu số nhỏ, recovery của weather cần được đọc cùng cột gain thô:

| Phương pháp | N | Seed | mAP target | Gain target (AP) [CI 95%] | Recovery, mốc FT 3 epoch [CI 95%] | Recovery, ceiling 12 epoch [CI 95%] | mAP source | Retention [CI 95%] | Thay đổi mAP source [CI 95%] | Trên Pareto front |
|---|---|---|---|---|---|---|---|---|---|---|
| source model | 0 | 0 | 0,3201 | +0,0000 [+0,0000; +0,0000] | +0,00 [+0,00; +0,00] | không xác định | 0,3422 | 1,000 [1,000; 1,000] | +0,0000 [+0,0000; +0,0000] |  |
| FT | 10 | 0 1 2 | 0,2659 | −0,0542 [−0,0650; −0,0446] | −3,51 [−4,76; −2,66] | không xác định | 0,2843 | 0,831 [0,791; 0,858] | −0,0579 [−0,0713; −0,0486] |  |
| FT | 25 | 0 1 2 | 0,2852 | −0,0349 [−0,0433; −0,0258] | −2,26 [−3,15; −1,55] | không xác định | 0,3027 | 0,885 [0,863; 0,910] | −0,0395 [−0,0468; −0,0310] |  |
| FT | 50 | 0 1 2 | 0,2986 | −0,0215 [−0,0270; −0,0166] | −1,39 [−1,96; −0,98] | không xác định | 0,3129 | 0,914 [0,900; 0,927] | −0,0293 [−0,0344; −0,0250] |  |
| FT | 100 | 0 1 2 | 0,3136 | −0,0065 [−0,0120; −0,0018] | −0,42 [−0,85; −0,11] | không xác định | 0,3246 | 0,949 [0,936; 0,960] | −0,0176 [−0,0222; −0,0138] |  |
| FT | 250 | 0 1 2 | 0,3236 | +0,0035 [+0,0007; +0,0060] | +0,22 [+0,06; +0,36] | không xác định | 0,3318 | 0,969 [0,965; 0,974] | −0,0104 [−0,0119; −0,0087] |  |
| FT | 500 | 0 1 2 | 0,3279 | +0,0078 [+0,0052; +0,0102] | +0,50 [+0,39; +0,60] | không xác định | 0,3345 | 0,978 [0,973; 0,982] | −0,0077 [−0,0093; −0,0061] |  |
| FT | 1.000 | 0 1 2 | 0,3319 | +0,0118 [+0,0087; +0,0143] | +0,77 [+0,65; +0,86] | không xác định | 0,3361 | 0,982 [0,977; 0,987] | −0,0061 [−0,0078; −0,0044] |  |
| FT | 1.985 | 0 1 | 0,3355 | +0,0154 [+0,0125; +0,0183] | +1,00 [+1,00; +1,00] | không xác định | 0,3368 | 0,984 [0,980; 0,988] | −0,0054 [−0,0070; −0,0039] | có |
| FT 12 epoch | 1.985 | 0 1 | 0,3310 | +0,0109 [+0,0074; +0,0142] | +0,71 [+0,55; +0,84] | không xác định | 0,3275 | 0,957 [0,952; 0,963] | −0,0147 [−0,0164; −0,0125] |  |
| adapt (ALDI++) | 0 | 0 1 | 0,3256 | +0,0055 [+0,0034; +0,0074] | +0,36 [+0,24; +0,47] | không xác định | 0,3426 | 1,001 [0,998; 1,006] | +0,0004 [−0,0008; +0,0019] |  |
| adapt (ALDI++) | 10 | 0 1 2 | 0,3232 | +0,0031 [+0,0001; +0,0059] | +0,20 [+0,01; +0,36] | không xác định | 0,3396 | 0,993 [0,989; 0,996] | −0,0026 [−0,0037; −0,0012] |  |
| adapt (ALDI++) | 100 | 0 1 2 | 0,3272 | +0,0071 [+0,0049; +0,0094] | +0,46 [+0,34; +0,59] | không xác định | 0,3413 | 0,997 [0,994; 1,001] | −0,0009 [−0,0022; +0,0005] |  |
| adapt (ALDI++) | 1.000 | 0 1 2 | 0,3287 | +0,0086 [+0,0064; +0,0106] | +0,56 [+0,45; +0,67] | không xác định | 0,3421 | 1,000 [0,996; 1,004] | −0,0001 [−0,0014; +0,0012] |  |
| replay | 0 | 0 | 0,3232 | +0,0031 [+0,0012; +0,0045] | +0,20 [+0,09; +0,29] | không xác định | 0,3438 | 1,005 [1,002; 1,008] | +0,0016 [+0,0007; +0,0026] |  |
| replay | 10 | 0 1 2 | 0,3197 | −0,0004 [−0,0030; +0,0021] | −0,03 [−0,22; +0,13] | không xác định | 0,3391 | 0,991 [0,987; 0,995] | −0,0031 [−0,0045; −0,0017] |  |
| replay | 100 | 0 1 2 | 0,3258 | +0,0057 [+0,0034; +0,0083] | +0,37 [+0,23; +0,52] | không xác định | 0,3423 | 1,000 [0,997; 1,004] | +0,0001 [−0,0012; +0,0015] |  |
| replay | 1.000 | 0 | 0,3286 | +0,0085 [+0,0066; +0,0105] | +0,55 [+0,46; +0,66] | không xác định | 0,3440 | 1,005 [1,002; 1,009] | +0,0017 [+0,0008; +0,0031] | có |
| adapt_matched | 1.000 | 0 1 2 | 0,3298 | +0,0098 [+0,0072; +0,0121] | +0,63 [+0,52; +0,75] | không xác định | 0,3398 | 0,993 [0,989; 0,997] | −0,0024 [−0,0037; −0,0009] |  |
| replay_matched | 1.000 | 0 1 2 | 0,3304 | +0,0103 [+0,0079; +0,0125] | +0,67 [+0,57; +0,79] | không xác định | 0,3430 | 1,002 [0,999; 1,006] | +0,0008 [−0,0004; +0,0022] | có |

**Lighting** (mAP(0) = 0,2438; mẫu số E = 3 là 0,0523, E = 12 là 0,0551):

| Phương pháp | N | Seed | mAP target | Gain target (AP) [CI 95%] | Recovery, mốc FT 3 epoch [CI 95%] | Recovery, ceiling 12 epoch [CI 95%] | mAP source | Retention [CI 95%] | Thay đổi mAP source [CI 95%] | Trên Pareto front |
|---|---|---|---|---|---|---|---|---|---|---|
| source model | 0 | 0 | 0,2438 | +0,0000 [+0,0000; +0,0000] | +0,00 [+0,00; +0,00] | +0,00 [+0,00; +0,00] | 0,3422 | 1,000 [1,000; 1,000] | +0,0000 [+0,0000; +0,0000] |  |
| FT | 10 | 0 1 2 | 0,1826 | −0,0612 [−0,0630; −0,0589] | −1,17 [−1,23; −1,10] | −1,11 [−1,17; −1,05] | 0,2871 | 0,839 [0,831; 0,848] | −0,0551 [−0,0580; −0,0518] |  |
| FT | 25 | 0 1 2 | 0,2032 | −0,0406 [−0,0426; −0,0384] | −0,78 [−0,83; −0,72] | −0,74 [−0,79; −0,68] | 0,2901 | 0,848 [0,831; 0,864] | −0,0521 [−0,0578; −0,0465] |  |
| FT | 50 | 0 1 2 | 0,2248 | −0,0190 [−0,0221; −0,0157] | −0,36 [−0,42; −0,30] | −0,34 [−0,40; −0,29] | 0,3067 | 0,896 [0,887; 0,906] | −0,0355 [−0,0388; −0,0323] |  |
| FT | 100 | 0 1 2 | 0,2444 | +0,0006 [−0,0014; +0,0029] | +0,01 [−0,03; +0,05] | +0,01 [−0,03; +0,05] | 0,3230 | 0,944 [0,937; 0,950] | −0,0192 [−0,0216; −0,0170] |  |
| FT | 250 | 0 1 2 | 0,2609 | +0,0171 [+0,0144; +0,0192] | +0,33 [+0,28; +0,36] | +0,31 [+0,27; +0,34] | 0,3316 | 0,969 [0,962; 0,975] | −0,0106 [−0,0129; −0,0085] |  |
| FT | 500 | 0 1 2 | 0,2666 | +0,0228 [+0,0209; +0,0244] | +0,44 [+0,41; +0,46] | +0,41 [+0,38; +0,44] | 0,3308 | 0,967 [0,962; 0,973] | −0,0114 [−0,0133; −0,0093] |  |
| FT | 1.000 | 0 1 2 | 0,2726 | +0,0288 [+0,0271; +0,0304] | +0,55 [+0,53; +0,57] | +0,52 [+0,50; +0,55] | 0,3299 | 0,964 [0,959; 0,969] | −0,0123 [−0,0139; −0,0106] |  |
| FT | 2.000 | 0 1 2 | 0,2783 | +0,0345 [+0,0325; +0,0366] | +0,66 [+0,63; +0,68] | +0,63 [+0,60; +0,66] | 0,3266 | 0,954 [0,949; 0,960] | −0,0156 [−0,0175; −0,0135] | có |
| FT | 5.000 | 0 1 2 | 0,2858 | +0,0420 [+0,0400; +0,0439] | +0,80 [+0,78; +0,83] | +0,76 [+0,73; +0,79] | 0,3227 | 0,943 [0,937; 0,949] | −0,0195 [−0,0215; −0,0176] | có |
| FT | 10.000 | 0 1 2 | 0,2914 | +0,0476 [+0,0458; +0,0496] | +0,91 [+0,90; +0,93] | +0,86 [+0,84; +0,89] | 0,3195 | 0,934 [0,928; 0,940] | −0,0227 [−0,0249; −0,0205] | có |
| FT | 18.015 | 0 1 | 0,2960 | +0,0523 [+0,0503; +0,0544] | +1,00 [+1,00; +1,00] | +0,95 [+0,93; +0,97] | 0,3162 | 0,924 [0,918; 0,930] | −0,0260 [−0,0282; −0,0239] | có |
| FT 12 epoch | 18.015 | 0 1 | 0,2989 | +0,0551 [+0,0527; +0,0575] | +1,06 [+1,03; +1,08] | +1,00 [+1,00; +1,00] | 0,2993 | 0,875 [0,867; 0,883] | −0,0429 [−0,0457; −0,0401] | có |
| adapt (ALDI++) | 0 | 0 1 | 0,2529 | +0,0091 [+0,0076; +0,0108] | +0,17 [+0,14; +0,21] | +0,16 [+0,14; +0,20] | 0,3421 | 1,000 [0,997; 1,004] | −0,0001 [−0,0012; +0,0013] |  |
| adapt (ALDI++) | 10 | 0 1 2 | 0,2531 | +0,0093 [+0,0077; +0,0110] | +0,18 [+0,15; +0,21] | +0,17 [+0,14; +0,20] | 0,3383 | 0,989 [0,985; 0,993] | −0,0039 [−0,0052; −0,0023] |  |
| adapt (ALDI++) | 100 | 0 1 2 | 0,2599 | +0,0161 [+0,0149; +0,0176] | +0,31 [+0,29; +0,33] | +0,29 [+0,27; +0,32] | 0,3404 | 0,995 [0,991; 0,998] | −0,0018 [−0,0030; −0,0005] |  |
| adapt (ALDI++) | 1.000 | 0 1 2 | 0,2616 | +0,0178 [+0,0167; +0,0194] | +0,34 [+0,32; +0,36] | +0,32 [+0,30; +0,35] | 0,3412 | 0,997 [0,993; 1,001] | −0,0010 [−0,0024; +0,0003] |  |
| adapt (ALDI++) | 5.000 | 0 1 2 | 0,2762 | +0,0324 [+0,0306; +0,0344] | +0,62 [+0,60; +0,65] | +0,59 [+0,56; +0,62] | 0,3318 | 0,970 [0,964; 0,975] | −0,0104 [−0,0124; −0,0087] | có |
| replay | 0 | 0 | 0,2476 | +0,0038 [+0,0027; +0,0048] | +0,07 [+0,05; +0,09] | +0,07 [+0,05; +0,09] | 0,3438 | 1,005 [1,002; 1,008] | +0,0016 [+0,0007; +0,0026] | có |
| replay | 10 | 0 1 2 | 0,2442 | +0,0004 [−0,0008; +0,0019] | +0,01 [−0,02; +0,04] | +0,01 [−0,02; +0,03] | 0,3389 | 0,990 [0,987; 0,994] | −0,0033 [−0,0044; −0,0020] |  |
| replay | 100 | 0 1 2 | 0,2577 | +0,0139 [+0,0128; +0,0150] | +0,27 [+0,25; +0,28] | +0,25 [+0,23; +0,27] | 0,3415 | 0,998 [0,995; 1,002] | −0,0007 [−0,0017; +0,0007] |  |
| replay | 1.000 | 0 | 0,2616 | +0,0178 [+0,0168; +0,0192] | +0,34 [+0,32; +0,36] | +0,32 [+0,31; +0,35] | 0,3434 | 1,004 [1,000; 1,007] | +0,0012 [−0,0000; +0,0025] | có |
| adapt_matched | 1.000 | 0 1 2 | 0,2650 | +0,0212 [+0,0198; +0,0229] | +0,41 [+0,38; +0,43] | +0,38 [+0,36; +0,41] | 0,3384 | 0,989 [0,985; 0,994] | −0,0038 [−0,0053; −0,0022] |  |
| replay_matched | 1.000 | 0 1 2 | 0,2662 | +0,0224 [+0,0211; +0,0238] | +0,43 [+0,41; +0,45] | +0,41 [+0,38; +0,43] | 0,3421 | 1,000 [0,996; 1,004] | −0,0001 [−0,0015; +0,0014] | có |

#### 6.6.3. So sánh từng cặp với FT

`retention_paired.csv`. Δ = nhánh so sánh trừ FT ở cùng N.

| Shift | N | So sánh | Seed chung | Δ target mAP [CI 95%] | Δ target theo đơn vị recovery E = 3 | Δ retention [CI 95%] | Kết luận theo luật |
|---|---|---|---|---|---|---|---|
| compound | 10 | adapt − FT | 0 1 2 | +0,0613 [+0,0544; +0,0677] | +1,62 | +0,150 [+0,140; +0,160] | trội hơn |
| compound | 100 | adapt − FT | 0 1 2 | +0,0157 [+0,0118; +0,0195] | +0,41 | +0,058 [+0,050; +0,064] | trội hơn |
| compound | 1.000 | adapt − FT | 0 1 2 | −0,0117 [−0,0142; −0,0090] | −0,31 | +0,042 [+0,037; +0,047] | đánh đổi |
| compound | 10 | replay − FT | 0 1 2 | +0,0512 [+0,0449; +0,0570] | +1,35 | +0,151 [+0,140; +0,162] | trội hơn |
| compound | 100 | replay − FT | 0 1 2 | +0,0119 [+0,0081; +0,0155] | +0,31 | +0,062 [+0,055; +0,069] | trội hơn |
| compound | 1.000 | replay − FT | 0 | −0,0125 [−0,0152; −0,0090] | −0,33 | +0,050 [+0,046; +0,056] | đánh đổi |
| compound | 1.000 | adapt_matched − FT | 0 1 2 | −0,0074 [−0,0098; −0,0046] | −0,20 | +0,034 [+0,029; +0,041] | đánh đổi |
| compound | 1.000 | replay_matched − FT | 0 1 2 | −0,0058 [−0,0081; −0,0035] | −0,15 | +0,045 [+0,039; +0,051] | đánh đổi |
| weather | 10 | adapt − FT | 0 1 2 | +0,0573 [+0,0495; +0,0670] | +3,71 | +0,162 [+0,135; +0,201] | trội hơn |
| weather | 100 | adapt − FT | 0 1 2 | +0,0137 [+0,0091; +0,0188] | +0,88 | +0,049 [+0,039; +0,060] | trội hơn |
| weather | 1.000 | adapt − FT | 0 1 2 | −0,0032 [−0,0052; −0,0011] | −0,21 | +0,018 [+0,013; +0,022] | đánh đổi |
| weather | 10 | replay − FT | 0 1 2 | +0,0538 [+0,0456; +0,0632] | +3,48 | +0,160 [+0,134; +0,199] | trội hơn |
| weather | 100 | replay − FT | 0 1 2 | +0,0123 [+0,0090; +0,0165] | +0,79 | +0,052 [+0,043; +0,063] | trội hơn |
| weather | 1.000 | replay − FT | 0 | −0,0033 [−0,0052; −0,0004] | −0,21 | +0,026 [+0,023; +0,030] | đánh đổi |
| weather | 1.000 | adapt_matched − FT | 0 1 2 | −0,0021 [−0,0040; +0,0002] | −0,13 | +0,011 [+0,006; +0,016] | không rõ thứ tự |
| weather | 1.000 | replay_matched − FT | 0 1 2 | −0,0015 [−0,0032; +0,0006] | −0,10 | +0,020 [+0,016; +0,025] | không rõ thứ tự |
| lighting | 10 | adapt − FT | 0 1 2 | +0,0704 [+0,0674; +0,0732] | +1,35 | +0,150 [+0,142; +0,156] | trội hơn |
| lighting | 100 | adapt − FT | 0 1 2 | +0,0154 [+0,0136; +0,0174] | +0,30 | +0,051 [+0,045; +0,057] | trội hơn |
| lighting | 1.000 | adapt − FT | 0 1 2 | −0,0111 [−0,0122; −0,0094] | −0,21 | +0,033 [+0,028; +0,037] | đánh đổi |
| lighting | 5.000 | adapt − FT | 0 1 2 | −0,0096 [−0,0108; −0,0080] | −0,18 | +0,027 [+0,022; +0,031] | đánh đổi |
| lighting | 10 | replay − FT | 0 1 2 | +0,0616 [+0,0599; +0,0632] | +1,18 | +0,151 [+0,143; +0,159] | trội hơn |
| lighting | 100 | replay − FT | 0 1 2 | +0,0133 [+0,0109; +0,0151] | +0,25 | +0,054 [+0,048; +0,060] | trội hơn |
| lighting | 1.000 | replay − FT | 0 | −0,0103 [−0,0114; −0,0089] | −0,20 | +0,039 [+0,035; +0,044] | đánh đổi |
| lighting | 1.000 | adapt_matched − FT | 0 1 2 | −0,0076 [−0,0089; −0,0057] | −0,15 | +0,025 [+0,020; +0,030] | đánh đổi |
| lighting | 1.000 | replay_matched − FT | 0 1 2 | −0,0064 [−0,0077; −0,0050] | −0,12 | +0,036 [+0,031; +0,040] | đánh đổi |

So sánh ở N = 0, với source model:

| Shift | So sánh (N = 0) | Seed | Δ target mAP [CI 95%] | Δ retention [CI 95%] | Kết luận theo luật |
|---|---|---|---|---|---|
| compound | adapt − source model | 0 1 | +0,0111 [+0,0085; +0,0141] | +0,0002 [−0,0034; +0,0038] | không rõ thứ tự |
| compound | replay − source model | 0 | +0,0018 [−0,0004; +0,0043] | +0,0046 [+0,0021; +0,0076] | không rõ thứ tự |
| weather | adapt − source model | 0 1 | +0,0055 [+0,0034; +0,0075] | +0,0011 [−0,0021; +0,0055] | không rõ thứ tự |
| weather | replay − source model | 0 | +0,0031 [+0,0012; +0,0045] | +0,0046 [+0,0021; +0,0076] | trội hơn |
| lighting | adapt − source model | 0 1 | +0,0091 [+0,0077; +0,0109] | −0,0004 [−0,0034; +0,0038] | không rõ thứ tự |
| lighting | replay − source model | 0 | +0,0038 [+0,0027; +0,0048] | +0,0046 [+0,0021; +0,0076] | trội hơn |

ALDI++ không dùng nhãn target tăng target +0,0111 AP ở compound, +0,0055 ở weather và +0,0091 ở lighting (các khoảng tin cậy đều trên 0), trong khi retention không đổi rõ rệt (các khoảng tin cậy phủ 0). Run replay chỉ có ảnh source (seed 0) tăng retention +0,0046 [+0,0021; +0,0076]; target tăng +0,0031 ở weather và +0,0038 ở lighting với khoảng tin cậy trên 0, nên ở hai shift này nó trội hơn source model theo luật; ở compound khoảng tin cậy của target phủ 0.

#### 6.6.4. Pareto front

`retention_summary.json`; chỉ mang tính mô tả.

| Shift | Phương pháp | N | Gain target (AP) | Retention |
|---|---|---|---|---|
| compound | FT | 1.000 | +0,0328 | 0,954 |
| compound | FT | 1.738 | +0,0378 | 0,947 |
| compound | FT 12 epoch | 1.738 | +0,0384 | 0,905 |
| compound | replay | 0 | +0,0018 | 1,005 |
| compound | replay | 1.000 | +0,0205 | 1,001 |
| compound | replay_matched | 1.000 | +0,0269 | 0,999 |
| weather | FT | 1.985 | +0,0154 | 0,984 |
| weather | replay | 1.000 | +0,0085 | 1,005 |
| weather | replay_matched | 1.000 | +0,0103 | 1,002 |
| lighting | FT | 2.000 | +0,0345 | 0,954 |
| lighting | FT | 5.000 | +0,0420 | 0,943 |
| lighting | FT | 10.000 | +0,0476 | 0,934 |
| lighting | FT | 18.015 | +0,0523 | 0,924 |
| lighting | FT 12 epoch | 18.015 | +0,0551 | 0,875 |
| lighting | adapt (ALDI++) | 5.000 | +0,0324 | 0,970 |
| lighting | replay | 0 | +0,0038 | 1,005 |
| lighting | replay | 1.000 | +0,0178 | 1,004 |
| lighting | replay_matched | 1.000 | +0,0224 | 1,000 |

#### 6.6.5. Cách đọc

- **Kết quả khớp với dự đoán của giảng viên, ở mức mô tả.** Đây không phải kiểm định: chiều target đã biết từ các bảng RQ5 trước khi luật được viết.
- **N = 10 và 100:** ALDI++ và replay trội hơn FT ở cả ba shift, trên cả hai trục. Ở N = 10, Δ target từ +0,0512 đến +0,0704 AP và Δ retention từ +0,150 đến +0,162; ở N = 100, Δ target từ +0,0119 đến +0,0157 AP và Δ retention từ +0,049 đến +0,062.
- **N = 1.000 (và lighting N = 5.000):** đánh đổi. FT cao hơn trên target (Δ target của ALDI++/replay từ −0,0032 đến −0,0125 AP), còn ALDI++/replay giữ source tốt hơn (Δ retention từ +0,018 đến +0,050). Ở weather, khoảng cách trên target nhỏ: adapt − FT là −0,0032 [−0,0052; −0,0011] AP, replay − FT là −0,0033 [−0,0052; −0,0004] AP (replay chỉ có seed 0).
- **Khi cân bằng số lượt ảnh có nhãn ở N = 1.000:** compound và lighting vẫn là đánh đổi. Ở weather, khoảng tin cậy của Δ target phủ 0 (adapt_matched −0,0021 [−0,0040; +0,0002], replay_matched −0,0015 [−0,0032; +0,0006]), nên **không rõ thứ tự**.
- **"Trội hơn" ở N = 10 chủ yếu do FT sụp.** FT với 10 ảnh kém source model trên cả hai trục: recovery −1,33 (compound), −3,51 (weather), −1,17 (lighting), tương ứng gain −0,0504, −0,0542 và −0,0612 AP; retention 0,840, 0,831 và 0,839. ALDI++ và replay tránh được cú sụp đó.
- **Retention cao đến từ việc ôn lại source, không phải adaptation.** Replay không có adaptation nhưng giữ source ngang ALDI++: ở N = 10 hai nhánh chênh nhau tối đa 0,002, ở N = 100 và 1.000 replay cao hơn (ví dụ ở N = 100: 0,999 so với 0,995 ở compound, 1,000 so với 0,997 ở weather, 0,998 so với 0,995 ở lighting). Điều này khớp với phép phân tách của RQ5.
- **FT 12 epoch** cho target cao nhất ở lighting (recovery theo mốc 3 epoch 1,06 [1,03; 1,08]). Ở compound nó ngang FT toàn pool 3 epoch (+0,0005 AP, khoảng tin cậy phủ 0); ở weather điểm 12 epoch có recovery theo mốc 3 epoch 0,71 [0,55; 0,84] (gain +0,0109 [+0,0074; +0,0142] AP, so với +0,0154 [+0,0125; +0,0183] AP của FT toàn pool 3 epoch); hai mốc được đặt cạnh nhau, không chọn mốc nào là đúng hơn. Retention của nó thấp nhất trong các điểm có recovery dương: 0,905 ở compound và 0,875 ở lighting (weather 0,957).
- **Ở lighting, retention của FT giảm dần khi N tăng quá 250:** 0,969 (N = 250), 0,964 (1.000), 0,954 (2.000), 0,943 (5.000), 0,934 (10.000), 0,924 (18.015), rồi 0,875 với 12 epoch. Ở weather, retention của FT tăng đều theo N, tới 0,984 ở full pool.

### 6.7. Được phép nói và không được phép nói

Theo mục 2026-11-25 của `.agent/DECISIONS.md` trên nhánh `alt-1`:

| Phân tích | Được phép nói | Không được nói, hoặc phải nói kèm |
|---|---|---|
| (a) Instance | "Không phát hiện tác động của instance ở cùng bước ảnh." | Không nói ngưỡng theo ảnh **là**, hoặc **không là**, artefact mật độ. Không nói con số 0,46 "không phải do mật độ": ceiling giải thích mức, không giải thích phần còn lại. Các đặc tả gộp được báo không kèm kết luận; không nói class nào "đi theo" biến nào. |
| (b) Seed spread | "Trong số các subset ngẫu nhiên, ở N lớn không còn phần phân tán phụ thuộc subset nào rõ ràng cao hơn nhiễu huấn luyện." | Luôn nói kèm: SD trên các subset ngẫu nhiên không chặn được mức active selection có thể đạt; nhiễu huấn luyện được giả định không phụ thuộc N (chỉ đo ở full pool). Độ dốc gộp không được đọc riêng. Hàng compound traffic light có cờ nhưng không được đọc. |
| (c) Retention | "Đánh đổi của từng công thức huấn luyện như đã chạy." "Kết quả khớp với dự đoán (mô tả)." | Lợi thế retention của ALDI++ và replay là do ôn lại source (1 ảnh source có nhãn mỗi update; replay giữ source ít nhất ngang ALDI++), **không phải do adaptation**. Recovery của (c) tính theo "mốc FT toàn pool 3 epoch", không gọi là ceiling. Weather so với ceiling 12 epoch: không xác định. |
| Chung | Mọi cách đọc là mô tả. | Không trình bày bất kỳ kết quả nào của hướng 1 như một kiểm định xác nhận. |

### 6.8. Giới hạn

- **Mô tả, không phải xác nhận.** Luật được viết sau khi đã thấy kết quả từng bậc của RQ1–RQ5.
- **Phân tích (a) có độ nhạy thấp.** Phép đọc chính chỉ dựa vào khác biệt giữa 3 seed ở cùng bước ảnh và gộp bốn class. Các đặc tả gộp lẫn với vị trí trên ladder. Không có run nào thay đổi mật độ instance một cách có kiểm soát.
- **Phân tích (b):** khoảng tin cậy của độ dốc và của mô hình phương sai là xấp xỉ (bậc lồng nhau, độ phủ khoảng 89%); nhiễu huấn luyện chỉ đo từ 2 seed mỗi shift ở full pool; giả định nhiễu không phụ thuộc N chưa được kiểm tra; kích thước test khác nhau giữa các shift có thể góp phần làm SD ở lighting thấp hơn; SD trên các subset ngẫu nhiên không cho biết active selection đạt tới đâu.
- **Phân tích (c):** retention đo đánh đổi của từng công thức như đã chạy, trong đó ALDI++ và replay có ôn lại ảnh source; replay ở N = 1.000 chỉ có seed 0; Pareto front dựa trên ước lượng điểm; recovery so với ceiling 12 epoch của weather không xác định.
- **Một dataset, một detector.** Mọi kết quả là của BDD100K với Faster R-CNN R50-FPN và lịch huấn luyện đã khóa; hướng 1 không thêm dữ liệu nào để nói về dataset khác.

### 6.9. File và cách chạy lại

| Nội dung | Vị trí |
|---|---|
| Ghi chú kết quả (có trên `main`) | `docs/results_direction1_vi.md` |
| Báo cáo quá trình và logic (nhánh `alt-1`) | `docs/direction1_report_vi.md` |
| Bảng và hình (nhánh `alt-1`) | `docs/results/direction1/{instances,seed_spread,retention}/` |
| Luật đọc gốc | `.agent/plans/active/2026-11-24-direction-1-analyses.md` |
| Quyết định và luật phát biểu | `.agent/DECISIONS.md`, mục 2026-11-25 (nhánh `alt-1`) |
| Script | `scripts/analyze_instances.py`, `scripts/analyze_seed_spread.py`, `scripts/analyze_retention.py` |

Chạy từ `scripts/`, chỉ dùng CPU, bootstrap `--seed 0` mặc định cho cả ba script:

```
python analyze_instances.py --scored ../runs/local/campaign/scored --dataset-root ../data/bdd100k_revised --output-dir ../runs/local/direction1/instances
python analyze_seed_spread.py --scored ../runs/local/campaign/scored --output-dir ../runs/local/direction1/seed_spread
python analyze_retention.py --ft-scored ../runs/local/campaign/scored --da-scored ../runs/local/rq5/scored --revision-scored ../runs/local/revision/scored --output-dir ../runs/local/direction1/retention
```

Bảng và hình ở `docs/results/direction1/` là bản sao byte-identical của các thư mục output trên.


## 7. Hướng 2 (nhánh alt-2) — phương pháp DAOD thứ hai: Adaptive Teacher

Phần này tóm lại toàn bộ hướng 2. Code, bảng CSV, hình và nhật ký quyết định của hướng này nằm trên nhánh `alt-2` (không merge vào `main`); trên `main` chỉ có ghi chú kết quả `docs/results_direction2_vi.md`. Các con số dưới đây lấy từ các file CSV trong `docs/results/at/` của nhánh `alt-2` và từ ghi chú đó; khoảng trong ngoặc vuông luôn là CI 95% (bootstrap 1.000 lần, ghép cặp trên cùng các lần lấy mẫu lại ảnh test).

### 7.1. Câu hỏi

Luận điểm chính của nghiên cứu (phần lớn lợi thế của domain adaptation so với fine-tune ở ngân sách nhãn nhỏ không phải là adaptation) ban đầu chỉ được đo trên một phương pháp, ALDI++. Góp ý tiếp theo của giảng viên (hướng 2) là thêm "phương pháp DAOD thứ hai kèm nhánh replay riêng", Adaptive Teacher hoặc MIC, để câu hỏi chuyển từ "ALDI++ thế nào" sang "các phương pháp mean-teacher thế nào".

Câu hỏi của hướng 2 vì vậy là: **phép phân tách FT / `adapt` / `replay` có lặp lại được với một phương pháp mean-teacher thứ hai, khi phương pháp đó có nhánh đối chứng của chính nó, hay không?**

- **Phương pháp được chọn:** Adaptive Teacher (AT; Li et al., CVPR 2022), được nhóm chọn ngày 2026-11-27.
- **MIC bị loại** vì cơ chế masking của nó trùng với thành phần masking đã có trong ALDI++, và nhánh replay của nó suy biến thành fine-tune kèm source replay, nên không thêm được thông tin.

### 7.2. Bản cài lại AT (port)

AT được cài lại trong gói mới `scripts/bdd_at/` (cùng `scripts/train_at.py`), trên cùng detector torchvision Faster R-CNN R50-FPN ở 1280×720, khởi tạo từ cùng source model, dùng lại nguyên các luồng dữ liệu, seed, subset lồng nhau và strong augmentation của bản ALDI++. Hai gói `scripts/bdd_pipeline/` và `scripts/bdd_adapt/` không bị sửa một byte; mỗi run AT ghi SHA256 của cả ba gói. Không sao chép code (repo của AT có giấy phép CC BY-NC 4.0).

Cấu hình của mỗi update (luồng có nhãn với hai bản strong và weak, luồng không nhãn với pseudo-label cứng ở ngưỡng 0,8, bộ phân biệt miền trên P2 với trọng số 0,1, cấu hình chung) và danh sách khác biệt đã khai báo so với bài báo gốc nằm ở mục 3.11. Ba chi tiết bổ sung cho mục đó: bộ phân biệt miền hoạt động ở mức ảnh; trọng số loss theo bài báo AT, không theo cách chia theo tỉ lệ batch của ALDI; ảnh target có nhãn trong luồng có nhãn có hai bản mỗi update và không bao giờ là đầu vào của bộ phân biệt miền.

**Trọng số bộ phân biệt miền** được cố định ở 0,1. Luật ghi trước cho phép thay bằng 0,01 chỉ khi run pilot ở 0,1 có loss vô hạn hoặc bỏ hơn 1% số update sau update 50; không chọn theo mAP trên val. T = 2.000 và EMA 0,9996 không được chọn lại.

### 7.3. Pilot và lý do tên gọi "công thức AT với phần alignment không có hiệu lực"

Pilot chỉ dùng lighting val (lần dùng được khai báo thứ ba, sau 2026-10-30 và 2026-11-03): hai run `at-adapt` (lighting, seed 0, N = 0 và N = 100, trọng số 0,1, 2.000 update), đánh giá EMA teacher trên tập con 1.000 ảnh cố định của lighting val.

Đường cong pilot đầy đủ nằm ở bảng pilot của mục 3.11: reliable mAP của teacher đi từ 0,2497 (update 0) lên 0,2601 (N = 0) và 0,2674 (N = 100) ở update 2.000.

Kết quả áp luật (`scripts/at_pilot_lock.py`; file khóa `runs/local/at/pilot_lock.json`, sha256 `e1903883193f61d7bd857090f1bbba414b84f0b64c1324b8a976de327a223e71`):

| Mục kiểm | Luật ghi trước | Kết quả |
|---|---|---|
| Kiểm tra bản cài | teacher ở update 0 lệch không quá 0,001 so với 0,2497; đúng 21 pseudo box ở update 1; bộ test đạt ở các hash đã ghi | đạt ở cả hai run (0,2497; 21 box); bước kiểm 50 update trước pilot cũng đạt |
| Trọng số 0,1 | bị loại nếu có loss vô hạn hoặc bỏ hơn 1% update sau update 50 | giữ 0,1: không có loss vô hạn, không có update bị bỏ; pilot dự phòng ở 0,01 không chạy |
| Luật dừng | nếu teacher N = 0 ở update 2.000 thấp hơn update 0 quá 0,005 thì không chạy grid, không chấm | không kích hoạt: cao hơn update 0 là 0,0104 |
| Trạng thái của phần alignment | "chưa huấn luyện" nếu trung bình 100 update thấp nhất của L_D^src + L_D^tgt vẫn trên 1,336; "bộ phân biệt thắng" nếu trung bình 500 update cuối dưới 1,0 và độ chính xác cân bằng trên 0,9; còn lại là "đang giằng co" | **"chưa huấn luyện" ở cả hai run**: trung bình 100 update thấp nhất 1,357 và 1,361; 500 update cuối 1,379 và 1,382 (mức đoán ngẫu nhiên là 1,386); độ chính xác cân bằng 0,54 và 0,53 |

Theo luật, chỉ trạng thái "đang giằng co" mới được mô tả là alignment đang hoạt động. Vì pilot xếp bộ phân biệt miền vào loại "chưa huấn luyện", nhánh `at-adapt` phải được gọi trong mọi phát biểu là **"công thức AT với phần alignment không có hiệu lực"** (nguyên văn trong nhật ký quyết định: "AT recipe with ineffective alignment (hard-label mean teacher with weak and strong labeled views)"), và không có gì được mô tả là alignment đang hoạt động. Không chỉnh lại gì sau pilot.

Số ghi nhận thêm, không dùng làm điều kiện: trung bình 11,7 pseudo box mỗi ảnh; gradient clip hoạt động ở 9–10% số update; khoảng 1,08 giây mỗi update, đỉnh bộ nhớ 4,6 GiB. Cả hai đường cong pilot còn tăng ở update 2.000.

### 7.4. Ba nhánh của AT

Ba nhánh `at-adapt` (phương pháp đầy đủ, tức "công thức AT với phần alignment không có hiệu lực"), `at-replay` (nhánh đối chứng của riêng AT: huấn luyện supervised trên hai bản của ảnh có nhãn với EMA teacher; không bao giờ thấy ảnh target không nhãn) và `at-noalign` (mô tả, chỉ seed 0: có pseudo-label nhưng không có bộ phân biệt miền) được định nghĩa ở bảng nhánh của mục 3.11.

`at-replay` chỉ khác nhánh replay của ALDI++ ở bản weak của ảnh có nhãn. Do đó phương pháp thứ hai lặp lại phép phân tách với một **cơ chế luồng không nhãn khác** (pseudo-label cứng thay cho distillation mềm của ALDI++), không phải với một nhánh đối chứng độc lập. Câu này luôn phải đi kèm kết quả.

### 7.5. Grid chạy

**49 run** trên RTX 3060, bắt đầu 03:35 ngày 2026-11-28, xong 05:09 ngày 2026-11-29, không run nào lỗi.

| Khối | Nhánh | Shift | N | Seed | Số run |
|---|---|---|---|---|---|
| Chính | `at-adapt`, `at-replay` | lighting, weather, compound | 10, 100 | 0, 1, 2 | 36 |
| Đối chứng dương | `at-adapt` | lighting, weather, compound | 0 | 0, 1 | 6 |
| Replay chỉ source | `at-replay` | (chỉ source) | 0 | 0 | 1 |
| Mô tả | `at-noalign` | lighting, weather, compound | 10, 100 | 0 | 6 |
| **Tổng** | | | | | **49** |

Kế hoạch ghi trước gồm 43 run bắt buộc và sáu run `at-noalign` tùy chọn; cả 49 run đều được chạy. Không có run AT nào ở N ≥ 1.000.

### 7.6. Luật G (ghi trước khi chạy)

Toàn bộ luật được ghi vào `.agent/DECISIONS.md` (mục 2026-11-28, nhánh `alt-2`) trước khi có bất kỳ run AT nào và trước khi nhãn test được mở cho AT. Tuy vậy chúng được viết **sau** khi đã thấy kết quả ALDI++: `replay` − FT đã biết trước (0,051–0,062 ở N = 10; 0,012–0,013 ở N = 100), nên kết quả chỉ còn phụ thuộc vào `adapt` − `replay` của AT.

Định nghĩa, trên mAP50:95 của nhóm lớp reliable, với các seed chung cho cả ba nhánh: lợi thế = `adapt` − FT; d = `adapt` − `replay`; tỉ lệ replay = (`replay` − FT) / lợi thế. Tỉ lệ > 0,5 tương đương với d < `replay` − FT.

Bảng điều kiện đầy đủ của luật G (trạng thái từng ô, nhãn của luồng không nhãn, đối chứng dương, năm kết luận cho từng ngân sách) nằm ở mục 3.11. Các bảng kết quả dưới đây dùng nhãn tiếng Việt của bảng đó: ô **đạt** (supported), **bị bác** (contradicted), chưa xác định, chưa kết luận, không có lợi thế, thiếu; luồng không nhãn "có thêm" (d ≥ 0,005 và cận dưới > 0), "làm giảm" (d ≤ −0,005 và cận trên < 0), còn lại "không đáng kể". Đối chứng dương: `adapt` ở N = 0 trừ source model ≥ 0,005 với cận dưới > 0; nếu không, phương pháp không thật sự adapt và phép thử không có nghĩa. Sau khi chấm, không chỉnh và không chạy lại gì.

### 7.7. Plan đóng băng và chấm điểm

| Mục | Giá trị |
|---|---|
| Phê duyệt chấm một lần | được duyệt ngày 2026-11-28 (10:40) |
| Checklist trước đóng băng (checklist F, `scripts/at_prefreeze_check.py`) | đạt mọi mục: 49 manifest, một bộ hash cài đặt duy nhất, working tree khớp hash đã ghi, code dự đoán trùng với grid ALDI++ |
| Plan | `runs/local/at/final_plan.json` |
| sha256 của plan | `a47214dd7ad961f6cccd4c0b7c1d08a6d71e24713da0d652349fad54013347c7` |
| Nội dung | 49 bộ dự đoán (gồm cả sáu run `at-noalign`), 100 lượt chấm |
| Chấm | đúng **một lần**, ngày 2026-11-29 (19:54 đến 21:42), vào `runs/local/at/scored/`. Đây là plan đóng băng thứ tư và lần mở nhãn held-out thứ tư |
| Bootstrap | 1.000 lần, seed 20261030, trên cùng danh sách ảnh test như các plan trước (lighting 4.869, weather 933, compound 756, source 2.650 ảnh), nên mọi hiệu số với FT và ALDI++ được ghép cặp |
| Phân tích | `scripts/analyze_rq5_at.py` → `runs/local/at/analysis/`, bản sao byte-identical ở `docs/results/at/` (sao ngày 2026-11-29); script tái tạo đúng sáu dòng ALDI++ của `docs/results/rq5/rq5_replay_share.csv` |
| Theo dõi trong git | `runs/local/at/scored/` được commit ngày 2026-11-30 (202 file, 9,4 MB; chỉ metrics và mảng bootstrap) |

Việc chấm bắt đầu muộn vì script chờ đã khớp nhầm chính shell khởi chạy nó; không có gì bị chấm hai lần.

### 7.8. Kết quả

#### 7.8.1. Kết luận theo luật G

| Phương pháp | N = 10 | N = 100 |
|---|---|---|
| ALDI++ | REPLICATED | REPLICATED |
| Adaptive Teacher | REPLICATED | REPLICATED |

Với AT, cả sáu ô (3 shift × 2 ngân sách) đều "đạt", không shift nào có luồng không nhãn "làm giảm", và đối chứng dương đạt ở cả ba shift (weather chỉ vừa qua ngưỡng, +0,0052). REPLICATED nghĩa là: ở ngân sách đó, trên cả ba shift, nhánh đối chứng tái tạo hơn một nửa lợi thế so với fine-tune (cận dưới CI 95% cũng trên 0,5), luồng không nhãn không làm giảm kết quả, và phương pháp có adapt thật ở N = 0.

#### 7.8.2. mAP tuyệt đối trên test của từng shift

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

#### 7.8.3. Phép phân tách so với fine-tune (bảng chính)

Nguồn: `methods_replay_share.csv`. Mỗi ô dùng 3 seed, 1.000 lần lấy mẫu lại, không lần nào không xác định.

| Shift | N | Phương pháp | Lợi thế so với FT (`adapt` − FT) | Phần của replay (`replay` − FT) | Phần của luồng không nhãn (`adapt` − `replay`) | Tỉ lệ replay | Ô | Luồng không nhãn |
|---|---|---|---|---|---|---|---|---|
| lighting | 10 | ALDI++ | +0,0704 [+0,0674; +0,0731] | +0,0616 [+0,0598; +0,0632] | +0,0088 [+0,0066; +0,0108] | 0,87 [0,85; 0,90] | đạt | có thêm |
| lighting | 10 | AT | +0,0688 [+0,0666; +0,0709] | +0,0603 [+0,0586; +0,0621] | +0,0085 [+0,0074; +0,0093] | 0,88 [0,87; 0,89] | đạt | có thêm |
| lighting | 100 | ALDI++ | +0,0154 [+0,0136; +0,0173] | +0,0133 [+0,0108; +0,0151] | +0,0021 [+0,0014; +0,0034] | 0,86 [0,78; 0,90] | đạt | không đáng kể |
| lighting | 100 | AT | +0,0149 [+0,0125; +0,0172] | +0,0115 [+0,0092; +0,0134] | +0,0034 [+0,0025; +0,0043] | 0,77 [0,72; 0,82] | đạt | không đáng kể |
| weather | 10 | ALDI++ | +0,0573 [+0,0495; +0,0666] | +0,0538 [+0,0458; +0,0629] | +0,0035 [+0,0022; +0,0050] | 0,94 [0,91; 0,96] | đạt | không đáng kể |
| weather | 10 | AT | +0,0574 [+0,0486; +0,0665] | +0,0538 [+0,0456; +0,0627] | +0,0036 [+0,0026; +0,0047] | 0,94 [0,92; 0,95] | đạt | không đáng kể |
| weather | 100 | ALDI++ | +0,0137 [+0,0092; +0,0187] | +0,0123 [+0,0091; +0,0164] | +0,0014 [−0,0004; +0,0031] | 0,90 [0,81; 1,04] | đạt | không đáng kể |
| weather | 100 | AT | +0,0131 [+0,0093; +0,0174] | +0,0116 [+0,0079; +0,0158] | +0,0015 [+0,0006; +0,0025] | 0,88 [0,81; 0,96] | đạt | không đáng kể |
| compound | 10 | ALDI++ | +0,0613 [+0,0546; +0,0678] | +0,0512 [+0,0448; +0,0571] | +0,0101 [+0,0082; +0,0121] | 0,83 [0,80; 0,86] | đạt | có thêm |
| compound | 10 | AT | +0,0603 [+0,0540; +0,0670] | +0,0496 [+0,0434; +0,0553] | +0,0108 [+0,0090; +0,0125] | 0,82 [0,80; 0,85] | đạt | có thêm |
| compound | 100 | ALDI++ | +0,0157 [+0,0117; +0,0195] | +0,0119 [+0,0077; +0,0152] | +0,0038 [+0,0023; +0,0057] | 0,76 [0,62; 0,85] | đạt | không đáng kể |
| compound | 100 | AT | +0,0144 [+0,0101; +0,0178] | +0,0103 [+0,0065; +0,0136] | +0,0041 [+0,0028; +0,0052] | 0,72 [0,60; 0,81] | đạt | không đáng kể |

Cách đọc:

- **N = 10:** tỉ lệ replay của AT là 0,82–0,94, gần như trùng với ALDI++ (0,83–0,94). Ở ngân sách này luật khó có thể thất bại: FT với 10 ảnh thấp hơn hẳn mô hình nguồn, nên luồng không nhãn phải thêm hơn +0,045 AP mới kéo tỉ lệ xuống dưới 0,5. Ô này chủ yếu cho thấy FT là baseline yếu ở N = 10.
- **N = 100 là ngân sách có thông tin:** tỉ lệ replay của AT là 0,72 [0,60; 0,81] (compound), 0,77 [0,72; 0,82] (lighting) và 0,88 [0,81; 0,96] (weather). Luồng không nhãn của AT thêm +0,0015 đến +0,0041 AP, đều dưới ngưỡng 0,005.
- **Luồng không nhãn có đóng góp thật nhưng nhỏ:** ở N = 10 nó thêm +0,008 đến +0,011 AP trên lighting và compound (nhãn "có thêm") cho cả hai phương pháp; trên weather thì dưới ngưỡng.
- **Weather:** lợi thế thô của AT so với FT là +0,0574 [+0,0486; +0,0665] ở N = 10 và +0,0131 [+0,0093; +0,0174] ở N = 100; tỉ lệ replay luôn phải được đọc cùng các hiệu số thô và CI này.

#### 7.8.4. Cùng phép phân tách, so với mô hình nguồn

Nguồn: `methods_replay_share_vs_source.csv`. Bảng này phải đi kèm mọi tỉ lệ ở trên. Nó trả lời câu hỏi khác: so với việc không làm gì, mỗi nhánh được bao nhiêu. Tỉ lệ không được nêu khi hơn 5% số lần lấy mẫu lại không xác định (mẫu số quá nhỏ).

| Shift | N | Phương pháp | `adapt` − mô hình nguồn | `replay` − mô hình nguồn | Tỉ lệ replay | Lần lấy mẫu không xác định (trên 1.000) |
|---|---|---|---|---|---|---|
| lighting | 10 | ALDI++ | +0,0093 [+0,0077; +0,0109] | +0,0004 [−0,0009; +0,0020] | 0,05 [−0,09; 0,21] | 0 |
| lighting | 10 | AT | +0,0076 [+0,0061; +0,0090] | −0,0009 [−0,0019; +0,0003] | −0,12 [−0,29; 0,04] | 1 |
| lighting | 100 | ALDI++ | +0,0161 [+0,0149; +0,0176] | +0,0139 [+0,0128; +0,0150] | 0,87 [0,80; 0,91] | 0 |
| lighting | 100 | AT | +0,0156 [+0,0145; +0,0168] | +0,0121 [+0,0112; +0,0133] | 0,78 [0,74; 0,83] | 0 |
| weather | 10 | ALDI++ | +0,0031 [+0,0003; +0,0056] | −0,0004 [−0,0030; +0,0018] | không nêu (mẫu số quá nhỏ) | 908 |
| weather | 10 | AT | +0,0031 [+0,0012; +0,0050] | −0,0005 [−0,0024; +0,0016] | không nêu (mẫu số quá nhỏ) | 976 |
| weather | 100 | ALDI++ | +0,0071 [+0,0049; +0,0093] | +0,0057 [+0,0034; +0,0083] | 0,80 [0,57; 1,07] | 29 |
| weather | 100 | AT | +0,0066 [+0,0045; +0,0084] | +0,0051 [+0,0029; +0,0071] | không nêu (mẫu số quá nhỏ) | 58 |
| compound | 10 | ALDI++ | +0,0109 [+0,0082; +0,0143] | +0,0008 [−0,0020; +0,0039] | 0,07 [−0,22; 0,29] | 0 |
| compound | 10 | AT | +0,0099 [+0,0078; +0,0128] | −0,0008 [−0,0033; +0,0024] | −0,08 [−0,41; 0,20] | 0 |
| compound | 100 | ALDI++ | +0,0192 [+0,0165; +0,0225] | +0,0154 [+0,0132; +0,0181] | 0,80 [0,72; 0,88] | 0 |
| compound | 100 | AT | +0,0179 [+0,0158; +0,0205] | +0,0138 [+0,0118; +0,0163] | 0,77 [0,72; 0,84] | 0 |

- **N = 10:** nhánh replay của cả hai phương pháp không hơn mô hình nguồn (−0,001 đến +0,001), còn `adapt` hơn +0,003 đến +0,011. Tức là so với mô hình nguồn, gần như toàn bộ phần thu được ở N = 10 đến từ luồng không nhãn, và 10 ảnh có nhãn không thêm gì. Lợi thế lớn "so với FT" ở N = 10 là do FT tụt xuống dưới mô hình nguồn, không phải do replay học được gì từ target.
- **N = 100:** replay hơn mô hình nguồn +0,005 đến +0,015 và chiếm 0,77–0,87 phần thu được ở lighting và compound, cho cả hai phương pháp.
- **Weather so với mô hình nguồn:** phần thu được nhỏ (`adapt` của AT +0,0031 [+0,0012; +0,0050] ở N = 10 và +0,0066 [+0,0045; +0,0084] ở N = 100), nên tỉ lệ của AT không được nêu ở cả hai ngân sách.

#### 7.8.5. Đối chứng dương (N = 0, không có nhãn target)

Nguồn: `methods_positive_control.csv`. Ngưỡng: ≥ 0,005 với cận dưới > 0.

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

| Tập test | Mô hình nguồn | `at-replay` chỉ source (N = 0, seed 0) | Chênh lệch | AT `at-adapt` N = 0 (trung bình 2 seed) |
|---|---|---|---|---|
| lighting | 0,2438 | 0,2478 | +0,0040 | 0,2533 |
| weather | 0,3201 | 0,3221 | +0,0020 | 0,3253 |
| compound | 0,2194 | 0,2222 | +0,0028 | 0,2312 |
| source | 0,3422 | 0,3443 | +0,0021 | – |

Đây là số mô tả từ một seed. Nó gợi ý rằng khoảng 24% đến 42% mức tăng của `at-adapt` ở N = 0 so với mô hình nguồn đã có sẵn khi chỉ huấn luyện thêm trên source, không cần ảnh target.

#### 7.8.6. So sánh với nhánh `at-noalign` (mô tả, seed 0)

Nguồn: `at_noalign.csv`.

| Shift | N | Bộ phân biệt miền (`at-adapt` − `at-noalign`) | Pseudo-label (`at-noalign` − `at-replay`) |
|---|---|---|---|
| lighting | 10 | +0,0002 [−0,0007; +0,0004] | +0,0077 [+0,0069; +0,0085] |
| lighting | 100 | −0,0002 [−0,0006; +0,0007] | +0,0034 [+0,0023; +0,0040] |
| weather | 10 | −0,0002 [−0,0010; +0,0007] | +0,0040 [+0,0027; +0,0052] |
| weather | 100 | −0,0002 [−0,0012; +0,0006] | +0,0020 [+0,0009; +0,0033] |
| compound | 10 | −0,0001 [−0,0011; +0,0009] | +0,0104 [+0,0088; +0,0123] |
| compound | 100 | +0,0004 [−0,0008; +0,0013] | +0,0037 [+0,0023; +0,0053] |

Bỏ bộ phân biệt miền không làm thay đổi kết quả: cả sáu hiệu số đều trong khoảng ±0,0005 và mọi CI đều chứa 0. Toàn bộ phần mà luồng không nhãn của AT thêm được là từ pseudo-label. Điều này khớp với việc bộ phân biệt miền được xếp loại "chưa huấn luyện" trong pilot, nên nhánh vẫn giữ tên "công thức AT với phần alignment không có hiệu lực". Đây là so sánh một seed, chỉ mang tính mô tả.

#### 7.8.7. So sánh chéo hai phương pháp: AT so với ALDI++

Nguồn: `methods_cross.csv`. AT − ALDI++ trên cùng 3 seed.

| Shift | N | `adapt`: AT − ALDI++ | `replay`: AT − ALDI++ |
|---|---|---|---|
| lighting | 10 | −0,0017 [−0,0036; +0,0002] | −0,0013 [−0,0021; −0,0003] |
| lighting | 100 | −0,0005 [−0,0018; +0,0007] | −0,0018 [−0,0024; −0,0009] |
| weather | 10 | +0,0000 [−0,0019; +0,0021] | −0,0000 [−0,0012; +0,0012] |
| weather | 100 | −0,0005 [−0,0022; +0,0011] | −0,0007 [−0,0021; +0,0007] |
| compound | 10 | −0,0010 [−0,0027; +0,0010] | −0,0016 [−0,0026; −0,0004] |
| compound | 100 | −0,0013 [−0,0033; +0,0004] | −0,0016 [−0,0027; −0,0004] |

- **Nhánh `adapt`:** không ô nào khác nhau có ý nghĩa; mọi khoảng đều chứa 0.
- **Nhánh `replay`:** `at-replay` thấp hơn replay của ALDI++ từ 0,001 đến 0,002 AP ở lighting và compound (CI không chứa 0), nhưng dưới ngưỡng 0,005; trong CSV cả 12 dòng đều được đánh dấu là không khác nhau. Hai nhánh đối chứng gần như tương đương.

#### 7.8.8. Trên test của source (mức quên)

mAP reliable trên test source; mô hình nguồn đạt 0,3422. Số trong ngoặc là số seed.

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

### 7.9. Được phép nói gì, và không được nói gì

**Được nói (theo luật G, kết luận REPLICATED):**

> Với cả hai phương pháp mean-teacher DAOD đã thử (ALDI++ và Adaptive Teacher), trong giao thức này, phần lớn lợi thế so với fine-tune ở N = 10 và N = 100 ảnh target có nhãn được nhánh đối chứng của chính phương pháp tái tạo lại.

**Phải nói kèm:**

- Hai nhánh đối chứng chỉ khác nhau ở bản weak của ảnh có nhãn. Phương pháp thứ hai lặp lại phép phân tách với một cơ chế luồng không nhãn khác, không phải với một nhánh đối chứng độc lập.
- Nhánh `at-adapt` là "công thức AT với phần alignment không có hiệu lực". Kết quả vì vậy **không** nói gì về các phương pháp dựa vào adversarial alignment đang hoạt động.
- Ở N = 10 luật khó có thể thất bại; N = 100 là ngân sách có thông tin. Tỉ lệ so với mô hình nguồn (mục 7.8.4) và hiệu số replay AT − replay ALDI++ (mục 7.8.7) phải đi cùng mọi tỉ lệ.
- Các luật được viết sau khi đã thấy kết quả ALDI++ nhưng trước mọi run AT.
- Weather luôn đi kèm CI và hiệu số thô.

**Không được nói:**

| Cách nói bị cấm | Lý do |
|---|---|
| "nói chung", hoặc "các phương pháp mean-teacher" mà thiếu "hai phương pháp đã thử" | chỉ có hai phương pháp, một giao thức |
| "lặp lại độc lập" | hai nhánh đối chứng chỉ khác nhau ở bản weak của ảnh có nhãn |
| AT "có alignment đang hoạt động", hoặc bất kỳ đóng góp nào của bộ phân biệt miền | pilot xếp loại "chưa huấn luyện"; sáu hiệu số `at-noalign` trong ±0,0005 với CI chứa 0 |
| "dữ liệu không nhãn có hại" hay "không có ích" | luồng không nhãn thêm +0,008 đến +0,011 AP ở N = 10 trên lighting và compound |
| Bất kỳ phát biểu nào về AT ở N ≥ 1.000 | không có run nào |
| Gộp các ngân sách hoặc các shift thành một con số | luật G cấm gộp |

### 7.10. Giới hạn

- **Bản cài lại, không phải code chính thức**, với backbone, batch và số update khác bài báo gốc (mục 7.2). Kết quả là về "AT trong giao thức này".
- **Bộ phân biệt miền không học được** trong 2.000 update với trọng số 0,1. Luật đã cấm chỉnh lại sau pilot, nên không có nhánh AT nào với alignment hoạt động.
- **Nhánh đối chứng không độc lập:** `at-replay` chỉ khác replay của ALDI++ ở bản weak của ảnh có nhãn.
- **Luật viết sau khi đã thấy kết quả ALDI++**, và ở N = 10 luật khó có thể thất bại.
- **Một độ dài huấn luyện** (2.000 update). Đường cong pilot còn tăng ở update 2.000, nên phần của luồng không nhãn có thể lớn hơn với lịch dài hơn; điều đó áp dụng cho cả ALDI++.
- **Chỉ N = 10 và N = 100**, ba seed mỗi ô; đối chứng dương dùng hai seed.
- **Các so sánh `at-noalign` và `at-replay` chỉ source** dùng một seed và chỉ mang tính mô tả.
- **Một detector, một bộ dữ liệu** (Faster R-CNN R50-FPN, BDD100K).

### 7.11. Vị trí của các file (nhánh `alt-2`)

| Nội dung | Đường dẫn |
|---|---|
| Code AT | `scripts/bdd_at/`, `scripts/train_at.py` |
| Driver pilot, khóa pilot, grid | `scripts/local_at_pilot.py`, `scripts/at_pilot_lock.py`, `scripts/local_at_grid.py` |
| Checklist trước đóng băng, phân tích | `scripts/at_prefreeze_check.py`, `scripts/analyze_rq5_at.py` |
| Test | `tests/test_at.py`, `tests/test_at_grid.py`, `tests/test_analyze_rq5_at.py` |
| Luật và nhật ký quyết định | `.agent/DECISIONS.md` (các mục 2026-11-28, 2026-11-29, 2026-11-30) |
| Thiết kế và hai bản review | `.agent/plans/active/2026-11-27-second-daod-method.md`, `.agent/plans/active/2026-11-27-second-daod-method-notes/` |
| Bảng kết quả (bản sao được theo dõi) | `docs/results/at/`: `methods_replay_share.csv`, `methods_replay_share_vs_source.csv`, `methods_positive_control.csv`, `methods_cross.csv`, `at_noalign.csv`, `summary.json` |
| Kết quả chấm gốc | `runs/local/at/scored/` (được theo dõi từ 2026-11-30), `runs/local/at/analysis/` |
| Ghi chú kết quả (trên `main`) | `docs/results_direction2_vi.md` |


## 8. Kết luận tổng hợp

Phần này gộp những gì nhánh `main`, hướng 1 (`alt-1`) và hướng 2 (`alt-2`) cùng xác lập. Mỗi kết luận được nêu kèm số liệu và phạm vi của nó, theo đúng mức mà các luật trong `.agent/DECISIONS.md` cho phép. Mọi con số là reliable mAP50:95 trên final test và được chép từ các mục 4–7; khoảng trong ngoặc là CI 95%. Mọi kết luận là của một dataset (BDD100K), một detector (Faster R-CNN R50-FPN), một schedule đã chốt (S = 500, E = 3, LR 1e-3, batch 2) và các bản cài lại của ALDI++ và Adaptive Teacher trong giao thức này.

### 8.1. Kết quả chính: ở ngân sách nhãn nhỏ (N = 10 và N = 100), phần lớn lợi thế của domain adaptation so với fine-tune không phải là adaptation

**Kết luận.** Ở hai ngân sách nhãn nhỏ đã thử, N = 10 và N = 100, nhánh đối chứng `replay` (cùng công thức huấn luyện của ALDI++: trộn ảnh source, augmentation mạnh, EMA teacher; không có luồng target không nhãn, không distillation) tái tạo 76–94% lợi thế của ALDI++ **so với fine-tune**, ở cả ba shift và với 3 seed. Điều kiện đã ghi để nêu luận điểm (ALDI++ hơn FT, tỉ lệ replay trên 0,5 với cận dưới CI 95% trên 0,5, không quá 5% lần bootstrap không xác định, ở cả ba shift) thỏa ở cả hai mức N; không ô nào có lần bootstrap không xác định.

| Shift | N | Lợi thế `adapt` − FT (CI 95%) | Phần distillation `adapt` − `replay` (CI 95%) | Tỉ lệ replay so với FT (CI 95%) | Tỉ lệ replay so với mô hình nguồn (CI 95%) |
|---|---:|---:|---:|---:|---:|
| lighting | 10 | +0,0704 (+0,0674; +0,0731) | +0,0088 (+0,0066; +0,0108) | 0,87 (0,85–0,90) | 0,05 (−0,09 đến 0,21) |
| lighting | 100 | +0,0154 (+0,0136; +0,0173) | +0,0021 (+0,0014; +0,0034) | 0,86 (0,78–0,90) | 0,87 (0,80–0,91) |
| weather | 10 | +0,0573 (+0,0495; +0,0666) | +0,0035 (+0,0022; +0,0050) | 0,94 (0,91–0,96) | không xác định (908/1.000) |
| weather | 100 | +0,0137 (+0,0092; +0,0187) | +0,0014 (−0,0004; +0,0031) | 0,90 (0,81–1,04) | 0,80 (0,57–1,07); 29/1.000 lần không xác định |
| compound | 10 | +0,0613 (+0,0546; +0,0678) | +0,0101 (+0,0082; +0,0121) | 0,83 (0,80–0,86) | 0,07 (−0,22 đến 0,29) |
| compound | 100 | +0,0157 (+0,0117; +0,0195) | +0,0038 (+0,0023; +0,0057) | 0,76 (0,62–0,85) | 0,80 (0,72–0,88) |

**Hai cách đọc ở N = 10 phải đi cạnh nhau.** Fine-tune với 10 ảnh và 500 update làm model tệ hơn mô hình nguồn; replay chỉ cần không gây ra thiệt hại đó là đã tái tạo 83–94% lợi thế so với FT.

| Shift | FT(10) − zero-shot (CI 95%) | `replay`(10) − zero-shot (CI 95%) | ALDI++(10) − zero-shot (CI 95%) | ALDI++(0) − zero-shot (CI 95%) |
|---|---:|---:|---:|---:|
| lighting | −0,0612 (−0,0631; −0,0590) | +0,0004 (−0,0008; +0,0020) | +0,0093 (+0,0079; +0,0110) | +0,0091 (+0,0075; +0,0109) |
| weather | −0,0542 (−0,0641; −0,0443) | −0,0004 (−0,0030; +0,0019) | +0,0031 (+0,0002; +0,0059) | +0,0055 (+0,0033; +0,0074) |
| compound | −0,0504 (−0,0572; −0,0433) | +0,0008 (−0,0017; +0,0039) | +0,0109 (+0,0081; +0,0140) | +0,0111 (+0,0085; +0,0141) |

So với mô hình nguồn, replay ở N = 10 không được gì (CI đều chứa 0), còn ALDI++ được +0,003 đến +0,011 AP, không hơn mức của nó khi không có nhãn nào. Lợi thế lớn so với FT ở N = 10 vì vậy chủ yếu là thiệt hại mà FT tự gây ra; 10 ảnh có nhãn không thêm gì, và phần lợi ích nhỏ còn lại là của distillation trên ảnh không nhãn.

**N = 100 là bằng chứng sạch nhất.** FT lúc này xấp xỉ mô hình nguồn ở lighting (+0,0006; CI −0,0014 đến +0,0029) và compound (+0,0035; CI −0,0002 đến +0,0084); ở weather FT vẫn thấp hơn mô hình nguồn (−0,0065; CI −0,0118 đến −0,0017), nên ở weather một phần lợi thế so với FT vẫn là thiệt hại của FT. Replay tái tạo 76–90% lợi thế so với FT và 80–87% lợi ích so với mô hình nguồn.

**Distillation trên ảnh không nhãn có giá trị thật nhưng nhỏ:** khoảng 0,003–0,010 AP khi N ≤ 10, ≤ 0,004 ở N = 100 và về 0 ở N = 1.000.

**Phạm vi và những điều không được nêu:**

- Luận điểm chỉ được nêu ở N = 10 và N = 100, và là phát biểu về lợi thế **so với fine-tune**, không phải về lợi ích so với mô hình nguồn.
- Không nêu ở N = 0: ở đó phần lớn lợi ích không nhãn của lighting và compound đến từ distillation (tỉ lệ replay 0,39 (0,28–0,45) và 0,17 (−0,04 đến 0,35), seed 0); weather không xác định (287/1.000).
- Tỉ lệ trên 0,5 của một *phần thua* (N = 1.000) không phải bằng chứng cho luận điểm.
- Luật về tỉ lệ replay và luận điểm chính được viết ngày 2026-11-21, sau khi đã thấy grid gốc (tỉ lệ của seed 0: 0,82–0,95 ở N = 10 và 0,78–0,86 ở N = 100), nên mang tính mô tả; phần xác nhận độc lập là hai seed mới của nhánh replay.
- Weather là lần lặp lại thứ ba của phép phân tách, không phải phép đo ngưỡng thứ ba; phép phân tách không cần mẫu số recovery.

**Ở N = 1.000 và không nhãn (N = 0):**

| Shift | Δ(0) = ALDI++ − zero-shot (CI 95%) | N_eq của ALDI++ không nhãn (CI 95%) | ALDI++ gốc − FT, N = 1.000 (CI 95%) | ALDI++ cân bằng − FT, N = 1.000 (CI 95%) | ALDI++ − replay, cân bằng (CI 95%) | Kết luận theo luật đã ghi |
|---|---:|---:|---:|---:|---:|---|
| lighting | +0,0091 (+0,0076; +0,0109) | 160 (142–184) | −0,0111 (−0,0123; −0,0092) | −0,0076 (−0,0091; −0,0058) | −0,0012 (−0,0021; −0,0002) | "FT dẫn trước từ N = 1.000" đứng vững |
| weather | +0,0055 (+0,0033; +0,0074) | 349 (240–511) | −0,0032 (−0,0053; −0,0009) | −0,0021 (−0,0038; +0,0002) | −0,0005 (−0,0022; +0,0011) | rút lại: không có khác biệt có ý nghĩa ở N = 1.000 |
| compound | +0,0111 (+0,0084; +0,0141) | 153 (123–182) | −0,0117 (−0,0143; −0,0091) | −0,0074 (−0,0097; −0,0047) | −0,0016 (−0,0035; +0,0007) | "FT dẫn trước từ N = 1.000" đứng vững |

- CI của Δ(0) trong bảng này lấy từ `rq5_delta.csv`; bảng N = 10 ở trên lấy từ `rq5_vs_zero_shot.csv`. Hai phép bootstrap cho cận lệch nhau ở chữ số cuối (lighting 0,0076 và 0,0075; compound 0,0084 và 0,0085); giá trị điểm trùng nhau (xem điểm 23 ở mục 9.4).
- ALDI++ có lợi thế có ý nghĩa ở N ≤ 100 ở cả ba shift; crossover N× theo luật 2026-11-03 nằm trong (100; 1.000] ở cả ba shift. Vị trí này là của cấu hình đã đăng ký. Ở weather, N× chỉ nói rằng lợi thế của ALDI++ mất đi, không nói rằng FT vượt lên.
- Sau khi cân bằng số lượt ảnh target có nhãn (3.000 update), khoảng cách tới FT thu hẹp khoảng một phần ba (31% / 36% / 36% ở lighting / weather / compound) nhưng không mất ở lighting và compound. Distillation không đóng góp gì trên reliable mAP ở N = 1.000.
- Phép cân bằng không tách được số lượt ảnh có nhãn khỏi độ trễ của EMA teacher (sau 3.000 update teacher vẫn mang trọng số 0,9996^3000 ≈ 0,30 của khởi tạo từ source). Vì vậy không kết luận ALDI++ về bản chất kém FT ở N lớn, và không đọc N_eq ở N = 1.000 là ALDI++ dùng nhãn kém hiệu quả hơn FT.
- ALDI++ không nhãn (UDA) đáng giá khoảng 150–350 ảnh có nhãn khi dùng FT với schedule này. ALDI++ với 10 ảnh có nhãn không hơn ALDI++ không nhãn.

### 8.2. Lặp lại với phương pháp thứ hai (hướng 2, `alt-2`)

**Kết luận theo luật G** (ghi ngày 2026-11-28, trước mọi run AT và trước khi nhãn test được mở cho AT, nhưng sau khi đã thấy kết quả ALDI++):

| Phương pháp | N = 10 | N = 100 |
|---|---|---|
| ALDI++ | REPLICATED | REPLICATED |
| Adaptive Teacher | REPLICATED | REPLICATED |

Câu được phép nói:

> Với cả hai phương pháp mean-teacher DAOD đã thử (ALDI++ và Adaptive Teacher), trong giao thức này, phần lớn lợi thế so với fine-tune ở N = 10 và N = 100 ảnh target có nhãn được nhánh đối chứng của chính phương pháp tái tạo lại.

Số liệu của Adaptive Teacher (3 seed mỗi ô, không lần lấy mẫu lại nào không xác định):

| Shift | N | Lợi thế `at-adapt` − FT | Phần luồng không nhãn `at-adapt` − `at-replay` | Tỉ lệ replay của AT | Tỉ lệ replay của ALDI++ | Ô | Luồng không nhãn (AT) |
|---|---:|---:|---:|---:|---:|---|---|
| lighting | 10 | +0,0688 [+0,0666; +0,0709] | +0,0085 [+0,0074; +0,0093] | 0,88 [0,87; 0,89] | 0,87 [0,85; 0,90] | đạt | có thêm |
| lighting | 100 | +0,0149 [+0,0125; +0,0172] | +0,0034 [+0,0025; +0,0043] | 0,77 [0,72; 0,82] | 0,86 [0,78; 0,90] | đạt | không đáng kể |
| weather | 10 | +0,0574 [+0,0486; +0,0665] | +0,0036 [+0,0026; +0,0047] | 0,94 [0,92; 0,95] | 0,94 [0,91; 0,96] | đạt | không đáng kể |
| weather | 100 | +0,0131 [+0,0093; +0,0174] | +0,0015 [+0,0006; +0,0025] | 0,88 [0,81; 0,96] | 0,90 [0,81; 1,04] | đạt | không đáng kể |
| compound | 10 | +0,0603 [+0,0540; +0,0670] | +0,0108 [+0,0090; +0,0125] | 0,82 [0,80; 0,85] | 0,83 [0,80; 0,86] | đạt | có thêm |
| compound | 100 | +0,0144 [+0,0101; +0,0178] | +0,0041 [+0,0028; +0,0052] | 0,72 [0,60; 0,81] | 0,76 [0,62; 0,85] | đạt | không đáng kể |

Đối chứng dương (`adapt` ở N = 0 trừ mô hình nguồn, 2 seed; ngưỡng ≥ 0,005 với cận dưới > 0) đạt ở cả ba shift cho AT: +0,0095 [+0,0086; +0,0106] (lighting), +0,0052 [+0,0037; +0,0067] (weather, chỉ vừa qua ngưỡng) và +0,0119 [+0,0099; +0,0144] (compound).

**Những điều luôn phải nói kèm:**

- Nhánh `at-adapt` là **"công thức AT với phần alignment không có hiệu lực"** (AT recipe with ineffective alignment): pilot xếp bộ phân biệt miền vào loại "chưa huấn luyện" ở cả hai run (trung bình 500 update cuối của loss 1,379 và 1,382, mức đoán ngẫu nhiên là 1,386; độ chính xác cân bằng 0,54 và 0,53). Sáu hiệu số `at-adapt` − `at-noalign` (seed 0, mô tả) đều trong khoảng ±0,0005 với CI chứa 0; toàn bộ phần mà luồng không nhãn của AT thêm được là từ pseudo-label. Kết quả không nói gì về các phương pháp dựa vào adversarial alignment đang hoạt động.
- Hai nhánh đối chứng không độc lập: `at-replay` chỉ khác nhánh replay của ALDI++ ở bản weak của ảnh có nhãn. Phương pháp thứ hai lặp lại phép phân tách với một cơ chế luồng không nhãn khác (pseudo-label cứng thay cho distillation mềm), không phải với một nhánh đối chứng độc lập. Trên cùng 3 seed, `at-replay` thấp hơn replay của ALDI++ từ 0,001 đến 0,002 AP ở lighting và compound (CI không chứa 0, dưới ngưỡng 0,005); ở nhánh `adapt` không ô nào khác nhau có ý nghĩa.
- Ở N = 10 luật khó có thể thất bại (luồng không nhãn phải thêm hơn +0,045 AP mới kéo tỉ lệ xuống dưới 0,5); **N = 100 là ngân sách có thông tin**. Ở đó luồng không nhãn của AT thêm +0,0015 đến +0,0041 AP, đều dưới ngưỡng 0,005.
- So với mô hình nguồn: ở N = 10 nhánh replay của cả hai phương pháp không hơn mô hình nguồn (−0,001 đến +0,001), còn `adapt` hơn +0,003 đến +0,011; ở N = 100 replay chiếm 0,77–0,87 phần thu được ở lighting và compound cho cả hai phương pháp. Ở weather tỉ lệ so với mô hình nguồn của AT không được nêu ở cả hai ngân sách (mẫu số quá nhỏ; 976 và 58 trên 1.000 lần không xác định).
- Weather luôn đi kèm CI và hiệu số thô: lợi thế thô của AT so với FT là +0,0574 [+0,0486; +0,0665] ở N = 10 và +0,0131 [+0,0093; +0,0174] ở N = 100.

**Không được nói:** "nói chung"; "các phương pháp mean-teacher" mà thiếu "hai phương pháp đã thử"; "lặp lại độc lập"; AT "có alignment đang hoạt động" hay bất kỳ đóng góp nào của bộ phân biệt miền; "dữ liệu không nhãn có hại" hay "không có ích" (luồng không nhãn thêm +0,008 đến +0,011 AP ở N = 10 trên lighting và compound); bất kỳ phát biểu nào về AT ở N ≥ 1.000 (không có run nào); một con số gộp các ngân sách hoặc các shift.

### 8.3. Đường cong hiệu quả dữ liệu target và các ngưỡng (kết quả phụ, bối cảnh)

**Mức giảm do shift (RQ1).**

| Shift | Ảnh test | mAP source | mAP(0) | Drop (CI 95%) | Drop tương đối | Gap còn lại theo ceiling E=3 | Gap còn lại theo ceiling E=12 |
|---|---:|---:|---:|---:|---:|---:|---:|
| lighting | 4.869 | 0,3422 | 0,2438 | +0,0984 (+0,0916; +0,1057) | +28,8% | +0,0462 | +0,0433 |
| weather | 933 | 0,3422 | 0,3201 | +0,0221 (+0,0121; +0,0321) | +6,5% | +0,0067 | +0,0112 |
| compound | 756 | 0,3422 | 0,2194 | +0,1228 (+0,1119; +0,1334) | +35,9% | +0,0850 | +0,0844 |

- Không ceiling nào khép được gap về source.
- Tương tác của shift kép: ước lượng điểm +0,0023 AP (−0,0118; +0,0158). Kết luận được phép: dữ liệu này không phát hiện được tương tác nhỏ hơn khoảng 0,014–0,020 AP. Đây không phải bằng chứng rằng shift kép cộng tính.

**Hình dạng đường cong (RQ2).** Với schedule cố định, fine-tune làm model tệ hơn zero-shot ở N ≤ 50 ở cả ba shift, và ở N = 100 với weather; hòa vốn quanh N = 100–250. Từ N = 250 trở lên recovery dương ở cả ba shift với cận dưới CI trên 0 (theo ceiling E=3). Nguyên nhân là schedule: 10 ảnh nhận 500 update, khoảng 100 epoch. Đường cong đo "dữ liệu cộng với lượng huấn luyện tương ứng", không phải riêng dữ liệu.

**Ceiling 3 epoch và 12 epoch.** Không ceiling nào cao hơn đáng kể (≥ 0,005 AP với cận dưới CI trên 0) trên metric chính:

| Shift | Pool | Ceiling E=3 | Ceiling E=12 | E12 − E3 (CI 95%) |
|---|---|---:|---:|---:|
| lighting | toàn pool (18.015) | 0,2960 | 0,2989 | +0,0029 (+0,0014; +0,0041) |
| lighting | pool 1.738 | 0,2777 | 0,2756 | −0,0021 (−0,0031; −0,0007) |
| weather | toàn pool (1.985) | 0,3355 | 0,3310 | −0,0045 (−0,0067; −0,0025) |
| weather | pool 1.738 | 0,3344 | 0,3300 | −0,0044 (−0,0067; −0,0022) |
| compound | toàn pool (1.738) | 0,2572 | 0,2578 | +0,0005 (−0,0021; +0,0037) |

Phép kiểm này chỉ loại trừ undertrain trong khoảng 3 đến 12 epoch ở LR đã chốt. Hai ceiling được trình bày cạnh nhau; không bên nào được chọn là tốt hơn.

**Ngưỡng (RQ3), toàn pool, hai ceiling cạnh nhau.** Ngưỡng theo E=3 là cận dưới; theo E=12 là cận trên ở những bậc lớn, vì các bậc ladder vẫn chỉ huấn luyện 3 epoch. N95 đã bị bỏ.

| Shift | Ngưỡng | Theo ceiling E=3 | Theo ceiling E=12 |
|---|---|---|---|
| lighting | N_BE | 100 (dải CI 100–250) | 100 (dải CI 100–250) |
| lighting | N75 | 5.000 (dải CI 5.000) | 5.000 (dải CI 5.000–10.000) |
| lighting | N90 | 10.000 (dải CI 10.000–18.015) | toàn pool 18.015 (dải CI 18.015) |
| weather | N_BE | 250 (dải CI 250) | không xác định |
| weather | N75 | 1.000 (dải CI 1.000–1.985) | không xác định |
| weather | N90 | không xác định trong pool (> 1.000) | không xác định |
| compound | N_BE | 100 (dải CI 100–250) | 100 (dải CI 100–250) |
| compound | N75 | 1.000 (dải CI 1.000) | 1.000 (dải CI 1.000) |
| compound | N90 | không xác định trong pool (> 1.000) | toàn pool 1.738 (dải CI 1.000–1.738) |

- N_BE = 100 của lighting và compound là hòa vốn sát nút: recovery tại N = 100 là 0,012 (−0,027; 0,053) và 0,092 (−0,012; 0,202) theo ceiling E=3, CI đều chứa 0.
- Fit log-tuyến tính (mô tả, chỉ để nội suy): N75 của lighting trong khoảng 3.570–4.690 ảnh và N90 trong khoảng 9.200–12.800 ảnh, tùy ceiling; compound theo ceiling E=12 có N75 khoảng 680 (530–880) và N90 khoảng 1.240 (980–1.630). Đường cong lighting chưa bão hòa theo dữ liệu.
- **Weather.** Theo ceiling E=3: N_BE = 250, N75 = 1.000 (recovery 0,765; CI 0,662–0,856), N90 không xác định trong pool. Theo ceiling E=12: **không xác định** (mẫu số 0,0109 AP; 339 trong 1.000 lần bootstrap không xác định). Theo AP thô so với zero-shot: −0,0542 (−0,0641; −0,0443) ở N = 10, −0,0065 (−0,0118; −0,0017) ở N = 100, +0,0118 (+0,0088; +0,0142) ở N = 1.000, +0,0154 ở toàn pool E=3 và +0,0109 ở toàn pool E=12.
- Mỗi ngưỡng là của một schedule cụ thể (S = 500, E = 3), không phải của riêng dữ liệu.

### 8.4. Điều gì quyết định lượng dữ liệu target cần thiết

**Những yếu tố đo được trên `main`:**

- **Schedule.** Recovery âm ở N nhỏ và vị trí hòa vốn là hệ quả của 500 update cố định; số update tăng theo N khi N ≥ 500. E = 3 được chọn với biên rất mỏng (E2 nằm ngoài δ = 0,005 đúng 0,0001).
- **Độ lớn ceiling và cỡ pool, không phải tốc độ học (RQ4, theo ceiling E=3).** Ở cùng cỡ pool 1.738, lighting và compound hồi phục gần như cùng tốc độ; weather chậm hơn ở N = 250 và N = 500 nhưng bắt kịp ở N = 1.000. Cả ba shift cùng có N75 = 1.000 (weather: dải CI 1.000–1.738) và N90 không xác định trong pool (> 1.000):

| N | lighting | weather | compound |
|---|---:|---:|---:|
| 250 | 0,504 (0,442; 0,568) | 0,241 (0,050; 0,383) | 0,521 (0,462; 0,584) |
| 500 | 0,673 (0,625; 0,719) | 0,543 (0,420; 0,648) | 0,658 (0,605; 0,713) |
| 1.000 | 0,850 (0,805; 0,904) | 0,824 (0,709; 0,920) | 0,866 (0,820; 0,913) |

  Theo ceiling E=12 ở pool 1.738: lighting có N75 = N90 = 1.000, compound có N75 = 1.000 và N90 = 1.738, weather không xác định (mẫu số 0,0099 AP).
- **Source model.** Với 1.000 ảnh target, fine-tune khởi tạo từ COCO vẫn thấp hơn zero-shot ở cả ba shift (0,2199 so với 0,2438 ở lighting; 0,2673 so với 0,3201 ở weather; 0,1983 so với 0,2194 ở compound). Mọi ngân sách trong nghiên cứu là ngân sách đặt trên một source model.
- **Thứ tự giữa các lớp phụ thuộc ceiling.** Ở lighting tại N = 1.000, pedestrian hồi phục chậm nhất theo ceiling E=3 (0,46), còn theo ceiling E=12 thì traffic light chậm nhất (0,44) và pedestrian đạt 0,54 (0,40; 0,69).

**Hướng 1 (`alt-1`), phân tích (a) và (b). Mọi cách đọc là mô tả, không phải kiểm định xác nhận** (luật được viết sau khi đã biết kết quả từng bậc của RQ1–RQ5).

| Ý | Kết quả, đọc theo luật đã ghi |
|---|---|
| (a) Instance có nhãn hay số ảnh | Mật độ pedestrian khớp số của giảng viên: source 13.170 trên 9.804 ảnh (1,34 mỗi ảnh), lighting 12.265 trên 18.015 ảnh (0,68 mỗi ảnh). Phép đọc chính (`within`: cùng shift, cùng lớp, cùng bước ảnh, chỉ khác seed; 275 quan sát): hệ số +0,0055 [−0,0017; +0,0143] AP mỗi đơn vị Δln(instance), khoảng phủ 0, nên kết luận là **"không phát hiện tác động của instance ở cùng bước ảnh"**. Độ nhạy thấp; không loại trừ được tác động của mật độ. |
| (a) Con số 0,46 của pedestrian ban đêm | 0,46 [0,35; 0,56] là so với ceiling toàn pool 3 epoch (18.015 ảnh); so với ceiling matched-pool 3 epoch (1.738 ảnh) cùng các run đó đạt 0,75 [0,56; 1,03], gần weather 0,85 [0,62; 1,07] (compound không xác định, 120/1.000). Ceiling giải thích mức, không giải thích phần còn lại. |
| (b) Độ dốc ln SD theo ln N (`power_fpc`, reliable) | compound −0,65 [−0,96; −0,34] (phủ −1/2, dưới 0); weather −0,87 [−1,18; −0,56] (dốc hơn −1/2); lighting −0,14 [−0,33; +0,04] (gần phẳng, nhưng ở mức rất thấp ngay từ N = 10: SD 1,19 ×10⁻³). Độ dốc gộp không được đọc riêng. |
| (b) Floor so với nhiễu huấn luyện | Nhiễu huấn luyện gộp của reliable mAP: 0,34 [0,19; 1,25] ×10⁻³. σ_floor của compound và weather bằng 0; của lighting là 1,49 [0,95; 2,03] ×10⁻³ (khoảng 0,03 đơn vị recovery). Theo luật, floor của cả ba shift **không rõ ràng cao hơn nhiễu huấn luyện**. |

Phát biểu được phép và phần phải nói kèm:

- Dữ liệu hiện có chưa đủ để nói ngưỡng tính theo ảnh là một artefact mật độ của BDD100K, và cũng không loại trừ được điều đó. Không nói con số 0,46 "không phải do mật độ". Không nói lớp nào "đi theo" biến nào.
- Trong số các subset ngẫu nhiên, ở N lớn không còn phần phân tán phụ thuộc subset nào rõ ràng cao hơn nhiễu huấn luyện. Luôn nói kèm: SD trên các subset ngẫu nhiên không chặn được mức active selection có thể đạt, và nhiễu huấn luyện được giả định không phụ thuộc N (chỉ đo ở toàn pool). Kết quả trả lời câu "subset ngẫu nhiên nào được chọn có quan trọng không", không trả lời câu "active learning có vô ích không".

### 8.5. Source retention

**Fine-tune quên source ở mọi ngân sách; ALDI++ và replay gần như không quên** (thay đổi reliable mAP trên source test so với source model 0,3422; trung bình seed):

| N | FT: lighting / weather / compound | ALDI++ (`adapt`): lighting / weather / compound | `replay` (3 seed): lighting / weather / compound |
|---:|---|---|---|
| 10 | −0,0551 / −0,0579 / −0,0547 | −0,0039 / −0,0026 / −0,0032 | −0,0033 / −0,0031 / −0,0032 |
| 100 | −0,0192 / −0,0176 / −0,0216 | −0,0018 / −0,0009 / −0,0018 | −0,0007 / +0,0001 / −0,0004 |
| 1.000 | −0,0123 / −0,0061 / −0,0157 | −0,0010 / −0,0001 / −0,0014 | (số update gốc: chỉ seed 0) |
| toàn pool, E=3 | −0,0260 / −0,0054 / −0,0182 | | |
| toàn pool, E=12 | −0,0429 / −0,0147 / −0,0324 | | |

- Quên nặng nhất ở N = 10 và nặng hơn ở 12 epoch so với 3 epoch. Với 3.000 update ở N = 1.000, thay đổi trên source test của ALDI++ là −0,004 / −0,002 / −0,004 AP (lighting / weather / compound), của replay là 0,000 / +0,001 / 0,000.
- Với Adaptive Teacher (N = 0, 10, 100), mọi nhánh giữ mAP trên source trong khoảng 0,004 so với mô hình nguồn; AT không quên source nhiều hơn ALDI++. Retention chưa được phân tích theo hai trục cho AT.

**Hai trục target và source (hướng 1, phân tích (c), mô tả).** Retention = mAP trên source test chia cho 0,3422. So sánh từng cặp với FT ở cùng N, theo luật đã ghi (Δ = nhánh so sánh trừ FT):

| N | Δ target mAP (nhánh so sánh − FT) | Δ retention | Kết luận theo luật |
|---:|---|---|---|
| 10 | +0,0512 đến +0,0704 AP | +0,150 đến +0,162 | trội hơn, cả ba shift, cả `adapt` và `replay` |
| 100 | +0,0119 đến +0,0157 AP | +0,049 đến +0,062 | trội hơn, cả ba shift, cả `adapt` và `replay` |
| 1.000 (số update gốc) | −0,0032 đến −0,0125 AP | +0,018 đến +0,050 | đánh đổi, cả ba shift |
| 1.000 (cân bằng lượt ảnh có nhãn) | lighting −0,0076 [−0,0089; −0,0057]; compound −0,0074 [−0,0098; −0,0046]; weather −0,0021 [−0,0040; +0,0002] (`adapt_matched` − FT) | +0,025 [+0,020; +0,030]; +0,034 [+0,029; +0,041]; +0,011 [+0,006; +0,016] | lighting và compound: đánh đổi; weather: không rõ thứ tự |
| 5.000 (chỉ lighting, `adapt` − FT) | −0,0096 [−0,0108; −0,0080] | +0,027 [+0,022; +0,031] | đánh đổi |

Bảng đầy đủ theo từng shift, từng nhánh, kèm CI 95% của mọi ô, nằm ở mục 6.6.3.

- **N = 10 và 100:** ALDI++ và replay trội hơn FT ở cả ba shift, trên cả hai trục. "Trội hơn" ở N = 10 chủ yếu do FT sụp: retention của FT với 10 ảnh là 0,840 (compound), 0,831 (weather) và 0,839 (lighting).
- **N = 1.000 (và lighting N = 5.000):** đánh đổi; FT cao hơn trên target, ALDI++ và replay giữ source tốt hơn. Sau khi cân bằng số lượt ảnh có nhãn, compound và lighting vẫn là đánh đổi; ở weather là không rõ thứ tự.
- **FT 12 epoch** có retention thấp nhất trong các điểm có recovery dương: 0,905 ở compound và 0,875 ở lighting (weather 0,957).
- **Retention cao đến từ việc ôn lại ảnh source, không phải adaptation.** Mỗi update của ALDI++ và replay có một ảnh source có nhãn; replay không có adaptation nhưng giữ source ít nhất ngang ALDI++ (ở N = 100: 0,999 so với 0,995 ở compound, 1,000 so với 0,997 ở weather, 0,998 so với 0,995 ở lighting). Hai trục đo đánh đổi của **từng công thức huấn luyện như đã chạy**, không đo riêng phần adaptation. Điều này khớp với phép phân tách ở 8.1.
- Kết quả khớp với dự đoán của giảng viên ở mức mô tả; đây không phải kiểm định, vì chiều target đã biết từ các bảng RQ5 trước khi luật được viết.

## 9. Giới hạn và việc còn mở

### 9.1. Giới hạn về phạm vi

1. **Một dataset, một detector, một schedule.** Mọi kết quả là của BDD100K với Faster R-CNN R50-FPN ở 1280×720 và schedule đã chốt; không có dữ liệu nào để nói về dataset hay detector khác. Nhãn dùng bản phát hành 2018 của BDD100K (đã được thay bằng det_20; giữ bản 2018 là quyết định có ghi lại).
2. **Ngân sách đã thử.** Luận điểm chính chỉ được đánh giá ở N = 10 và N = 100. Thí nghiệm cân bằng lượt ảnh có nhãn chỉ có ở N = 1.000; ở lighting N = 5.000 chưa có thí nghiệm cân bằng. Adaptive Teacher chỉ có N = 0, 10, 100; không có run AT nào ở N ≥ 1.000.
3. **Mọi ngân sách đặt trên một source model.** Với 1.000 ảnh target, khởi tạo từ COCO vẫn thấp hơn zero-shot ở cả ba shift; các ngưỡng không cho biết một detector không có source model cần bao nhiêu ảnh target.
4. **Bản cài lại, không phải code gốc**, cho cả ALDI++ và Adaptive Teacher, với các khác biệt đã khai báo (ảnh cố định 1280×720, không multiscale, không burn-in, batch 2 + 2, LR 1e-3; với AT còn có R50-FPN và P2 thay cho VGG16/R101 và res4, 2.000 update thay cho hơn 50 nghìn update). Kết quả là về hai phương pháp này "trong giao thức này".
5. **Ảnh gần trùng và phụ thuộc địa lý/video giữa các split chưa được kiểm tra**; các hash chỉ loại trừ trùng lặp chính xác.

### 9.2. Giới hạn của schedule, ceiling và ngưỡng

6. **E = 3 được chọn với biên 0,0001 AP.** Với E = 2, mọi bậc N ≥ 500 sẽ nhận số update ít hơn một phần ba.
7. **Schedule cố định gây recovery âm ở N nhỏ** (500 update cho 10 ảnh, khoảng 100 epoch), và số update tăng theo N khi N ≥ 500. Mỗi ngưỡng là của schedule này, không phải của riêng dữ liệu.
8. **Lợi thế của DAOD ở N nhỏ phụ thuộc vào schedule FT.** Một FT có số update tỉ lệ theo N có thể cũng thu hẹp khoảng cách như replay; thí nghiệm này chưa được chạy.
9. **Ceiling là ceiling của schedule.** Các bậc ladder chỉ huấn luyện 3 epoch; ceiling 12 epoch của lighting (khoảng 216.000 lượt ảnh) vẫn ngắn hơn nhiều so với schedule 1× chuẩn. Phép kiểm E12 − E3 chỉ loại trừ undertrain trong khoảng 3 đến 12 epoch ở LR đã chốt.
10. **N90 không xác định trong pool** cho weather và compound theo ceiling E=3; theo ceiling E=12, N90 của lighting và compound chỉ đạt ở bậc toàn pool.
11. **Fit log-tuyến tính chỉ mang tính mô tả** (luật chọn vùng fit viết sau khi đã thấy đường cong; vùng fit chỉ có 4–7 điểm; fit trên ba bậc thấp dự đoán cao hơn các bậc lớn của lighting, tới +0,020 tại bậc ceiling).
12. **Phép kiểm tương tác của shift kép yếu:** chỉ phát hiện được tương tác từ khoảng 0,014–0,020 AP, tức khoảng 63–91% drop của weather.

### 9.3. Weather: khoảng cách nhỏ

13. **Ô weather gần như rỗng.** Khoảng cách zero-shot ở gate là 0,032 AP (CI 0,024–0,041), nhỏ nhất trong ba shift; drop trên test là 0,0221 (0,0121; 0,0321). Mẫu số recovery là 0,0154 AP (1,54 lần ngưỡng 0,01) theo ceiling E=3 và 0,0109 AP theo ceiling E=12; ở pool 1.738 theo E=12 là 0,0099, dưới ngưỡng.
14. **Weather theo ceiling 12 epoch: không xác định** (339 trong 1.000 lần bootstrap của đường recovery không xác định). Mọi kết quả weather phải đi kèm CI và thay đổi AP thô. Theo lớp, traffic sign của weather không xác định ngay với ceiling E=3 (mẫu số 0,0089).
15. **Trong RQ5,** trừ N = 10, mọi Δ của weather đều nhỏ về AP tuyệt đối (|Δ| ≤ 0,014); Δ(0) = 0,0055 chỉ vừa qua ngưỡng 0,005; ở N = 1.000 sau khi cân bằng không còn khác biệt có ý nghĩa với FT. Đối chứng dương của AT ở weather cũng chỉ vừa qua ngưỡng (+0,0052).

### 9.4. Giới hạn của phép phân tách (RQ5 và hướng 2)

16. **Số lượt ảnh có nhãn không cân bằng ở N lớn trong grid gốc** (ở N = 1.000 FT thấy khoảng 3.000 lượt ảnh target có nhãn, `adapt`/`replay` khoảng 2.000). Thí nghiệm cân bằng không tách được số lượt ảnh có nhãn khỏi độ trễ của EMA teacher.
17. **Luật về tỉ lệ replay và luận điểm chính được viết sau khi đã thấy grid gốc** (kể cả tỉ lệ của seed 0), nên mang tính mô tả; dữ liệu mới so với luật chỉ là seed 1 và 2 của nhánh replay và các run cân bằng.
18. **Số seed.** 3 seed lấy mẫu cho mỗi bậc, 2 seed cho mỗi ceiling. Bảng attribution theo từng ô chỉ dùng seed 0; `replay` ở N = 0 và ở N = 1.000 với số update gốc chỉ có seed 0. Đối chứng dương dùng 2 seed; các so sánh `at-noalign` và `at-replay` chỉ source dùng 1 seed và chỉ mang tính mô tả.
19. **Bộ phân biệt miền của AT không có hiệu lực.** Nó không học được trong 2.000 update với trọng số 0,1; luật cấm chỉnh lại sau pilot, nên không có nhánh AT nào với alignment hoạt động. Nhánh được gọi là "công thức AT với phần alignment không có hiệu lực", và kết quả không nói gì về adversarial alignment đang hoạt động.
20. **Hai nhánh đối chứng không độc lập:** `at-replay` chỉ khác replay của ALDI++ ở bản weak của ảnh có nhãn.
21. **Luật G viết sau khi đã thấy kết quả ALDI++** (`replay` − FT đã biết trước: 0,051–0,062 ở N = 10; 0,012–0,013 ở N = 100), và ở N = 10 luật khó có thể thất bại.
22. **Một độ dài huấn luyện cho DAOD** (2.000 update). Đường cong pilot của AT còn tăng ở update 2.000 (và ở pilot ALDI++, N = 100 còn tăng nhẹ sau T), nên phần của luồng không nhãn có thể lớn hơn với lịch dài hơn; điều đó áp dụng cho cả hai phương pháp.
23. **CI giữa các bảng lệch nhau ở chữ số cuối** khi cùng một chênh lệch được tính trong các phép bootstrap khác nhau; giá trị điểm thì trùng nhau.

### 9.5. Giới hạn của hướng 1: chỉ mô tả

24. **Mô tả, không phải xác nhận.** Luật đọc được ghi trước khi ba phân tích chạy, nhưng sau khi đã biết kết quả từng bậc của RQ1–RQ5. Không kết quả nào của hướng 1 được trình bày như kiểm định xác nhận.
25. **Phân tích (a) có độ nhạy thấp:** phép đọc chính chỉ dựa vào khác biệt giữa 3 seed ở cùng bước ảnh và gộp bốn lớp; các đặc tả gộp lẫn với vị trí trên ladder; không có run nào thay đổi mật độ instance một cách có kiểm soát.
26. **Phân tích (b):** khoảng tin cậy của độ dốc và của mô hình phương sai là xấp xỉ (các bậc lồng nhau; trên dữ liệu tổng hợp độ phủ khoảng 89%, không phải 95%); nhiễu huấn luyện chỉ đo từ 2 seed mỗi shift ở toàn pool; giả định nhiễu không phụ thuộc N chưa được kiểm tra; kích thước test khác nhau giữa các shift có thể góp phần làm SD ở lighting thấp hơn; SD trên các subset ngẫu nhiên không chặn được mức active selection có thể đạt.
27. **Phân tích (c):** retention đo đánh đổi của từng công thức như đã chạy, trong đó ALDI++ và replay có ôn lại ảnh source; replay ở N = 1.000 chỉ có seed 0; Pareto front chỉ dựa trên ước lượng điểm; retention chưa được phân tích theo cách này cho AT.

### 9.6. Việc còn mở

- **Bài báo chưa được biên dịch.** Bản LaTeX ở `docs/overleaf/` (bản đầy đủ) và `docs/overleaf_8p/` (bản rút gọn theo mẫu IEEE) mới được kiểm tra tĩnh vì máy này không có TeX; lần biên dịch đầu tiên và việc kiểm tra số trang phải làm trên Overleaf.
- **Kết quả của hai hướng nằm trên hai nhánh riêng.** Trên `main` chỉ có hai ghi chú kết quả của chúng; các bảng CSV, hình, code và nhật ký quyết định của từng hướng nằm trên nhánh `alt-1` và `alt-2` tương ứng.
- **Các thí nghiệm chưa chạy mà phần giới hạn của các ghi chú nêu ra:** FT với số update tỉ lệ theo N (điểm 8); thí nghiệm cân bằng ở lighting N = 5.000; một run có active selection (để trả lời "active learning có vô ích không"); một run thay đổi mật độ instance có kiểm soát; một nhánh AT với alignment hoạt động; AT ở N ≥ 1.000; DAOD với lịch dài hơn 2.000 update. Mỗi việc này cần GPU và phải được duyệt trước khi chạy.

## Phụ lục: nơi lưu số liệu

Đường dẫn tính từ gốc repo. File chỉ có trên một nhánh được đọc bằng `git show origin/<nhánh>:<đường dẫn>`.

### Nhánh `main`

| Nội dung | Đường dẫn |
|---|---|
| Mô tả thư mục kết quả | `docs/results/README.md` |
| RQ1: drop và gap còn lại | `docs/results/campaign/rq1_drop.csv` |
| Mẫu số của recovery | `docs/results/campaign/recovery_denominator.csv` |
| RQ2, RQ4: recovery theo bậc, theo lớp, theo bốn ceiling | `docs/results/campaign/recovery_points.csv` |
| RQ3: ngưỡng N_BE, N75, N90 | `docs/results/campaign/thresholds.csv` |
| Ceiling E=12 so với E=3 | `docs/results/campaign/ceiling_e12_vs_e3.csv` |
| Fit log-tuyến tính và kiểm tra ngoài mẫu | `docs/results/campaign/fits.csv`, `docs/results/campaign/fit_holdout.csv` |
| Quên source của FT | `docs/results/campaign/forgetting.csv`, `docs/results/campaign/forgetting_e12.csv` |
| Đối chứng khởi tạo COCO | `docs/results/campaign/controls.csv` |
| Tóm tắt campaign (gồm khóa `interaction`) | `docs/results/campaign/summary.json` |
| Hình đường cong recovery | `docs/results/campaign/recovery_lighting.png`, `recovery_lighting_e12.png`, `recovery_weather.png`, `recovery_compound.png`, `recovery_compound_e12.png` |
| RQ5: Δ(N) và theo lớp | `docs/results/rq5/rq5_delta.csv`, `docs/results/rq5/rq5_delta_per_class.csv` |
| RQ5: attribution seed 0 | `docs/results/rq5/rq5_attribution.csv` |
| RQ5: tỉ lệ replay so với FT, so với mô hình nguồn, sau khi cân bằng | `docs/results/rq5/rq5_replay_share.csv`, `docs/results/rq5/rq5_replay_share_vs_source.csv`, `docs/results/rq5/rq5_replay_share_matched.csv` |
| RQ5: mọi nhánh so với zero-shot | `docs/results/rq5/rq5_vs_zero_shot.csv` |
| RQ5: thí nghiệm cân bằng lượt ảnh có nhãn | `docs/results/rq5/rq5_matched_passes.csv`, `docs/results/rq5/rq5_matched_passes_per_class.csv` |
| RQ5: N_eq | `docs/results/rq5/rq5_equivalent_budget.csv` |
| RQ5: quên source | `docs/results/rq5/rq5_forgetting.csv`, `docs/results/rq5/rq5_forgetting_revision.csv` |
| Tóm tắt RQ5 | `docs/results/rq5/summary.json` |
| Hình RQ5 | `docs/results/rq5/rq5_lighting.png`, `rq5_weather.png`, `rq5_compound.png` |
| Kết quả chấm gốc của ba plan (metrics và mảng bootstrap) | `runs/local/campaign/scored/`, `runs/local/rq5/scored/`, `runs/local/revision/scored/` |
| Ghi chú kết quả | `docs/results_local_rq1_rq4_vi.md`, `docs/results_rq5_vi.md`, `docs/results_direction1_vi.md`, `docs/results_direction2_vi.md` |
| Nhận xét của giảng viên | `docs/review_2026-11-21_lecturer_vi.md` |
| Luật và quyết định | `.agent/DECISIONS.md` |
| Manifest và hash của split | `data/split_reference/` |
| Bài báo (LaTeX) | `docs/overleaf/`, `docs/overleaf_8p/` |

### Nhánh `alt-1` (hướng 1)

| Nội dung | Đường dẫn |
|---|---|
| (a) Mật độ instance trong pool | `docs/results/direction1/instances/instance_pool_density.csv` |
| (a) Số instance theo run và seed | `docs/results/direction1/instances/instance_counts.csv` |
| (a) Instance và recovery theo lớp dọc ladder | `docs/results/direction1/instances/instance_recovery.csv`, `instance_recovery.png` |
| (a) Các bước giữa hai bậc liền nhau | `docs/results/direction1/instances/instance_transitions.csv` |
| (a) Hồi quy | `docs/results/direction1/instances/instance_regression.csv`, `instance_summary.json` |
| (b) SD theo bậc và theo lớp | `docs/results/direction1/seed_spread/seed_spread.csv` |
| (b) Độ dốc | `docs/results/direction1/seed_spread/seed_spread_fit.csv` |
| (b) Nhiễu huấn luyện và mô hình có floor | `docs/results/direction1/seed_spread/seed_spread_floor.csv`, `seed_spread_summary.json` |
| (b) Hình | `docs/results/direction1/seed_spread/seed_spread_reliable.png`, `seed_spread_classes.png` |
| (c) Mọi điểm (target, source) | `docs/results/direction1/retention/retention_points.csv` |
| (c) So sánh từng cặp với FT | `docs/results/direction1/retention/retention_paired.csv` |
| (c) Mốc tham chiếu và Pareto front | `docs/results/direction1/retention/retention_summary.json` |
| (c) Hình | `docs/results/direction1/retention/retention_lighting.png`, `retention_weather.png`, `retention_compound.png` |
| Script | `scripts/analyze_instances.py`, `scripts/analyze_seed_spread.py`, `scripts/analyze_retention.py` |
| Ghi chú kết quả; báo cáo quá trình | `docs/results_direction1_vi.md`; `docs/direction1_report_vi.md` |
| Luật đọc và quyết định | `.agent/plans/active/2026-11-24-direction-1-analyses.md`; `.agent/DECISIONS.md` mục 2026-11-25 |

### Nhánh `alt-2` (hướng 2)

Danh sách file đầy đủ của hướng 2 (code AT, driver pilot và grid, checklist, test, bảng kết quả trong `docs/results/at/`, kết quả chấm gốc `runs/local/at/scored/`, luật G và nhật ký quyết định, bản thiết kế) nằm ở mục 7.11. Ghi chú kết quả `docs/results_direction2_vi.md` có trên `main`.


