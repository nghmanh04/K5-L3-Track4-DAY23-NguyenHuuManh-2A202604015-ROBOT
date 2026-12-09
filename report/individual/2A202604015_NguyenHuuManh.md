# Day 23 · Báo cáo · nhánh ROBOT

- Họ tên: Nguyễn Hữu Mạnh
- MSSV: 2A202604015
- Lớp: K5-L3, Track 4
- Nhánh chính: ROBOT
- Dùng AI: Codex hỗ trợ đọc dự án, cài đặt toàn bộ TODO và bonus, chạy kiểm thử/thí nghiệm, phân tích CSV và soạn báo cáo. Các dự đoán dưới đây do AI hỗ trợ lập và được runner ghi trước từng thí nghiệm; không trình bày chúng như suy nghĩ cá nhân đã có trước khi dùng AI.
- Môi trường: Python 3.12.8, NumPy 2.5.5, SciPy 1.18.1, pytest 9.2.0, Windows AMD64.
- Seed tuning: 547703, 686162, 295217, 22204. Seed eval: 447089, 59690, 38606, 718539.

Tất cả số trong bảng là trung bình 4 seed của split và mật độ ghi ở bảng, lấy trực tiếp từ `src/robot/results.json` và CSV máy sinh. IDSW/FP có phần thập phân vì lấy trung bình. Không sửa tracker, simulator, tests, runner, verifier hay metric được cho sẵn.

## 1. TODO

Kết quả lần kiểm thử đầu sau cài đặt: `27 passed in 5.91s` (`python -m pytest -q tests`). Cả 8 TODO và test bonus Re-ID đều qua.

Đã cài mô hình CV với Q theo gia tốc từng trục; update Joseph và NIS dùng phép giải hệ tuyến tính; cost IoU có gate; Hungarian/greedy; vòng đời; ByteTrack hai tầng; trộn ngoại hình, EMA chuẩn hoá; và homography chỉ dời tâm. `reid_lookup` tìm cosine distance nhỏ nhất trong gallery, nhận ID khi khoảng cách không vượt ngưỡng.

TODO khó nhất về mặt thiết kế là TODO 4: phải gate trước khi tối ưu. Nếu giải `[[0.49,0.51],[0,0.49]]` rồi mới lọc ở ngưỡng 0.5 sẽ mất một cặp hợp lệ; gate trước giữ hai cặp đường chéo. Không có lỗi thuật toán quan sát được ở lần test đầu, nên không bịa một “lỗi đầu tiên”; trở ngại thực tế ban đầu là máy chưa có Python gọi được.

## 2. Bộ lọc · thí nghiệm A

**Dự đoán ban đầu:** Tôi dự đoán q=1.2, r=0.03 cho HOTA tốt hơn mặc định: q lớn giúp mô hình vận tốc không đổi theo kịp ảnh khi robot quay, còn r nhỏ hơn giảm độ trễ box. Tuy nhiên NIS có thể lớn hơn 4 vì chưa bù chuyển động camera.

|  | cấu hình | HOTA tuning normal | HOTA eval normal | NIS eval normal |
|---|---|---|---|---|
| mặc định | q 0.6 · r 0.06 | 0.2941 | 0.2812 | 2.5878 |
| chọn | q 0.6 · r 0.015 | 0.3155 | 0.3126 | 19.8435 |

Q được dựng bằng `G diag(σa²) Gᵀ`, với σa = q·h cho tâm và q·h/4 cho kích thước; R = (r·max(h,8))² I₄. Runner chọn HOTA lớn nhất trên tuning: q=0.6, r=0.015. Cấu hình dự đoán q=1.2, r=0.03 cũng đạt HOTA tuning 0.3155 ở độ chính xác lưu, nhưng cấu hình được runner chọn là ô xuất hiện trước. Dự đoán đúng về việc giảm r và tăng tính bám so với mặc định, không đúng duy nhất về ô được chọn.

NIS eval của ô chọn là 19.8435, cao hơn 4 tới 15.8435, xấp xỉ 4.96 lần: bộ lọc khai báo bất định thấp hơn sai lệch quan sát. Chọn theo HOTA không đồng nghĩa chọn theo nhất quán thống kê. A chưa bù camera; CV phải gánh cả chuyển động robot, phối cảnh, người đổi hướng và ghép nhầm. Nhiễu detector cũng không đồng nhất giữa tâm và kích thước như giả thiết R đẳng hướng.

Hai ô q=0.6,r=0.015 và q=1.2,r=0.03 có cùng q/r=40: HOTA tuning đều 0.3155, nhưng NIS tuning là 18.4465 và 4.7707. Tăng đồng thời độ lệch chuẩn Q/R hai lần làm phương sai tăng bốn lần; gain tương đối có thể gần như giữ nguyên sau quá độ, còn NIS giảm gần bốn lần vì S lớn hơn. Không hoàn toàn bất biến do prior vận tốc ban đầu không cùng co giãn và các lần ghép có thể thay đổi. Vì vậy chỉ xét tỉ lệ q/r bỏ sót thang bất định tuyệt đối.

NIS chỉ lấy các update đã được ghép: gate IoU loại các cặp lệch hình học lớn, tối ưu gán thiên về cặp gần, nên tập mẫu có chọn lọc; ghép sai có thể kéo NIS lên. Đây không phải mẫu χ² độc lập, không cắt ngọn để kết luận chỉ bằng một con số. Sau C, NIS eval normal vẫn 12.4798 dù HOTA đã 0.4330: cải thiện association chưa giải quyết xong hiệu chuẩn Q/R.

## 3. Liên kết · thí nghiệm B

**Dự đoán ban đầu:** Tôi dự đoán bù chuyển động camera tăng HOTA nhiều nhất vì robot quay làm cả ảnh trượt hàng chục pixel mỗi khung. ByteTrack cứu người bị che có score thấp; ngoại hình hỗ trợ lúc cắt nhau. Hungarian chỉ hơn greedy ít khi gate còn ít ứng viên, nhưng dense có thể tăng khác biệt.

| bậc | HOTA eval normal | IDF1 normal | IDSW normal | HOTA eval dense |
|---|---|---|---|---|
| IoU · greedy · 1 tầng | 0.3017 | 0.3491 | 168.0000 | 0.2557 |
| IoU · Hungarian · 1 tầng | 0.3125 | 0.3637 | 167.0000 | 0.2621 |
| + ByteTrack 2 tầng | 0.3126 | 0.3645 | 167.7500 | 0.2678 |
| + ngoại hình (ReID) | 0.3227 | 0.3744 | 159.2500 | 0.2719 |
| + bù chuyển động camera | 0.4119 | 0.4460 | 81.0000 | 0.3409 |
| + ReID + CMC | 0.4189 | 0.4555 | 72.0000 | 0.3451 |

Các hàng đều dùng q,r đã chọn ở A, n_init=3,max_age=30. So hai hàng liên tiếp, HOTA tăng nhiều nhất từ “+ ngoại hình” sang “+ bù chuyển động camera”: +0.0892 normal, +0.0690 dense. Tuy nhiên đây không phải phép thêm một thành phần thuần túy: mã lưới B đặt hàng CMC dùng ngoại hình=False. So có kiểm soát, thêm CMC vào ByteTrack tăng 0.3126→0.4119 (+0.0993) normal và 0.2678→0.3409 (+0.0731) dense; thêm CMC vào ngoại hình tăng 0.3227→0.4189 (+0.0962) và 0.2719→0.3451 (+0.0732). Dự đoán CMC quan trọng nhất được ủng hộ ở cả hai mật độ.

Robot quay 0.05 rad mỗi khung làm tâm ảnh trượt khoảng 600·tan(0.05)≈30 pixel; so với box người xa chỉ rộng vài chục pixel, gate IoU dễ loại đúng người. CMC dời tâm theo homography từ odometry trước khi ghép. Ngoại hình hỗ trợ lúc chồng box nhưng không cứu cặp đã bị gate IoU loại; ByteTrack cứu phép đo score thấp với gate tầng hai chặt hơn và không cho chúng sinh track mới.

Hungarian so với greedy ở một tầng: HOTA eval normal +0.0108, IDF1 +0.0146, IDSW giảm 168→167; dense HOTA +0.0064, IDF1 +0.0077, IDSW giảm 254→253. Đây là lợi ích vừa phải, không phải Hungarian luôn vượt trội: tuning normal lại 0.3104 so với 0.3069 (đối chiếu số chính xác trong JSON). Về cơ chế, nhiều hàng sau gate không có hoặc chỉ có một ứng viên nên hai phương pháp trùng nhau; chỉ vùng nhiều box giao nhau cần tối ưu toàn cục. Báo cáo không đo trực tiếp số ứng viên mỗi hàng nên đây là lý giải hình học, không phải thống kê bổ sung.

Dense không đảo kết luận CMC. Tuy nhiên ByteTrack tăng MOTA dense 0.4223→0.4498 trong khi IDF1 giảm 0.3135→0.3130: thêm phép đo có thể cứu recall mà vẫn làm liên kết danh tính khó hơn.

## 4. Vòng đời · thí nghiệm C

**Dự đoán ban đầu:** Tôi dự đoán n_init=1, max_age=30 tăng HOTA so với mặc định nhờ xuất track sớm và giữ ID qua che ngắn; đổi lại FP có thể tăng. max_age=60 có thể giữ dự đoán sai quá lâu, còn max_age=5 dễ làm đứt ID khi che khuất.

|  | cấu hình | HOTA eval normal | IDF1 | FP | IDSW |
|---|---|---|---|---|---|
| mặc định | n_init 3 · max_age 30 | 0.4189 | 0.4555 | 21.5000 | 72.0000 |
| chọn | n_init 1 · max_age 30 | 0.4330 | 0.4591 | 43.2500 | 85.0000 |

Runner chọn n_init=1,max_age=30 trên tuning (HOTA 0.4037). So với n_init=3,max_age=30, eval normal FP tăng 21.50→43.25 và IDSW tăng 72→85, nhưng HOTA tăng 0.4189→0.4330 vì track được xuất ngay, tránh mất hai khung xác nhận. Dự đoán n_init=1 tốt cho HOTA nhưng tăng FP đúng trong bộ seed này.

Tuning normal với n_init=1: max_age=5/30/60 lần lượt HOTA 0.3674/0.4037/0.4010 (xem CSV/JSON cho mọi metric). Giữ quá ngắn làm người bị che sinh ID mới; giữ dài cho dự đoán CV trôi, tăng khả năng ghép lại sai. Tăng max_age không tạo box đầu ra lúc mất dấu vì output_coast vẫn bằng 0. Với n_init=5, giảm FP cũng bỏ nhiều lần xuất hiện ngắn; không thể tối ưu IDSW riêng mà bỏ HOTA.

## 5. Lỗi còn lại · diagnose và trình xem

`diagnose_C_tuning*.csv` được sinh lại bằng chính Config C và hàm diagnose được cho sẵn; `diagnose_tuning*.csv` là kết quả CLI sau D final. Hai bảng đều là normal, tổng 4 seed tuning; cờ turning/lookalike có thể trùng nhóm khoảng mất dấu. Có thể tái tạo bằng `python report/individual/reproduce_robot_evidence.py` từ gốc repo.

| cấu hình | id_changes | swap_0gap | gap_2_29 | reentry_30plus | while_turning | lookalike |
|---|---|---|---|---|---|---|
| C-chosen | 357 | 24 | 163 | 170 | 250 | 46 |
| D reid-300 | 256 | 24 | 163 | 69 | 159 | 31 |

Ở C, reentry_30plus nhiều nhất: 170/357 (47.6%), sát với gap_2_29 163/357 (45.7%). 250/357 đi kèm while_turning; 46/357 thuộc lookalike. Robot quay khiến người rời FOV rồi tái xuất, qua tuổi xoá track. Sau D, reentry còn 69, trong khi gap_2_29 vẫn 163 và swap vẫn 24: gallery tác động đúng khoảng mất dài, không sửa được phần lớn che ngắn hoặc đổi ID tức thời. Cờ ngữ cảnh cho thấy tương quan, không tự chứng minh nguyên nhân.

Ví dụ từ `diagnose_C_tuning_events.csv`: seed 547703, t=43.8 s, person=0, ID 78→79, gap=1, turning=True, lookalike=True. `lookalike_C_frames.csv` lưu phép đối chiếu hình học máy sinh quanh sự kiện: ở 43.7 s, track 78 có IoU 0.885181 với người 0; ở 43.8 s, track 79 có IoU 0.858302 với người 0 và đồng thời 0.816143 với người 1. Hai box gần như chồng nhau; một track có thể giống hình học cả hai người, nhưng phép gán cuối vẫn một-một. Đây là bằng chứng về sự mơ hồ, không chứng minh mọi cặp IoU≥0.5 đều được evaluator gán.

Đã mở trực tiếp replay C `results/view_C_tuning0_normal.html` bằng Google Chrome và kiểm tra hai khung 437–438 của seed 547703. Ở 43.7 s, nhãn **#78** màu tím nằm trên cụm box nhỏ chồng nhau phía bên phải vùng ảnh camera; sang 43.8 s, cụm này mang nhãn **#79** màu vàng và vị trí dịch sang trái. Thanh trạng thái cho thấy yaw rate lần lượt −0.49 và −0.36 rad/s, số track xuất ra giảm từ 5 xuống 4 trong khi vẫn có 11 người trong khung hình. Quan sát xác nhận nhãn track thay đổi ngay trong lúc camera quay; việc quy cụ thể cho person=0 dựa trên sự kiện và đối chiếu GT trong CSV, vì replay không hiển thị nhãn ID thật trên box nét đứt.

![Replay C tại 43.7 s, khung 437: nhãn track 78 trước lần đổi ID](img/C_seed547703_frame437.png)

![Replay C tại 43.8 s, khung 438: vùng box chồng nhau mang nhãn track 79](img/C_seed547703_frame438.png)

Hai ảnh là ảnh chụp trực tiếp từ Chrome, mỗi ảnh dưới 60 KB, không sửa nội dung replay. Đã sinh thêm replay D `results/view_tuning0_normal.html`; lệnh tái tạo là `python run_lab.py view --mssv 2A202604015 --index 0`, tua 43.7–44.1 s. Phân tích sự kiện D bên dưới dựa trên CSV. Các HTML không commit theo SUBMISSION.md.

Để sửa trường hợp này cần đặc trưng phân biệt tốt hơn (pose, dáng đi, nhiều góc nhìn), mô hình chuyển động qua che khuất hoặc trì hoãn quyết định bằng nhiều giả thuyết. Gallery ngoại hình đơn thuần không đủ khi áo giống nhau; cần cả ràng buộc không gian/thời gian và độ tin cậy khôi phục ID.

## 6. Thí nghiệm D (mở)

**Giả thuyết ban đầu:** Tôi dự đoán bật reid_memory sẽ tăng IDF1 và HOTA, giảm IDSW khi người ra khỏi ảnh rồi quay lại sau khi track bị xoá. Chỉ đổi reid_memory: thử 120 và 300 khung trên tuning, chọn HOTA normal cao nhất trước khi final; nhớ lâu có thể nhận nhầm hai người mặc giống nhau nên cần kiểm tra cả dense và lookalike.

Chỉ đổi **reid_memory** trên C-chosen; các khoá còn lại giữ nguyên. Thử lần lượt 120 và 300 khung (12 s và 30 s kể từ xoá track); chọn HOTA tuning normal cao nhất. Không dùng eval để chọn nhãn.

| nhãn | reid_memory | HOTA tuning normal | HOTA tuning dense | IDF1 tuning normal | IDSW tuning normal |
|---|---|---|---|---|---|
| reid-120 | 120 | 0.4559 | 0.4136 | 0.5365 | 65.7500 |
| reid-300 | 300 | 0.4722 | 0.4392 | 0.5718 | 61.5000 |

Chọn `reid-300` vì HOTA tuning normal 0.4722 > 0.4559; dense cũng cao hơn. Cấu hình nộp: [`D-reid-300.json`](../../src/robot/configs/D-reid-300.json). Nội dung:

```json
{"reid_memory": 300}
```

|  | HOTA tuning normal | HOTA tuning dense | HOTA eval normal | HOTA eval dense | IDSW eval normal |
|---|---|---|---|---|---|
| C-chosen | 0.4037 | 0.3731 | 0.4330 | 0.3609 | 85.0000 |
| reid-300 | 0.4722 | 0.4392 | 0.5219 | 0.4395 | 57.7500 |

Re-ID giúp lấy lại danh tính qua các quãng rời ảnh dài: eval normal HOTA +0.0889, IDF1 +0.1691, IDSW −27.25; dense HOTA +0.0786, IDF1 0.3885→0.5368, IDSW 145.5→105.5. AssA normal tăng 0.3067→0.4443 trong khi DetA 0.6141→0.6139, FP và FN không đổi. Cải thiện chủ yếu nằm ở tính nhất quán danh tính, không phải phát hiện thêm người.

D --final chạy đúng một lần sau hai lần tuning, thể hiện trong runs.csv. Verifier được phép tính lại để kiểm chứng số, không phải một lần chọn lại cấu hình trên eval. NIS không thay đổi khi chỉ đổi gallery, vì các update hình học vẫn cùng quỹ đạo; D không giải quyết vấn đề Q/R.

## 7. Metric

C-chosen→D, eval normal: MOTA chỉ tăng 0.6877→0.6931 (+0.0054), trong khi IDF1 tăng 0.4591→0.6282 (+0.1691) và HOTA 0.4330→0.5219. MOTA trừ mỗi lần IDSW một đơn vị trên hàng nghìn GT detection, trong khi FN/FP giữ nguyên; IDF1 ghép ID toàn chuỗi nên nối đúng các đoạn dài có tác động lớn. HOTA phản ánh AssA tăng mạnh khi DetA hầu như không đổi. Không được coi MOTA gần như đứng yên là D không hiệu quả.

## 8. Bonus · Re-ID dài hạn

`reid_lookup` qua test bonus, dùng cosine distance ≤0.15 và gallery 300 khung trong D. Cấu hình C đã có appearance=True nên D chỉ thay đúng một khoá. Lợi ích trung bình có ở tuning và eval, normal lẫn dense như bảng D.

Tuy nhiên người mặc giống nhau vẫn gây nhầm. Với D ở seed 547703, person=0 đổi ID 52→24 tại 43.8 s (gap=1, turning/lookalike đều True), rồi 24→52 tại 44.1 s (gap=3); xem `diagnose_tuning_events.csv`. Gallery không sửa sự mơ hồ khi track vẫn hoạt động. Tổng sự kiện lookalike tuning giảm 46→31 nhưng không về 0; không thể từ cải thiện toàn cảnh suy ra mọi lần khôi phục đều đúng. Bộ nhớ lâu hơn còn có thể lấy nhầm ID của người giống áo vì lookup không kiểm tra không gian.

## 9. Tái lập và hiện vật nộp

Trong `src/robot`, chạy:

```powershell
../../.venv/python.exe -X utf8 -m pytest -q tests
../../.venv/python.exe -X utf8 verify.py --mssv 2A202604015 --rerun
```

Hoặc dùng `python` trong môi trường đã cài `requirements.txt`. Kết quả kiểm chứng cuối: **0 FAIL · 0 WARN · 16 OK**, pytest **27 passed in 0.55s**. A/B/C tái lập khớp toàn bộ lưới, D --final tái lập khớp HOTA eval; tệp given khớp bản gốc. Đầu ra kiểm chứng được lưu ở `results/verification.txt`. Cấu hình, kết quả A/B/C/D, dự đoán và lịch sử chạy đều có trong `results.json`, `results/*.csv`; CSV C bổ sung và CSV hình học giúp kiểm tra phân tích lookalike. Các số HOTA/IDF1 vượt ngưỡng verifier là bằng chứng trong mô phỏng này, không suy rộng sang robot thật.
