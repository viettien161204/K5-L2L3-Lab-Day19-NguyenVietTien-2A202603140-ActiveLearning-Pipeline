# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

Toàn bộ các vòng từ baseline đến round2 đều dùng chung weight khởi tạo `yolo26n.pt` với cấu hình 50 epoch, kích thước ảnh 640 và `freeze=23`. Bộ test gồm 30 ảnh với tổng cộng 108 box (85 `car`, 11 `truck` và 12 `pedestrian`), được chốt trước khi train với mã SHA-256 `d0967b436cd1052cf9736c7adcf5a4728179ee08e19890cca85cd0078b81663c`.

Ở vòng 0, tôi chạy `python tools/al.py init --seed 42` để chọn ngẫu nhiên 20 ảnh từ `data/pool/images/`. Cách chọn này giúp các ảnh phân bố đều qua các đoạn ghi và cách nhau tối thiểu 3 giây, tránh lấy nhiều khung hình liên tiếp gần giống nhau. Trong quá trình gán nhãn, tôi giữ thống nhất một số quy ước bổ sung: xe nhà lưu động (RV/camper) cỡ lớn ở `d19_272.jpg` được xếp vào lớp `truck`; với xe kéo rơ-moóc như trong `d19_037.jpg` hay `d19_220.jpg`, tôi chỉ vẽ box cho xe kéo và bỏ phần rơ-moóc, còn nếu rơ-moóc đứng riêng hoặc che khuất gần hết xe kéo (`d19_007.jpg`, `d19_047.jpg`, `d19_230.jpg`, `d19_279.jpg`) thì bỏ qua không gán. Các xe ở quá xa có chiều cao thực tế dưới 16 px trên ảnh gốc 480 × 300 cũng được loại bỏ, nên một vài ảnh như `d19_035.jpg`, `d19_139.jpg` và `d19_267.jpg` được duyệt với 0 box.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.670 | 0.827 | 0.750 | 0.786 | 0.853 | 0.332 | 0.825 |
| round0 | 20 | 0.708 | 0.843 | 0.796 | 0.819 | 0.922 | 0.438 | 0.765 |
| round1 | 35 | 0.747 | 0.827 | 0.843 | 0.835 | 0.941 | 0.536 | 0.765 |
| round2 | 50 | 0.805 | 0.824 | 0.824 | 0.824 | 0.932 | 0.646 | 0.836 |

AP50 đo chất lượng phát hiện của từng lớp ở ngưỡng IoU 0,50, còn mAP50 là trung bình AP50 của các lớp có nhãn trong bộ test.

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 60 / 3 / 1 / 11 / 6 | `d19_089.jpg` (`uncertainty = 0.9305`), `d19_167.jpg` (`0.9274`): nhiều xe đỗ nối đuôi, bị che khuất một phần và ngược sáng nên độ tin cậy các box dao động quanh 0,5. |
| round2 | 15 / 15 | 47 / 0 / 1 / 6 / 7 | `d19_237.jpg` (`uncertainty = 0.8179`): cảnh ngã tư nhiều xe đan xen, có xe bị tán cây che ở rìa phải khiến model phân vân giữa vật thể và nền. |

## 4. Phân tích

So với baseline COCO (`mAP50 = 0.670`), model sau khi train đến round2 với 50 ảnh đạt `mAP50 = 0.805`, tăng 0.135. Cả ba lớp đều cải thiện so với baseline: `car` tăng từ 0.853 lên 0.932, `truck` tăng từ 0.332 lên 0.646 và `pedestrian` nhích từ 0.825 lên 0.836; Recall cũng tăng từ 0.750 lên 0.824 còn F1 tăng từ 0.786 lên 0.824.

Trong đó, `truck` là lớp cải thiện rõ rệt nhất (+0.314 AP50). Lý do là baseline COCO thường nhận nhầm các xe tải thùng kín hoặc van chở hàng thành `car`, hoặc không khớp quy ước phân biệt pickup và truck của bài lab. Khi các lỗi này được sửa lại ở round1 và round2 (chẳng hạn đổi lớp cargo van ở `d19_086.jpg` hay mở rộng box xe tải ở `d19_133.jpg`), model học ranh giới hai lớp tốt hơn hẳn. Ngược lại, `pedestrian` cải thiện ít nhất (+0.011 AP50, thậm chí từng giảm từ 0.825 xuống 0.765 ở round0 và round1) vì số lượng mẫu người đi bộ trong tập train rất ít (chỉ 8 box ở vòng 0, 5 box ở vòng 1 và 5 box ở vòng 2), lại hay xuất hiện ở kích thước nhỏ hoặc trong bóng râm.

Khi đối chiếu `results/round2/test_predictions.csv` và `preview.jpg` với nhãn test, một lỗi bỏ sót (FN) dễ thấy nằm ở ảnh `d19_042.jpg`, nơi model không phát hiện được `pedestrian` tại tọa độ `(367, 132, 379, 164)`. Có lẽ vì người này đứng sát gốc cây trong vùng bóng râm tối, độ tương phản thấp và bề ngang hẹp khoảng 12 px nên điểm tin cậy không vượt qua ngưỡng 0,25. Về lỗi nhận nhầm (FP), ở ảnh `d19_184.jpg`, model dự đoán nhầm một `truck` tại `(0.0, 130.4, 25.2, 175.6)` với độ tin cậy 0,6401 cho phần đuôi xe buýt trắng bị cắt ở mép trái ảnh. Phần thân xe buýt khi bị cắt góc nhìn khá giống thùng xe tải trắng, trong khi số mẫu xe buýt bị loại (nhãn âm) ở vùng rìa ảnh chưa đủ nhiều để model ức chế hẳn dự đoán này.

Nhìn lại quá trình chọn ảnh, 20 ảnh tự chọn bằng `seed 42` ở vòng 0 rải đều theo thời gian nên lẫn khá nhiều khung hình đường vắng hoặc chỉ có một vài xe rõ nét như `d19_039.jpg`, `d19_155.jpg` hay `d19_278.jpg`. Ngược lại, những ảnh model chọn ở vòng 1 và vòng 2 lại tập trung đúng vào các ngã tư đông xe, xe đỗ chồng lấn, cảnh ngược sáng hoặc có vật thể dễ gây nhầm như thùng rác (`d19_101.jpg`), rơ-moóc (`d19_230.jpg`, `d19_279.jpg`) và cargo van, nhờ vậy mỗi vòng gán thêm đều giúp model sửa đúng điểm yếu.

## 5. Giới hạn

Bộ test chỉ có 30 ảnh lấy từ ba đoạn ghi liên tục nên chưa đại diện hết cho các điều kiện thời tiết, ánh sáng ban đêm hay góc quay khác nhau. Hơn nữa, số lượng nhãn test của lớp `truck` (11 box) và `pedestrian` (12 box) khá ít, chỉ cần một hoặc hai ca nhận diện lệch là AP50 đã dao động đáng kể, nên kết quả cần được hiểu trong phạm vi bộ dữ liệu nhỏ này.

Tôi dừng ở round2 (50 ảnh train) vì đã hoàn thành đủ hai vòng active learning theo kế hoạch và `mAP50` đạt 0.805. Nếu có thêm hai giờ, tôi sẽ chạy tiếp round3 để bổ sung thêm các mẫu `pedestrian` đứng trong bóng râm cùng các mẫu `truck` bị che khuất một phần, đồng thời đưa thêm những ảnh chứa xe buýt và rơ-moóc vào tập train (không gán box cho chúng) để giảm lỗi nhận nhầm trên hai loại đối tượng này.
