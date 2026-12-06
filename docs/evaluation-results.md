# Kết quả đánh giá

Tài liệu này ghi kết quả lần chạy Colab với cách chia train / validation / test là 804 / 202 / 336 ảnh. Grid search và CV 5 fold chạy trên 804 ảnh train, validation chọn 1 trong 4 ứng viên, sau đó cả 4 ứng viên học lại trên 1.006 ảnh train cộng validation với đúng tham số đã chọn rồi mới chấm test. [Cách chia và quy tắc chọn](model-training.md#train-validation-test-và-quy-tắc-chọn)

## Huấn luyện, cross-validation và validation

Điểm train, CV và validation tính trên bản học 804 ảnh, vì đó là bằng chứng cho việc chọn.

| Mô hình | `class_weight` | Tham số được chọn | Accuracy train | Accuracy CV | Accuracy val | Macro-F1 train | Macro-F1 CV | Độ lệch chuẩn F1 CV | Macro-F1 val |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SVM** | **`none`** | `C` = 10, `gamma` = 0,001 | 0,987 | 0,859 | 0,881 | 0,983 | 0,808 | 0,0313 | **0,838** |
| SVM | `balanced` | `C` = 100, `gamma` = 0,0001 | 0,966 | 0,847 | 0,866 | 0,959 | 0,812 | 0,0265 | 0,832 |
| Decision Tree | `none` | `max_depth` = `null`, `min_samples_leaf` = 10 | 0,861 | 0,734 | 0,777 | 0,828 | 0,685 | 0,0263 | 0,744 |
| Decision Tree | `balanced` | `max_depth` = `null`, `min_samples_leaf` = 5 | 0,881 | 0,708 | 0,723 | 0,873 | 0,681 | 0,0193 | 0,669 |

SVM `none` được chốt vì có macro-F1 validation cao nhất. Theo CV, SVM `balanced` nhỉnh hơn 0,004, nhưng mức chênh này nhỏ hơn độ lệch chuẩn giữa các fold. Dự đoán ngoài fold gộp của SVM `none` đạt accuracy **0,8595** và macro-F1 **0,8086**. Trên validation, ứng viên này đạt accuracy **0,8812** và macro-F1 **0,8382**.

## So sánh train, CV, validation và test

Điểm test tính trên bản học lại 1.006 ảnh. Tập test chỉ dùng để báo cáo, không dùng để chọn.

| Mô hình | `class_weight` | Accuracy train | Accuracy CV | Accuracy val | Accuracy test | Macro-F1 train | Macro-F1 CV | Macro-F1 val | Macro-F1 test |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SVM** | **`none`** | 0,987 | 0,859 | 0,881 | **0,851** | 0,983 | 0,808 | 0,838 | **0,807** |
| SVM | `balanced` | 0,966 | 0,847 | 0,866 | 0,827 | 0,959 | 0,812 | 0,832 | 0,785 |
| Decision Tree | `none` | 0,861 | 0,734 | 0,777 | 0,783 | 0,828 | 0,685 | 0,744 | 0,736 |
| Decision Tree | `balanced` | 0,881 | 0,708 | 0,723 | 0,711 | 0,873 | 0,681 | 0,669 | 0,669 |

Trước khi thêm bước học lại, khi mô hình chỉ học trên 804 ảnh, macro-F1 test lần lượt là 0,802, 0,765, 0,698 và 0,684. Học lại tăng điểm ở ba ứng viên. Riêng mô hình được chọn tăng 0,005 macro-F1, còn accuracy giữ nguyên ở 0,851.

## SVM `none` theo từng lớp

| Lớp | Precision CV | Recall CV | F1 CV | Số mẫu train | Precision val | Recall val | F1 val | Số mẫu val | Precision test | Recall test | F1 test | Số mẫu test |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `healthy` | 0,8690 | 0,8588 | 0,8639 | 85 | 0,8636 | 0,9048 | 0,8837 | 21 | 0,8529 | 0,8056 | 0,8286 | 36 |
| `leaf_miner` | 0,8065 | 0,8224 | 0,8143 | 152 | 0,7857 | 0,8684 | 0,8250 | 38 | 0,8167 | 0,7778 | 0,7967 | 63 |
| `rust` | 0,8862 | 0,9211 | 0,9033 | 279 | 0,9420 | 0,9286 | 0,9353 | 70 | 0,8640 | 0,9310 | 0,8963 | 116 |
| `brown_spot` | 0,9476 | 0,9614 | 0,9544 | 207 | 0,9434 | 0,9615 | 0,9524 | 52 | 0,9759 | 0,9310 | 0,9529 | 87 |
| `cercospora` | 0,5692 | 0,4568 | 0,5068 | 81 | 0,6875 | 0,5238 | 0,5946 | 21 | 0,5588 | 0,5588 | 0,5588 | 34 |

Điểm test theo lớp được tính từ ma trận test bên dưới. Precision bằng số dự đoán đúng lớp chia cho tổng cột. Recall bằng số dự đoán đúng lớp chia cho tổng hàng. F1 bằng hai lần tích precision và recall chia cho tổng của chúng, tính trước khi làm tròn.

### Ma trận nhầm lẫn CV

Hàng là lớp thật, cột là lớp dự đoán. Ma trận gộp dự đoán ngoài fold của 804 ảnh train.

| Lớp thật | `healthy` | `leaf_miner` | `rust` | `brown_spot` | `cercospora` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `healthy` | 73 | 5 | 4 | 1 | 2 |
| `leaf_miner` | 1 | 125 | 10 | 4 | 12 |
| `rust` | 6 | 3 | 257 | 1 | 12 |
| `brown_spot` | 1 | 5 | 0 | 199 | 2 |
| `cercospora` | 3 | 17 | 19 | 5 | 37 |

### Ma trận nhầm lẫn validation

Hàng là lớp thật, cột là lớp dự đoán trên 202 ảnh validation, bằng bản học 804 ảnh.

| Lớp thật | `healthy` | `leaf_miner` | `rust` | `brown_spot` | `cercospora` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `healthy` | 19 | 1 | 1 | 0 | 0 |
| `leaf_miner` | 0 | 33 | 0 | 2 | 3 |
| `rust` | 2 | 2 | 65 | 0 | 1 |
| `brown_spot` | 0 | 1 | 0 | 50 | 1 |
| `cercospora` | 1 | 5 | 3 | 1 | 11 |

### Ma trận nhầm lẫn test

Hàng là lớp thật, cột là lớp dự đoán trên 336 ảnh test, bằng bản học lại 1.006 ảnh.

| Lớp thật | `healthy` | `leaf_miner` | `rust` | `brown_spot` | `cercospora` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `healthy` | 29 | 4 | 1 | 0 | 2 |
| `leaf_miner` | 1 | 49 | 7 | 0 | 6 |
| `rust` | 3 | 0 | 108 | 0 | 5 |
| `brown_spot` | 0 | 4 | 0 | 81 | 2 |
| `cercospora` | 1 | 3 | 9 | 2 | 19 |

## Độ quan trọng đặc trưng của cây

`decision_tree_none` được chọn bằng macro-F1 validation trong số hai cây. Bảng đọc `feature_importances_` từ cây đã học lại trên 1.006 ảnh. Độ quan trọng đo mức giảm độ hỗn tạp tại các nút chia, chuẩn hóa về tổng 1.

| Nhóm | Độ quan trọng | Vùng | Độ quan trọng |
| --- | ---: | --- | ---: |
| Màu | 0,760 | Toàn lá | 0,751 |
| Kết cấu | 0,198 | Vùng nghi tổn thương | 0,249 |
| Gradient | 0,042 | | |
| Hình dạng | 0,000 | | |

| Đặc trưng | Độ quan trọng |
| --- | ---: |
| `lesion_lab_std_l` | 0,218 |
| `leaf_ab_hist_a05_b07` | 0,185 |
| `leaf_ab_hist_a05_b04` | 0,127 |
| `leaf_ab_hist_a06_b06` | 0,062 |
| `leaf_lbp_a_r2_04` | 0,060 |
| `leaf_lbp_a_r1_04` | 0,054 |
| `leaf_ab_hist_a05_b06` | 0,049 |
| `leaf_ab_hist_a06_b05` | 0,042 |
| `leaf_ab_hist_a04_b08` | 0,030 |
| `leaf_glcm_b_d1_correlation` | 0,016 |

Đây là độ quan trọng của một cây đơn lẻ. Các đặc trưng tương quan có thể chia sẻ độ quan trọng. Hình dạng có giá trị 0,000 vì cây này không dùng nhóm đó khi chia nhánh. Giá trị với SVM cần được đo riêng.

## Phân tích

- **So sánh ứng viên.** SVM hơn Decision Tree khoảng 0,12 macro-F1 trên CV, 0,09 trên validation và 0,07 trên test. Hai bản trọng số của SVM chênh 0,004 trên CV và 0,006 trên validation, theo hai chiều ngược nhau, đều nhỏ hơn độ dao động giữa các fold. Quy tắc chọn cố định từ trước nên SVM `none` được chốt theo validation.
- **Quá khớp.** SVM `none` có khoảng cách macro-F1 train–validation là 0,145, cho thấy quá khớp ở mức vừa phải nhưng điểm trên dữ liệu mới vẫn cao nhất. Cây `balanced` có khoảng cách lớn nhất, 0,203, và điểm validation thấp nhất.
- **Validation cao hơn CV.** Cả 4 ứng viên đều có điểm validation cao hơn CV. Mỗi fold CV chỉ học trên khoảng 643 ảnh, còn khi chấm validation mô hình đã học 804 ảnh. Validation chỉ có 202 ảnh nên dao động lớn hơn trung bình 5 fold.
- **Độ tin cậy.** Macro-F1 test 0,807 nằm giữa CV 0,808 và validation 0,838. Điểm test thấp hơn validation một chút, phù hợp với việc validation đã được dùng để chọn. Test không tham gia lựa chọn nào. Việc thiếu ID cây và phiên chụp giới hạn ý nghĩa của các kết quả.
- **So với lần chạy trước khi tách validation.** Lần trước chọn bằng CV trên 1.006 ảnh, chốt SVM `balanced` và đạt test accuracy 0,860, macro-F1 0,828. Quy trình hiện tại tách riêng việc chọn tham số, chọn mô hình và báo cáo, nên điểm test 0,807 là ước lượng ít lạc quan hơn.
- **Lớp khó.** `cercospora` có F1 thấp nhất trên CV (0,5068), validation (0,5946) và test (0,5588). Trên test, 9 trong 34 ảnh bị dự đoán thành `rust` và 3 thành `leaf_miner`. Trong CV, 19 ảnh nhầm sang `rust` và 17 sang `leaf_miner`. Trong CSV gốc, 52 trong 147 dòng `cercospora` còn bật cờ `rust`, cho thấy nhãn chính có thể che khuất dấu hiệu đồng thời. Tập test có 34 ảnh `cercospora`, nên một ảnh đổi kết quả làm recall thay đổi gần 3 điểm phần trăm.

## Hạn chế

- Dự án giữ một nhãn chính trong khi 315 trong 1.685 dòng có mã nhãn hợp lệ bật từ hai cờ bệnh trở lên.
- Nguồn thiếu ID cây và phiên chụp. Mỗi ảnh là một nhóm trong CV. CV, validation và test có thể hơi lạc quan nếu ảnh liên quan xuất hiện ở các tập khác nhau.
- `severity` trong CSV chỉ là nguồn tham chiếu yếu về độ nặng. Vùng nghi tổn thương nhạy với cách gom cụm và không có mặt nạ gán tay để kiểm chứng.
- Có 37 ảnh train với khối đặc trưng vùng nghi tổn thương bằng 0 do vùng này dưới 1% diện tích lá. Theo lớp, số ảnh là `brown_spot` 1, `cercospora` 2, `healthy` 9, `leaf_miner` 6, `rust` 19.
- Mô hình luôn trả về 1 trong 5 lớp, kể cả với ảnh không phải lá cà phê. Ảnh gần như không có vùng xanh bị từ chối ở bước khoanh lá, nhưng không có bước phát hiện ảnh ngoài phạm vi.
