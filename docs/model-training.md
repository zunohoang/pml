# Huấn luyện mô hình

Tài liệu này ghi cấu hình của SVM và Decision Tree, cách chọn tham số bằng cross-validation, cách chọn ứng viên bằng tập validation và ý nghĩa các tệp kết quả.

## Mô hình và lưới tham số

Mỗi thuật toán có hai ứng viên. `class_weight=None` dùng trọng số mặc định và ghi là `none` trong CSV. `class_weight="balanced"` tăng trọng số cho lớp ít mẫu theo tần suất lớp trong dữ liệu fit.

| Mô hình | Cấu hình | Lưới trong `configs/default.yaml` |
| --- | --- | --- |
| SVM (`SVC`) | Kernel RBF, seed 42 | `C` nhận 0,1 / 1 / 10 / 100. `gamma` nhận `scale` / 0,003 / 0,001 / 0,0003 / 0,0001. |
| `DecisionTreeClassifier` | Seed 42 | `max_depth` nhận `null` / 5 / 10 / 20. `min_samples_leaf` nhận 1 / 5 / 10. |

`StandardScaler` đứng trước bộ phân loại trong cả hai `Pipeline`. Với SVM, chuẩn hóa giúp tránh để cột có thang đo lớn chi phối khoảng cách. Đặt scaler trong pipeline khiến nó chỉ học từ phần train của mỗi fold. [Lưới tham số](../configs/default.yaml) · [Mã dựng pipeline](../src/coffee_leaf/models/builders.py)

Đơn vị tiến độ là lần fit của một cấu hình trên một fold. SVM giải bài toán tối ưu và cây chia nhánh theo tiêu chí phân loại, nên luồng này không có tham số epoch. Các chỉ số dùng nhãn từ `predict`. Dự án tắt `probability=True` để tránh bước hiệu chỉnh xác suất khi chấm điểm chỉ cần nhãn.

## Train, validation, test và quy tắc chọn

Dữ liệu chia thành ba tập, khoảng 60/15/25:

| Tập | Số ảnh | Lấy từ | Dùng để |
| --- | ---: | --- | --- |
| train | 804 | 80% của `features_train.npz` | fit mô hình; CV 5 fold bên trong để chọn tham số |
| validation | 202 | 20% của `features_train.npz` (`val_size: 0.2`) | chọn 1 trong 4 ứng viên |
| test | 336 | `features_test.npz` | báo cáo sau khi chốt, không dùng để chọn |

Theo lớp, validation có `healthy` 21, `leaf_miner` 38, `rust` 70, `brown_spot` 52, `cercospora` 21 ảnh.

1. `scripts/train.py` đọc `data/processed/features_train.npz` với 1.006 hàng và 403 cột đặc trưng, rồi `split_validation` tách 202 hàng làm validation bằng `train_test_split` phân tầng theo nhãn, seed 42. Phép tách nằm trong bước huấn luyện, nên không cần trích lại đặc trưng và tập test giữ nguyên.
2. `GridSearchCV` chạy trên 804 hàng train, dùng `StratifiedGroupKFold` với 5 fold, xáo trộn và seed 42. Một `image_id` là một nhóm để cùng ID không nằm ở cả hai phía của một fold. Tính accuracy và macro-F1, tức trung bình F1 với trọng số bằng nhau cho các lớp.
3. Với mỗi ứng viên, grid search chọn lưới theo macro-F1 CV trung bình và fit lại pipeline trên 804 hàng train. `score_on_validation` chấm bốn pipeline trên 202 hàng validation.
4. Khi chọn giữa bốn ứng viên, dùng macro-F1 validation cao nhất, rồi macro-F1 CV cao hơn nếu hòa. Nếu vẫn hòa, giữ ứng viên xuất hiện trước theo thứ tự SVM `none`, SVM `balanced`, cây `none`, cây `balanced`.
5. Pipeline được chốt có hai báo cáo: dự đoán ngoài fold trên 804 hàng train (`cv_*`) và dự đoán trên validation (`val_*`). Điểm gộp ngoài fold có thể hơi khác trung bình điểm của 5 fold.
6. `refit_on_train_and_val` học lại cả bốn ứng viên trên 1.006 hàng train cộng validation, giữ nguyên loại mô hình, `class_weight` và tham số đã chọn. Bước này không chọn lại gì. Các tệp `candidates/*.joblib`, `best_model.joblib` là bản học lại, và `best_model_info.json` ghi `train_rows: 1006`, `refit_on_train_val: true`.

Không rò rỉ khi tách validation sau bước trích đặc trưng, vì mỗi vector chỉ được tính từ chính ảnh đó. `StandardScaler` và mô hình chỉ fit trên phần train khi chọn. Sau khi chốt, cả bốn ứng viên cùng học lại trên 1.006 ảnh, nên vẫn so công bằng trên test. Điểm `train_*`, `cv_*`, `val_*` trong báo cáo là của bản học trên 804 ảnh, vì chúng là bằng chứng cho lựa chọn; mô hình cuối chỉ có điểm test là khách quan.

Tập test chỉ dùng ở bước báo cáo, sau khi chốt ứng viên. Phần giải thích cây chọn ứng viên trong hai cây bằng macro-F1 validation, rồi macro-F1 CV, rồi ưu tiên `none` khi vẫn hòa. [Grid search](../src/coffee_leaf/models/search.py) · [Chọn ứng viên](../src/coffee_leaf/evaluation/metrics.py) · [Chọn cây](../src/coffee_leaf/evaluation/feature_importance.py)

## Chạy trên Colab

Mở [notebook Colab](../notebooks/02_train_colab.ipynb), kết nối Drive, vào thư mục dự án và cài package editable. Notebook ghim scikit-learn `1.9.1`. Chạy mục 4 để giải nén ảnh và trích đặc trưng, mục 5 để huấn luyện, mục 6–7 để đọc và vẽ kết quả CV và validation, mục 8 để chấm test và mục 9 để giải thích cây. [Các bước chuẩn bị và chạy](running-guide.md)

## Kết quả trong `models/artifacts/`

| Tệp | Nội dung |
| --- | --- |
| `best_model.joblib` | Pipeline đã fit của ứng viên được chọn bằng validation |
| `best_model_info.json` | Tên, trọng số lớp, tham số được chọn, điểm train, CV và validation, số hàng train, số đặc trưng, thứ tự lớp và phiên bản scikit-learn |
| `candidates/svm_none.joblib`, `candidates/svm_balanced.joblib` | Hai pipeline SVM đã fit để chấm test |
| `candidates/decision_tree_none.joblib`, `candidates/decision_tree_balanced.joblib` | Hai pipeline cây đã fit để chấm test và phân tích độ quan trọng |
| `cv_results.csv` | Bốn ứng viên với `model_name`, `class_weight`, `best_params`, `train_accuracy`, `cv_accuracy`, `cv_accuracy_std`, `train_macro_f1`, `best_cv_macro_f1`, `cv_std`, `fit_seconds`, `val_accuracy`, `val_macro_f1` |
| `cv_confusion_matrix.csv`, `val_confusion_matrix.csv`, `test_confusion_matrix.csv` | Ma trận của ứng viên được chọn, hàng là lớp thật trong `actual_class` và cột là lớp dự đoán |
| `cv_per_class.csv`, `val_per_class.csv`, `test_per_class.csv` | `class_name`, `precision`, `recall`, `f1`, `support` của ứng viên được chọn |
| `test_results.csv` | `model_name`, `class_weight`, `selected_by_val`, `train_accuracy`, `cv_accuracy`, `val_accuracy`, `test_accuracy`, `train_macro_f1`, `cv_macro_f1`, `val_macro_f1`, `test_macro_f1` |
| `tree_feature_importance.csv` | 403 dòng với `feature_name`, `group`, `region`, `importance` |
| `tree_importance_by_group.csv`, `tree_importance_by_region.csv`, `tree_importance_by_group_region.csv` | Tổng `importance` và `feature_count` theo nhóm, vùng hoặc cặp nhóm–vùng |
| `figures/train_vs_validation.png`, `figures/confusion_matrix.png`, `figures/per_class_scores.png`, `figures/tree_feature_importance.png` | Biểu đồ được ghi khi chạy các ô tương ứng trong notebook |
