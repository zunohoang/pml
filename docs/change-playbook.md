# Trả lời yêu cầu thay đổi và "biến thành đồ thị"

Câu hỏi khi vấn đáp thường chung chung: "giờ muốn thêm X thì em làm sao?", "vẽ cái này thành biểu đồ được không?". Tài liệu này cho một cách nghĩ cố định để trả lời mọi câu kiểu đó, một bảng tra yêu cầu → chỗ sửa, và các công thức vẽ biểu đồ đã chạy thử trên kết quả thật trong `models/`.

Đọc kèm: [code-walkthrough.md](code-walkthrough.md) (giải thích từng hàm).

---

## 1. Cách nghĩ: dự án là 5 tầng nối tiếp, mỗi tầng ghi ra một "điểm lưu"

```
Tầng 1  CẤU HÌNH        configs/default.yaml
          │
Tầng 2  DỮ LIỆU         data/loader.py, data/split.py
          │             → bảng (id, label, image_path), cờ train/test
Tầng 3  ẢNH → SỐ        preprocessing/*, features/*, scripts/extract_features.py
          │             → ĐIỂM LƯU: data/processed/features_{train,test}.npz
Tầng 4  MÔ HÌNH         models/*, scripts/train.py
          │             → tách train 804 / validation 202 ngay trong train.py
          │             → ĐIỂM LƯU: *.joblib, cv_*.csv, val_*.csv, best_model_info.json
Tầng 5  KẾT QUẢ         scripts/evaluate.py, feature_importance.py, run_eda.py, evaluation/plots.py
                        → ĐIỂM LƯU: test_*.csv, tree_*.csv, docs/eda/, hình .png
(+)     ỨNG DỤNG        inference/predictor.py, app/streamlit_app.py   ← đang trống
```

Mọi yêu cầu đều trả lời bằng **3 câu hỏi**:

1. **Chạm vào tầng nào?** Tầng thấp nhất bị sửa quyết định phạm vi.
2. **Dữ liệu cần đã có ở điểm lưu chưa?** Có rồi → chỉ viết thêm ở tầng 5. Chưa có → sửa tầng sinh ra nó để ghi thêm.
3. **Chạy lại từ đâu?** Từ tầng thấp nhất bị sửa, xuôi xuống hết:
   `extract_features.py` → `train.py` → `evaluate.py` → `feature_importance.py` → `pytest`.

**Mẫu câu trả lời miệng:**

> "Yêu cầu này nằm ở tầng ___. Em sửa tệp ___, thêm hàm ___ theo đúng kiểu các hàm đang có (___). Vì nó làm thay đổi ___, em phải chạy lại từ bước ___. Em kiểm tra bằng ___ (test / so sánh CSV / nhìn biểu đồ)."

Ví dụ: "Thêm mô hình Random Forest nằm ở tầng 4. Em thêm `build_random_forest_pipeline` trong `models/builders.py` theo mẫu hàm SVM, thêm lưới vào config, thêm ứng viên vào `CANDIDATE_OPTIONS` của `train.py`. Đặc trưng không đổi nên không cần trích lại, chỉ chạy lại từ `train.py`. Kiểm tra bằng `cv_results.csv` có thêm 2 dòng và test đếm số ứng viên."

---

## 2. Bảng tra nhanh: yêu cầu → sửa gì → chạy lại từ đâu

| Yêu cầu (cách hỏi thường gặp) | Tầng | Sửa ở đâu | Chạy lại từ |
| --- | --- | --- | --- |
| Đổi tỷ lệ train/test (80/20), đổi seed | 1 | `test_size`, `seed` trong config | extract_features |
| Thử thêm giá trị tham số (C, gamma, độ sâu cây) | 1 | khối `svm` / `decision_tree` trong config | train |
| Đổi số fold CV | 1 | `folds` | train |
| Đổi kích thước ảnh | 1 | `image_max_size` | extract_features |
| Bỏ / thêm / gộp lớp bệnh | 1–2 | `label_by_code`, `ignored_codes`, `classes` | extract_features |
| Dùng thêm cột khác của CSV (ví dụ `severity`) | 2 | `build_image_table` giữ thêm cột; `build_feature_archive` lưu thêm mảng | extract_features |
| Đổi cách tiền xử lý (bỏ CLAHE, thêm khử nhiễu) | 3 | `preprocessing/image.py` → `preprocess_rgb` | extract_features |
| Tách lá / vết bệnh tốt hơn | 3 | `preprocessing/segmentation.py` (ngưỡng, số cụm) | extract_features |
| Thêm đặc trưng mới | 3 | hàm mới trong `features/`, nối vào `extractor.py`, đổi số 403 ở 3 chỗ ([chi tiết](code-walkthrough.md#93-thêm-một-đặc-trưng-mới-ví-dụ-3-số-tỷ-lệ-pixel-tốivàngnâu-trên-lá)) | extract_features |
| Bỏ bớt một nhóm đặc trưng (chỉ dùng màu) | 4 | chọn cột theo `feature_groups` trước khi fit (mục 5.3) | train |
| Giảm chiều (PCA) / chọn đặc trưng trước SVM | 4 | thêm bước vào `make_pipeline` trong `builders.py` (mục 5.3) | train |
| Thêm mô hình (RF, KNN, Logistic) | 4 | `builders.py`, `search.py`, config, `CANDIDATE_OPTIONS` ([chi tiết](code-walkthrough.md#92-thêm-một-mô-hình-mới-ví-dụ-random-forest)) | train |
| Đổi tiêu chí chọn mô hình (accuracy thay macro-F1) | 4 | `refit=` trong `search.py`, `get_candidate_rank` trong `metrics.py` | train |
| Cần xác suất / độ tin cậy | 4 | `SVC(probability=True)` trong `builders.py` | train |
| Thêm chỉ số (precision, recall, kappa…) | 5 | `metrics.py` + nơi ghi CSV trong `train.py` / `evaluate.py` | evaluate (hoặc train nếu là chỉ số CV) |
| Lưu dự đoán từng ảnh để xem ảnh nào sai | 5 | `evaluate.py` ghi thêm CSV `image_id, true, pred` (mục 4, B5) | evaluate |
| **Vẽ biểu đồ** | 5 | mục 3–4 dưới đây | không cần chạy lại nếu CSV đã có |
| Dự đoán ảnh mới | + | `inference/predictor.py` ([mẫu](code-walkthrough.md#94-viết-phần-suy-luận-ảnh-mới-đang-trống)) | không |
| Làm giao diện upload ảnh | + | `app/streamlit_app.py` | không |
| Dự đoán cả thư mục ảnh ra CSV | + | script mới dùng `predict_image` trong vòng lặp | không |

---

## 3. "Biến thành đồ thị": quy ước của dự án

Dự án tách **tính toán** và **vẽ** rõ ràng. Muốn thêm biểu đồ thì làm đúng theo quy ước này:

1. **Hàm tính** trả về `DataFrame` → ghi ra CSV (ví dụ `build_per_class_table` → `cv_per_class.csv`).
2. **Hàm vẽ** nhận `DataFrame`, tạo `figure, axis = plt.subplots(...)`, vẽ, **trả về `figure`**, không tự lưu (ví dụ `plot_per_class_scores` trong [evaluation/plots.py](../src/coffee_leaf/evaluation/plots.py)).
3. **Nơi gọi** (script hoặc notebook) mới `figure.savefig(...)` rồi `plt.close(figure)`.
4. **Test** ([tests/test_plots.py](../tests/test_plots.py)) đưa bảng giả nhỏ vào, kiểm tra trả về `Figure`, lưu được PNG, đúng tiêu đề/nhãn.

Lợi ích để nói khi vấn đáp: vẽ lại không cần train lại (chỉ đọc CSV); hàm vẽ test được mà không cần dữ liệu ảnh; cùng một hàm dùng cho cả CV lẫn test.

Hàm vẽ đã có sẵn:

| Hàm | Tệp | Vẽ gì | Đầu vào |
| --- | --- | --- | --- |
| `plot_validation_scores` | evaluation/plots.py | train vs CV cho 4 ứng viên (accuracy và macro-F1, có thanh sai số) | `cv_results.csv` |
| `plot_confusion_matrices` | evaluation/plots.py | ma trận nhầm lẫn: số lượng và tỷ lệ theo hàng | `*_confusion_matrix.csv` |
| `plot_per_class_scores` | evaluation/plots.py | precision / recall / F1 từng lớp | `*_per_class.csv` |
| `plot_tree_importance` | evaluation/plots.py | top 15 đặc trưng, theo nhóm, theo vùng | `tree_*.csv` |
| `plot_class_distribution` | analysis/plots.py | số ảnh mỗi lớp: tổng / train / test | `docs/eda/tables/split_counts.csv` |
| `plot_multilabel` | analysis/plots.py | heatmap cờ đa bệnh | `multilabel_crosstab.csv` |
| `plot_severity_by_class`, `plot_lesion_ratio_by_class` | analysis/plots.py | boxplot theo lớp | bảng `label` + giá trị |
| `plot_sample_images`, `plot_segmentation_overlays` | analysis/plots.py | ảnh mẫu, lớp phủ lá (xanh) + tổn thương (cam) | ảnh + mặt nạ |
| `plot_feature_correlation`, `plot_pca_scatter` | analysis/plots.py | heatmap tương quan, PCA 2D | ma trận đặc trưng |

Quy trình trả lời "vẽ X thành đồ thị":
1. X đã nằm trong CSV nào chưa? → có: mục 4, nhóm A. Chưa: nhóm B (phải ghi thêm dữ liệu hoặc tính lại từ mô hình + npz).
2. Có hàm vẽ sẵn nhận đúng bảng đó không? → dùng lại (ví dụ ma trận nhầm lẫn của **test** dùng chung hàm với CV).
3. Không có → viết hàm mới theo khuôn ở mục 3, đặt vào `evaluation/plots.py`, gọi trong notebook/script.

Chọn loại biểu đồ:

| Muốn thể hiện | Loại |
| --- | --- |
| So sánh vài con số giữa mô hình / lớp | cột nhóm (`axis.bar` lệch vị trí) |
| Bảng 2 chiều (lớp × lớp, tham số × tham số, nhóm × vùng) | heatmap (`axis.imshow` + ghi số vào ô) |
| Phân bố một giá trị theo lớp | boxplot |
| Xu hướng theo một biến liên tục (số mẫu, ngưỡng) | đường (`axis.plot`) |
| Xếp hạng nhiều mục có tên dài | cột ngang (`axis.barh`) |
| Dữ liệu nhiều chiều | PCA 2D scatter |

---

## 4. Công thức vẽ

Chạy từ thư mục gốc dự án. Đầu mỗi đoạn cần:

```python
import sys
sys.path.insert(0, "src")          # không cần nếu đã pip install -e .
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from coffee_leaf.evaluation import plots
from coffee_leaf.analysis import plots as eda_plots
```

Đường dẫn dưới đây dùng `models/` (kết quả có trong repo). Nếu tự chạy lại `train.py` thì kết quả nằm ở `models/artifacts/`.

### Nhóm A — dữ liệu đã có, vẽ ngay (đã chạy thử trên CSV thật)

**A1. Train vs CV, xem quá khớp**
```python
plots.plot_validation_scores(pd.read_csv("models/cv_results.csv")).savefig("a1.png", dpi=120)
```
Đọc: khoảng cách cột Train và cột CV càng lớn càng quá khớp; cây `balanced` train 1,0 nhưng CV 0,71.

**A2. Ma trận nhầm lẫn trên tập test** (dùng lại hàm của CV)
```python
test_cm = pd.read_csv("models/test_confusion_matrix.csv", index_col=0)
plots.plot_confusion_matrices(test_cm).savefig("a2.png", dpi=120)
```

**A3. Điểm từng lớp trên test** (hàm có sẵn ghi cứng tiêu đề "cross-validation" nên đổi lại)
```python
figure = plots.plot_per_class_scores(pd.read_csv("models/test_per_class.csv"))
figure.axes[0].set_title("Per-class scores (test)")
figure.savefig("a3.png", dpi=120)
```

**A4. So sánh 4 mô hình: CV vs test**
```python
results = pd.read_csv("models/test_results.csv")
labels = results["model_name"] + "\n" + results["class_weight"]
x = np.arange(len(results))
figure, axis = plt.subplots(figsize=(9, 4.5), layout="constrained")
axis.bar(x - 0.27, results["cv_macro_f1"], 0.27, label="CV macro-F1")
axis.bar(x, results["val_macro_f1"], 0.27, label="Val macro-F1")
axis.bar(x + 0.27, results["test_macro_f1"], 0.27, label="Test macro-F1")
axis.set_xticks(x, labels)
axis.set_ylim(0, 1)
axis.set_title("CV / val / test macro-F1 (★ = chọn bởi val)")
for position, selected in zip(x, results["selected_by_val"]):
    if selected:
        axis.annotate("★", (position, 0.95), ha="center")
axis.legend()
figure.savefig("a4.png", dpi=120)
```
Đọc: ba cột của mô hình được chọn gần nhau → cách chọn đáng tin. Đoạn này cần `test_results.csv` do `evaluate.py` bản mới ghi (có `val_*`, `selected_by_val`); CSV cũ trong `models/` chỉ có `cv_*` và `selected_by_cv`.

**A5. F1 từng lớp: CV vs test**
```python
cv_pc = pd.read_csv("models/cv_per_class.csv")
test_pc = pd.read_csv("models/test_per_class.csv")
x = np.arange(len(cv_pc))
figure, axis = plt.subplots(figsize=(9, 4.5), layout="constrained")
axis.bar(x - 0.2, cv_pc["f1"], 0.4, label="CV")
axis.bar(x + 0.2, test_pc["f1"], 0.4, label="Test")
axis.set_xticks(x, cv_pc["class_name"])
axis.set_ylim(0, 1)
axis.set_title("F1 theo lớp: CV vs test")
axis.legend()
figure.savefig("a5.png", dpi=120)
```

**A6. Độ quan trọng đặc trưng của cây**
```python
figure = plots.plot_tree_importance(
    pd.read_csv("models/tree_feature_importance.csv"),
    pd.read_csv("models/tree_importance_by_group.csv"),
    pd.read_csv("models/tree_importance_by_region.csv"),
)
figure.savefig("a6.png", dpi=120)
```

**A7. Thời gian huấn luyện**
```python
cv_results = pd.read_csv("models/cv_results.csv")
figure, axis = plt.subplots(figsize=(7, 4), layout="constrained")
axis.barh(cv_results["model_name"] + " / " + cv_results["class_weight"], cv_results["fit_seconds"])
axis.xaxis.set_label_text("Giây (grid search + refit)")
axis.set_title("Thời gian huấn luyện")
figure.savefig("a7.png", dpi=120)
```

**A8. Phân bố lớp**
```python
eda_plots.plot_class_distribution(pd.read_csv("docs/eda/tables/split_counts.csv")).savefig("a8.png", dpi=120)
```

**A9. Heatmap độ quan trọng nhóm × vùng** (khuôn chung cho mọi bảng 2 chiều)
```python
group_region = pd.read_csv("models/tree_importance_by_group_region.csv")
table = group_region.pivot(index="group", columns="region", values="importance").fillna(0)
values = table.to_numpy()
figure, axis = plt.subplots(figsize=(5, 4), layout="constrained")
image = axis.imshow(values, cmap="Greens")
axis.set_xticks(range(len(table.columns)), table.columns)
axis.set_yticks(range(len(table.index)), table.index)
for (row, column), value in np.ndenumerate(values):
    color = "white" if value > values.max() / 2 else "black"
    axis.text(column, row, f"{value:.3f}", ha="center", va="center", color=color)
figure.colorbar(image, ax=axis)
axis.set_title("Độ quan trọng: nhóm × vùng")
figure.savefig("a9.png", dpi=120)
```
Muốn heatmap khác chỉ đổi `pivot(index=..., columns=..., values=...)`.

### Nhóm B — cần mô hình + tệp npz (cần dữ liệu ảnh đã trích đặc trưng; chưa chạy thử)

Chuẩn bị chung:
```python
from coffee_leaf.models.persistence import load_model
model = load_model("models/candidates/svm_balanced.joblib")     # cần scikit-learn 1.9.1
train = np.load("data/processed/features_train.npz")
test = np.load("data/processed/features_test.npz")
class_names = list(test["label_names"])
```

**B1. Heatmap lưới tham số C × gamma.** `GridSearchCV` có đủ điểm mọi tổ hợp trong `search.cv_results_`, nhưng `train.py` chỉ giữ tổ hợp tốt nhất. Phải ghi thêm, trong `train_candidate_model` ([train.py:121](../scripts/train.py#L121)) ngay sau `run_grid_search`:
```python
import pandas as pd
weight_name = class_weight or "none"
grid_path = Path(configuration["model_dir"]) / f"grid_{model_name}_{weight_name}.csv"
grid_path.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(search.cv_results_).to_csv(grid_path, index=False)
```
Chạy lại `train.py`, rồi vẽ:
```python
grid = pd.read_csv("models/artifacts/grid_svm_balanced.csv")
table = grid.pivot_table(index="param_svc__C", columns="param_svc__gamma", values="mean_test_f1_macro")
# rồi vẽ như A9
```
Đọc: vùng sáng nhất là tổ hợp tốt; nếu ô tốt nằm ở **mép** lưới thì nên mở rộng lưới về phía đó.

**B2. Learning curve: thêm dữ liệu có giúp không?**
```python
from sklearn.model_selection import learning_curve
from coffee_leaf.models.search import build_group_cross_validation

sizes, train_scores, cv_scores = learning_curve(
    model, train["features"], train["label_ids"], groups=train["image_ids"],
    cv=build_group_cross_validation(None), scoring="f1_macro",
    train_sizes=np.linspace(0.2, 1.0, 5), n_jobs=-1,
)
figure, axis = plt.subplots(layout="constrained")
axis.plot(sizes, train_scores.mean(axis=1), "o-", label="Train")
axis.plot(sizes, cv_scores.mean(axis=1), "o-", label="CV")
axis.fill_between(sizes, cv_scores.mean(axis=1) - cv_scores.std(axis=1),
                  cv_scores.mean(axis=1) + cv_scores.std(axis=1), alpha=0.2)
axis.set_xlabel("Số ảnh train")
axis.set_ylabel("Macro-F1")
axis.legend()
```
Đọc: đường CV còn đi lên ở cuối → thêm ảnh sẽ còn cải thiện.

**B3. Đường ROC từng lớp (một-chọi-phần-còn-lại)** — SVC không bật xác suất nhưng `decision_function` đủ để xếp hạng:
```python
from sklearn.metrics import auc, roc_curve

scores = model.decision_function(test["features"])     # (336, 5), một cột mỗi lớp
figure, axis = plt.subplots(layout="constrained")
for class_id, name in enumerate(class_names):
    false_positive, true_positive, _ = roc_curve(test["label_ids"] == class_id, scores[:, class_id])
    axis.plot(false_positive, true_positive, label=f"{name} (AUC={auc(false_positive, true_positive):.2f})")
axis.plot([0, 1], [0, 1], "k--")
axis.set_xlabel("False positive rate")
axis.set_ylabel("True positive rate")
axis.legend()
```

**B4. Vẽ cây quyết định**
```python
from sklearn.tree import plot_tree
tree_pipeline = load_model("models/candidates/decision_tree_none.joblib")
tree = tree_pipeline.named_steps["decisiontreeclassifier"]
figure, axis = plt.subplots(figsize=(20, 8))
plot_tree(tree, max_depth=3, feature_names=list(train["feature_names"]),
          class_names=class_names, filled=True, ax=axis)
```
Bẫy: ngưỡng trong nút là giá trị **đã chuẩn hóa** (vì `StandardScaler` đứng trước), không phải giá trị gốc.

**B5. Lưới ảnh bị phân loại sai** (cần thư mục ảnh)
```python
from coffee_leaf.preprocessing.image import load_resized_rgb

predictions = model.predict(test["features"])
wrong = np.flatnonzero(predictions != test["label_ids"])[:12]
figure, axes = plt.subplots(3, 4, figsize=(12, 9), layout="constrained")
for axis, index in zip(axes.flat, wrong):
    image_id = test["image_ids"][index]
    axis.imshow(load_resized_rgb(f"data/raw/leaf/images/{image_id}.jpg", 256))
    axis.set_title(f"{image_id}: thật {class_names[test['label_ids'][index]]}\n"
                   f"đoán {class_names[predictions[index]]}", fontsize=9)
    axis.set_axis_off()
```

**B6. Xem tách vùng của một ảnh bất kỳ** (dùng lại hàm EDA; hữu ích cho app)
```python
from coffee_leaf.preprocessing.image import find_glare_mask, load_resized_rgb, preprocess_rgb
from coffee_leaf.preprocessing.segmentation import find_leaf_mask, find_lesion_mask

raw = load_resized_rgb("duong_dan_anh.jpg", 256)
leaf = find_leaf_mask(raw)
lesion = find_lesion_mask(preprocess_rgb(raw), leaf, find_glare_mask(raw))
figure = eda_plots.plot_segmentation_overlays({"ảnh": [(0, raw, leaf, lesion)]})
```
Trong Streamlit: `st.pyplot(figure)`.

**B7. Đưa một biểu đồ vào code chính thức** (khi được yêu cầu "làm thành chức năng"):
1. Chuyển phần vẽ thành hàm `plot_xxx(table) -> figure` trong `evaluation/plots.py`.
2. Gọi trong script (ví dụ cuối `evaluate.py`: `plots.plot_xxx(table).savefig(Path(model_dir) / "figures" / "xxx.png")`) hoặc trong notebook Colab.
3. Thêm test theo mẫu `check_figure_can_be_saved` trong [tests/test_plots.py](../tests/test_plots.py).

---

## 5. Ba ví dụ giải trọn

### 5.1. "Muốn biết nhóm đặc trưng nào quan trọng với SVM, vẽ ra"

- Tầng 5. SVM RBF không có `feature_importances_` → dùng **permutation importance**: xáo trộn một cột trên tập test, xem macro-F1 giảm bao nhiêu.
- Dữ liệu: mô hình + `features_test.npz` + `feature_groups` (đã có trong npz).
```python
from sklearn.inspection import permutation_importance

result = permutation_importance(model, test["features"], test["label_ids"],
                                scoring="f1_macro", n_repeats=5, random_state=42, n_jobs=-1)
table = pd.DataFrame({"group": test["feature_groups"], "importance": result.importances_mean})
by_group = table.groupby("group", as_index=False)["importance"].sum().sort_values("importance")
figure, axis = plt.subplots(layout="constrained")
axis.barh(by_group["group"], by_group["importance"])
axis.set_title("Permutation importance của SVM theo nhóm (test)")
```
- Lưu ý khi trả lời: cột tương quan mạnh chia nhau điểm (xáo một cột thì cột kia vẫn giữ thông tin) → điểm từng cột thấp hơn thực tế; xáo cả nhóm một lúc thì chính xác hơn.

### 5.2. "Chỉ dùng đặc trưng màu thì kết quả thế nào?" (thí nghiệm bỏ bớt nhóm)

- Tầng 4, không cần trích lại. Chọn cột theo `feature_groups` rồi train lại pipeline với tham số đã biết:
```python
from sklearn.metrics import f1_score
from coffee_leaf.models.builders import build_svm_pipeline

for group in ["color", "texture", "gradient", "shape"]:
    columns = train["feature_groups"] == group
    pipeline = build_svm_pipeline("balanced").set_params(svc__C=10, svc__gamma=0.001)
    pipeline.fit(train["features"][:, columns], train["label_ids"])
    predictions = pipeline.predict(test["features"][:, columns])
    print(group, columns.sum(), f1_score(test["label_ids"], predictions, average="macro"))
```
- Muốn làm đúng chuẩn thì chạy `run_grid_search` cho từng nhóm và so sánh bằng CV, không bằng test. Kết quả vẽ bằng cột như A4.
- Nếu muốn đưa vào pipeline chính thức (giảm chiều/chọn đặc trưng), thêm bước vào `make_pipeline` trong `builders.py`, ví dụ `make_pipeline(StandardScaler(), PCA(n_components=0.95), classifier)`; tham số PCA có thể đưa vào lưới với khóa `pca__n_components`.

### 5.3. "Làm app: upload ảnh, hiện kết quả và vùng bệnh"

- Tầng (+). Ghép 3 thứ có sẵn: `extract_features_from_path` (tầng 3), mô hình `.joblib` (tầng 4), `plot_segmentation_overlays` (B6).
- Viết `predictor.py` theo [mẫu](code-walkthrough.md#94-viết-phần-suy-luận-ảnh-mới-đang-trống), trong Streamlit thêm `st.pyplot(figure)` của B6.
- Muốn hiện độ tin cậy: train lại với `SVC(probability=True)` (sửa `builders.py`), rồi `model.predict_proba(features.reshape(1, -1))` → vẽ cột 5 lớp bằng `st.bar_chart`.
- Lỗi cần bắt: ảnh không tìm thấy lá → `ValueError("Leaf mask contains fewer than 40 pixels.")` → hiện thông báo thay vì sập app.
