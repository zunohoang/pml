# Đọc hiểu mã nguồn từng dòng

Tài liệu này đi qua toàn bộ mã của dự án theo đúng thứ tự dữ liệu chạy: CSV → ảnh → mặt nạ → vector 403 số → mô hình → điểm số. Mỗi mục ghi tệp, hàm, dòng quan trọng và lý do viết như vậy. Phần cuối có câu hỏi vấn đáp, các "bẫy" dễ bị hỏi và công thức sửa/thêm chức năng.

Mẹo đọc: mở song song tệp mã bên cạnh tài liệu này, đọc từng hàm theo link.

Câu hỏi chung chung kiểu "thêm chức năng X" hay "vẽ cái này thành đồ thị": xem [change-playbook.md](change-playbook.md).

---

## 0. Bức tranh tổng thể trong 30 giây

```
data/raw/leaf/dataset.csv + images/<id>.jpg
        │  data/loader.py       → bảng (id, label, image_path), 1.342 ảnh
        │  data/split.py        → train 1.006 / test 336 (phân tầng, seed 42)
        ▼
scripts/extract_features.py  (song song nhiều tiến trình, mỗi ảnh:)
        │  preprocessing/image.py        đọc + thu nhỏ ≤256px, tìm chói, cân bằng trắng + CLAHE
        │  preprocessing/segmentation.py mặt nạ LÁ (ngưỡng màu) + mặt nạ TỔN THƯƠNG (KMeans 3 cụm)
        │  features/extractor.py         135 số vùng tổn thương + 268 số toàn lá = 403
        ▼
data/processed/features_train.npz, features_test.npz
        │
scripts/train.py      tách 1.006 → train 804 + validation 202 (phân tầng, seed 42)
        │             GridSearchCV 5-fold trên 804 ảnh train cho 4 ứng viên:
        │             SVM / Decision Tree × class_weight None / "balanced"
        │             → chấm 4 ứng viên trên validation → chọn theo macro-F1 validation
        │             → lưu .joblib + cv_results.csv (có cột val_*)
scripts/evaluate.py   chấm 4 ứng viên trên test, ma trận nhầm lẫn của mô hình được chọn
scripts/feature_importance.py  độ quan trọng đặc trưng của cây tốt nhất
scripts/run_eda.py    bảng + biểu đồ EDA vào docs/eda/
```

Các con số kết quả trong tài liệu này lấy từ lần chạy Colab hiện tại (804 / 202 / 336, chọn bằng validation, học lại trên 1.006 ảnh): SVM `none`, `C=10`, `gamma=0.001`, macro-F1 CV 0,808, val 0,838, test accuracy 0,851, test macro-F1 0,807. Tệp trong thư mục [models/](../models/) vẫn là của **lần chạy trước khi tách validation** (SVM `balanced`, test macro-F1 0,828) cho đến khi chép `models/artifacts/` mới từ Drive về.

**Hai thứ chưa có:** [inference/predictor.py](../src/coffee_leaf/inference/predictor.py) và [app/streamlit_app.py](../app/streamlit_app.py) đang rỗng. Rất có thể đây là phần bạn bị yêu cầu viết thêm (xem mục 9.4).

---

## 1. Cấu hình và đóng gói

### [configs/default.yaml](../configs/default.yaml)

| Khóa | Giá trị | Ai dùng |
| --- | --- | --- |
| `seed: 42` | hạt giống ngẫu nhiên | split, mô hình, CV, PCA, chọn ảnh mẫu EDA |
| `data_root` | `data/raw/leaf` | loader, run_eda |
| `image_max_size: 256` | cạnh dài tối đa sau thu nhỏ | extract_features |
| `classes` | 5 nhãn theo ABC | **chỉ test** ([tests/test_data.py:40](../tests/test_data.py#L40)) dùng. Thứ tự nhãn thật lấy từ `label_by_code` |
| `folds: 5` | số fold CV | models/search.py |
| `svm.C`, `svm.gamma` | lưới 4 × 5 = 20 tổ hợp | search.build_parameter_grid |
| `decision_tree.max_depth`, `min_samples_leaf` | lưới 4 × 3 = 12 tổ hợp | như trên |
| `label_by_code` | mã CSV → tên nhãn; 0 healthy, 1 leaf_miner, 2 rust, 3 brown_spot, 4 cercospora | loader, train, evaluate |
| `ignored_codes: [5]` | mã bị bỏ: ý nghĩa chưa rõ, 57/62 dòng bật từ hai cờ bệnh trở lên ([BRACOL](BRACOL-dataset.md)) | loader |
| `test_size: 0.25` | 25% làm test | split |
| `val_size: 0.2` | 20% của tập train làm validation (202 ảnh) | train.py → `split_validation` |
| `model_dir` | `models/artifacts` | nơi train/evaluate ghi kết quả |

Lưu ý: `label_by_code` sắp theo mã tạo ra **label_id**: healthy=0, leaf_miner=1, rust=2, brown_spot=3, cercospora=4. Đây là thứ tự cột trong mọi ma trận nhầm lẫn.

Lưu ý 2: kết quả commit trong repo nằm ở `models/` (bản chép từ Colab), còn chạy lại sẽ ghi vào `models/artifacts/`.

### [src/coffee_leaf/config.py](../src/coffee_leaf/config.py)

`load_config(path)` mở YAML bằng `yaml.safe_load` (an toàn, không thực thi tag Python tùy ý) và trả về `dict`.

### [pyproject.toml](../pyproject.toml), [Makefile](../Makefile)

- `pip install -e .` cài gói `coffee_leaf` từ `src/` ở chế độ "editable": sửa mã có hiệu lực ngay, không cần cài lại. Dependency đọc từ `requirements.txt`.
- `make features | train | evaluate | test` chỉ là bí danh cho `python scripts/...`.
- **Mọi script phải chạy từ thư mục gốc dự án** vì đường dẫn `configs/default.yaml`, `data/processed/...` đều là đường dẫn tương đối.

---

## 2. Đọc và chia dữ liệu

### [data/loader.py](../src/coffee_leaf/data/loader.py)

`build_image_table(config)` ([dòng 48](../src/coffee_leaf/data/loader.py#L48)) gọi lần lượt:

1. `read_dataset_table` — đọc `dataset.csv` bằng pandas. Cột dùng: `id`, `predominant_stress` (mã bệnh chính).
2. `remove_ignored_codes` — `isin(ignored_codes)` tạo mặt nạ dòng cần bỏ, `~` đảo lại để giữ, `.copy()` để tránh `SettingWithCopyWarning` khi thêm cột sau đó.
3. `assign_labels` — `map(label_by_code)` đổi mã → tên. Mã nào không có trong từ điển thành `NaN` → `raise ValueError`. Hàm này **sửa trực tiếp** bảng (không return).
4. `add_image_paths` — tạo `images/<id>.jpg` cho mỗi dòng.
5. `remove_missing_images` — giữ dòng có tệp ảnh thật.
6. Trả về 3 cột `id, label, image_path`.

Từ 1.747 dòng CSV còn 1.342 ảnh (bỏ mã 5 và dòng không có ảnh).

### [data/split.py](../src/coffee_leaf/data/split.py)

`train_test_split(..., test_size=0.25, random_state=42, stratify=labels)`: chia **phân tầng** — tỷ lệ mỗi lớp trong train và test giống nhau. `reset_index(drop=True)` đánh lại chỉ số 0..n-1.

Vì seed cố định, lần nào chạy cũng ra đúng cùng 1.006/336 ảnh.

---

## 3. Tiền xử lý ảnh — [preprocessing/image.py](../src/coffee_leaf/preprocessing/image.py)

| Hàm | Làm gì | Chi tiết đáng nhớ |
| --- | --- | --- |
| `load_resized_rgb(path, max_side)` | đọc ảnh | `ImageOps.exif_transpose` xoay ảnh theo EXIF (ảnh điện thoại hay bị xoay). `.convert("RGB")` bỏ kênh alpha/ảnh xám. `thumbnail((256,256), LANCZOS)` thu nhỏ **giữ tỷ lệ**, cạnh dài ≤ 256, không phóng to. Trả `uint8 (H, W, 3)` |
| `find_glare_mask(rgb)` | tìm điểm chói (phản quang) | pixel có V ≥ 0,98 (rất sáng) **và** S ≤ 0,10 (gần trắng). Pixel chói không mang màu thật nên bị loại khỏi vùng tổn thương |
| `balance_white(rgb)` | cân bằng trắng "gray world" | giả định trung bình ảnh là xám: mỗi kênh nhân hệ số `mean_chung / mean_kênh`. Hệ số bị kẹp trong [0,5; 2] để không làm hỏng ảnh. `MIN_CHANNEL_MEAN=1e-8` chống chia 0 |
| `equalize_lightness(rgb)` | cân bằng độ sáng | đổi sang LAB, chạy **CLAHE** (cân bằng histogram thích ứng theo ô 8×8, `clipLimit=2`) chỉ trên kênh L, giữ nguyên màu a, b |
| `preprocess_rgb(rgb)` | = cân bằng trắng → CLAHE | |

**Câu hỏi hay gặp:** vì sao có hai ảnh `raw_rgb` và `processed_rgb`?
- `raw_rgb` dùng để **tách lá** và tính **kết cấu/gradient toàn lá** — ngưỡng màu được chỉnh trên ảnh gốc; CLAHE làm thay đổi kết cấu cục bộ.
- `processed_rgb` dùng cho **màu** (lá và tổn thương), **tách tổn thương** và **kết cấu tổn thương** — đã chuẩn hóa ánh sáng nên màu giữa các ảnh so sánh được.

---

## 4. Tách vùng — [preprocessing/segmentation.py](../src/coffee_leaf/preprocessing/segmentation.py)

### 4.1. Mặt nạ lá: `find_leaf_mask(raw_rgb)` ([dòng 100](../src/coffee_leaf/preprocessing/segmentation.py#L100))

1. **`calculate_excess_green`** — chuẩn hóa sắc độ `r,g,b = R/(R+G+B), ...` rồi tính **ExG = 2g − r − b**. Pixel càng "xanh lá" ExG càng lớn. Chuẩn hóa theo tổng làm chỉ số ít phụ thuộc độ sáng.
2. **`find_leaf_color_candidates`** — ứng viên lá nếu: Hue trong [8°, 170°] (từ cam/vàng qua xanh lá tới xanh ngọc — rộng để **giữ cả vết bệnh vàng/nâu**), S > 0,15 (loại nền trắng/xám), V > 0,06 (loại bóng tối). `rgb2hsv` của skimage trả H trong [0,1] nên nhân 360.
3. **`find_leaf_seed_mask`** — "hạt giống" = pixel chắc chắn là lá: ExG > 0,04 và S > 0,15.
4. **`clean_leaf_candidates`** — phép hình thái học kernel 3×3: **opening** (co rồi giãn → xóa chấm nhiễu nhỏ) rồi **closing** (giãn rồi co → lấp khe hở nhỏ).
5. **`select_leaf_region`** — `label(..., connectivity=1)` đánh số các vùng liên thông 4 hướng. `np.bincount(region_ids[seed_mask])` đếm số pixel hạt giống trong mỗi vùng. Chọn vùng chứa nhiều hạt giống nhất. Nếu không có hạt giống nào → chọn vùng lớn nhất. Nếu vẫn không có vùng nào → trả nguyên mặt nạ ứng viên. `region_scores[0] = 0` để không bao giờ chọn nền (id 0).
6. **`binary_fill_holes`** — lấp lỗ bên trong lá (vết bệnh tối/khô có thể bị loại ở bước màu nhưng vẫn là một phần của lá).
7. **`validate_leaf_area`** — lá < 40 pixel → `ValueError` (ảnh hỏng/không có lá).

Ý tưởng: dùng ngưỡng **rộng** để lấy toàn bộ lá kể cả phần bệnh, và dùng **hạt giống chặt** để biết vùng nào là chiếc lá chính chứ không phải vật nền màu vàng.

### 4.2. Mặt nạ tổn thương: `find_lesion_mask(processed_rgb, leaf_mask, glare_mask)` ([dòng 150](../src/coffee_leaf/preprocessing/segmentation.py#L150))

1. Vùng xét `roi = lá & ~chói`. Nếu ít hơn 3 pixel → trả mặt nạ rỗng (KMeans 3 cụm cần ≥ 3 điểm).
2. **`extract_lesion_chroma`** — chuyển sang CIELAB, chỉ lấy **(a\*, b\*)** của pixel trong ROI. Bỏ L\* để bóng sáng/tối không ảnh hưởng; chỉ phân theo **màu sắc**.
3. **`cluster_leaf_colors`** — KMeans `k=3`, `n_init=10` (chạy 10 lần khởi tạo, lấy kết quả tốt nhất), seed 42.
4. **`select_lesion_cluster`** — cụm **đông nhất** được coi là mô lá khỏe (tham chiếu). Cụm có tâm **xa tâm tham chiếu nhất** (khoảng cách Euclid trong mặt phẳng a\*b\*) là tổn thương. Cụm rỗng được đặt khoảng cách 0 để không bị chọn. Nếu khoảng cách xa nhất < 8 đơn vị Lab → lá đồng màu → **không có tổn thương** (`None`).
5. Gán `lesion_mask[roi] = labels_ == lesion_cluster` — mảng nhãn KMeans có đúng thứ tự các pixel `True` trong ROI nên gán ngược được.
6. **`remove_tiny_lesions`** — xóa vùng < 3 pixel. Nhánh `if "max_size" in SMALL_OBJECT_PARAMETERS` để tương thích cả scikit-image mới (`max_size`) lẫn cũ (`min_size`); `signature()` đọc tham số hàm lúc import.

Giới hạn nên tự nói ra khi bị hỏi: KMeans luôn chia 3 cụm nên lá khỏe nhưng có gân/bóng vẫn có thể ra "tổn thương giả"; ngưỡng 8 và ngưỡng 1% (mục 5) giảm bớt điều đó. Không có mặt nạ gán tay để đo độ chính xác tách vùng.

---

## 5. Trích 403 đặc trưng — thư mục [features/](../src/coffee_leaf/features/)

### 5.1. Điều phối: [extractor.py](../src/coffee_leaf/features/extractor.py)

```python
def extract_features_from_path(image_path, max_side):        # dòng 81
    raw_rgb = load_resized_rgb(image_path, max_side)
    glare_mask = find_glare_mask(raw_rgb)
    processed_rgb = preprocess_rgb(raw_rgb)
    leaf_mask = find_leaf_mask(raw_rgb)                         # lá: ảnh GỐC
    lesion_mask = find_lesion_mask(processed_rgb, leaf_mask, glare_mask)  # tổn thương: ảnh ĐÃ XỬ LÝ
    return extract_features(raw_rgb, processed_rgb, leaf_mask, lesion_mask, glare_mask)
```

`extract_features` ([dòng 71](../src/coffee_leaf/features/extractor.py#L71)):
1. Kiểm tra đầu vào (`uint8`, cùng shape, mặt nạ lá không rỗng).
2. `roi_mask = tổn thương & lá & ~chói` (`build_lesion_roi_mask`).
3. **`compute_lesion_features`**: nếu diện tích tổn thương / diện tích lá **< 1%** → trả **135 số 0**. Ngược lại nối màu (102) + kết cấu (26) + hình dạng (7).
4. **`compute_leaf_features`**: màu lá (100) + LBP (90) + gradient (24) + GLCM (54) = 268.
5. Nối thành 403, kiểm tra shape và không có NaN/inf.

Thứ tự trong `list_feature_names()` **phải khớp tuyệt đối** với thứ tự `np.concatenate` — nếu không, tên cột sẽ gán sai số.

Vì sao trả số 0 thay vì bỏ? Mô hình cần vector độ dài cố định. Khối 135 số 0 là tín hiệu "không thấy tổn thương". Ngưỡng 1% loại các đốm nhiễu nhỏ.

Thực tế ít ảnh rơi vào trường hợp này: trên train chỉ 37/1.006 ảnh có khối toàn 0 (healthy 9/106, rust 19/349, leaf_miner 6, cercospora 2, brown_spot 1 — [eda_summary.json](eda/eda_summary.json)). Nghĩa là trên **hầu hết lá khỏe**, KMeans vẫn tìm ra một "vùng nghi tổn thương" (gân lá, bóng, mép vàng). Vì vậy tên gọi là vùng *nghi* tổn thương; mô hình phân biệt nhờ màu/kết cấu của vùng đó chứ không nhờ việc nó có hay không.

### 5.2. Bảng đếm đủ 403 cột

| Vùng | Khối | Tệp / hàm | Ảnh dùng | Số cột | Nhóm |
| --- | --- | --- | --- | --- | --- |
| lesion | histogram H, S, V, mỗi kênh 16 bin | color.compute_lesion_color_features | processed | 48 | color |
| lesion | histogram L, a, b, mỗi kênh 16 bin | như trên | processed | 48 | color |
| lesion | trung bình + độ lệch chuẩn L, a, b | như trên | processed | 6 | color |
| lesion | GLCM 6 thuộc tính, khoảng cách 1 | texture.compute_lesion_texture_features | processed → xám | 6 | texture |
| lesion | LBP bán kính 1 và 2, mỗi cái 10 bin | như trên | processed → xám | 20 | texture |
| lesion | hình dạng | shape.compute_shape_features | — | 7 | shape |
| **lesion cộng** | | | | **135** | |
| leaf | histogram 2D (a, b) 10 × 10, căn bậc hai | color.compute_leaf_color_features | processed | 100 | color |
| leaf | LBP trên L, a, b × bán kính 1, 2, 3 × 10 bin, căn bậc hai | texture.compute_leaf_lbp_features | raw | 90 | texture |
| leaf | histogram độ lớn gradient L, a, b × 8 bin, căn bậc hai | gradient.compute_gradient_features | raw | 24 | gradient |
| leaf | GLCM 6 thuộc tính × L, a, b × khoảng cách 1, 2, 4 | texture.compute_leaf_glcm_features | raw | 54 | texture |
| **leaf cộng** | | | | **268** | |

Tổng nhóm: color 202, texture 170, gradient 24, shape 7 — khớp với [models/tree_importance_by_group.csv](../models/tree_importance_by_group.csv).

### 5.3. [channels.py](../src/coffee_leaf/features/channels.py) — đổi không gian màu

- `validate_rgb_image`: phải là `ndarray (H, W, 3)` kiểu `uint8`, H, W > 0.
- `convert_to_hsv`: H đổi sang độ (0–360), S, V trong [0, 1].
- `convert_to_lab`: L ∈ [0, 100], a, b khoảng [−128, 127].
- `convert_to_gray`: công thức độ sáng chuẩn `0.299R + 0.587G + 0.114B` qua phép nhân ma trận `@`.
- `quantize_channel(ch, low, high)`: kẹp giá trị vào [low, high] rồi co giãn tuyến tính về 0..255 `uint8`. Cần vì LBP/GLCM làm việc trên số nguyên.

### 5.4. [masks.py](../src/coffee_leaf/features/masks.py)

- `validate_mask`: mặt nạ phải là mảng 2D `bool`, đúng shape mong đợi.
- `build_lesion_roi_mask`: `lesion & leaf & ~glare`.
- `shrink_mask(mask, k)`: **co (erosion)** mặt nạ bằng cửa sổ vuông k×k, `border_value=0` coi ngoài ảnh là nền. Dùng để chỉ lấy pixel mà cả cửa sổ lân cận đều nằm trong lá → LBP/gradient không bị "nhìn thấy" nền ở mép lá.

### 5.5. [color.py](../src/coffee_leaf/features/color.py)

- `normalize_histogram`: chia cho tổng → tổng bằng 1 (phân phối xác suất), nên **không phụ thuộc kích thước vùng**. `max(total, 1)` chống chia 0.
- `compute_channel_histograms`: `np.histogram(values, bins=16, range=...)` cho từng kênh rồi nối.
- `compute_lesion_color_features`: 3 histogram HSV + 3 histogram Lab + mean Lab + std Lab (`ddof=0` = độ lệch chuẩn tổng thể).
- `compute_leaf_color_features`: `np.histogram2d(a, b, bins=10, range=((-50,50), (-30,70)))` — đếm pixel lá theo 100 ô màu. Lấy **căn bậc hai** (biến đổi Hellinger): làm ô nhỏ nổi lên, ô lớn bớt áp đảo; khoảng cách Euclid trên căn bậc hai xấp xỉ khoảng cách Hellinger giữa hai phân phối — hợp với kernel RBF.
- `list_*_names`: sinh tên cột, ví dụ `lesion_hsv_h_00`, `leaf_ab_hist_a03_b07`.

Lưu ý: `np.histogram` **bỏ qua** giá trị ngoài `range`, sau đó chuẩn hóa theo số còn lại.

### 5.6. [texture.py](../src/coffee_leaf/features/texture.py) — phần khó nhất

**LBP (Local Binary Pattern)** — `compute_lbp_histogram` ([dòng 44](../src/coffee_leaf/features/texture.py#L44)):
- Với mỗi pixel, so 8 điểm lân cận trên vòng tròn bán kính r với pixel trung tâm → 8 bit. Kiểu `"uniform"` gộp các mẫu có ≤ 2 lần chuyển 0↔1 thành 9 mã (0..8) và mọi mẫu khác vào mã 9 → **10 bin** (`LBP_BIN_COUNT = 10` = P + 2).
- Chỉ đếm pixel tâm có cửa sổ `(2r+1)×(2r+1)` nằm trọn trong mặt nạ (`shrink_mask`).
- Nếu ảnh nhỏ hơn cửa sổ hoặc không còn pixel tâm → 10 số 0.
- Ý nghĩa: đo kiểu kết cấu cục bộ (cạnh, góc, vùng phẳng, đốm), không phụ thuộc độ sáng tuyệt đối.

**GLCM (ma trận đồng xuất hiện mức xám)**:
- `reduce_to_levels`: `uint8 // 16` → 16 mức (0..15). Ít mức → ma trận 16×16 không quá thưa.
- `GLCM_DIRECTIONS = ((0,1), (1,0), (1,1), (-1,1))` = 4 hướng 0°, 90°, 45°, 135°.
- `get_offset_slices` + `list_valid_pairs` ([dòng 60–83](../src/coffee_leaf/features/texture.py#L60-L83)): cắt ảnh thành hai lát lệch nhau một khoảng `(row_shift, col_shift)` để ghép mỗi pixel với pixel "hàng xóm" của nó; chỉ giữ cặp mà **cả hai** pixel nằm trong mặt nạ. Kết quả là mảng N×2 các cặp mức xám.
- **Mẹo** ở `compute_glcm_properties_for_offset` ([dòng 97](../src/coffee_leaf/features/texture.py#L97)): `graycomatrix` của skimage không nhận mặt nạ. Tác giả coi mảng N×2 như một "ảnh" có 2 cột và gọi `graycomatrix(pair_image, [1], [0])` — khoảng cách 1, góc 0 nghĩa là mỗi hàng đóng góp đúng một cặp (cột 0, cột 1). Vậy là đếm đồng xuất hiện chỉ trong vùng mặt nạ. `symmetric=True` đếm cả (i,j) và (j,i); `normed=True` chuẩn hóa thành xác suất.
- `read_glcm_properties`: 6 thuộc tính — contrast, dissimilarity (độ chênh lệch), homogeneity (độ đồng nhất), ASM, energy (= √ASM), correlation. Vùng đồng màu tuyệt đối làm correlation = NaN → thay bằng 1,0.
- Không có cặp hợp lệ → `EMPTY_GLCM_PROPERTIES = (0,0,0,0,0,1)`.
- `compute_glcm_features`: tính cho 4 hướng rồi **lấy trung bình** → bất biến với xoay ảnh (gần đúng).

**Hàm cấp cao:**
- `compute_lesion_texture_features`: ảnh xám (processed) → GLCM d=1 (6) + LBP r=1,2 (20) = 26.
- `quantize_lab_texture_channels`: Lab của ảnh **gốc**, lượng tử L∈[0,100], a,b∈[−64,64] về 0..255.
- `compute_leaf_lbp_features`: 3 kênh × 3 bán kính × 10 bin, lấy căn bậc hai = 90.
- `compute_leaf_glcm_features`: 3 kênh × 3 khoảng cách × 6 = 54.

### 5.7. [gradient.py](../src/coffee_leaf/features/gradient.py)

- `np.gradient` tính đạo hàm theo hàng và cột (sai phân trung tâm); `np.hypot` → độ lớn `√(gx² + gy²)`.
- Chỉ lấy pixel trong lá đã co 3×3 (tránh gradient lớn giả ở mép lá/nền).
- Histogram 8 bin, khoảng L: [0, 30], a, b: [0, 20]; chuẩn hóa và căn bậc hai.
- Ý nghĩa: lá bệnh có nhiều biên màu/sáng đột ngột hơn lá khỏe.

### 5.8. [shape.py](../src/coffee_leaf/features/shape.py) — 7 số hình dạng tổn thương

| Tên | Cách tính |
| --- | --- |
| `region_count` | số vùng tổn thương liên thông 4 hướng |
| `mean_area_ratio` | diện tích trung bình một vùng / diện tích lá |
| `max_area_ratio` | vùng lớn nhất / diện tích lá |
| `mean_eccentricity` | độ lệch tâm của ellipse khớp với vùng (0 = tròn, gần 1 = dài) |
| `mean_solidity` | diện tích / diện tích bao lồi (1 = đặc, lồi; nhỏ = lởm chởm) |
| `mean_border_distance` | `distance_transform_edt` tính khoảng cách mỗi pixel lá tới mép lá. Pad 1 pixel để mép ảnh cũng tính là mép lá. Trung bình trên pixel tổn thương rồi chia √(diện tích lá) để không phụ thuộc kích thước |
| `area_ratio` | tổng pixel tổn thương / pixel lá |

Gợi ý vấn đáp: bệnh mỏ đục lá (leaf_miner) thường là vệt dài → eccentricity cao; rỉ sắt (rust) là nhiều đốm tròn → region_count cao. Nhưng thực tế cây quyết định cho nhóm shape **độ quan trọng 0** — có thể vì thông tin đã nằm trong màu/kết cấu, hoặc mặt nạ tổn thương chưa đủ chính xác.

### 5.9. [feature_names.py](../src/coffee_leaf/features/feature_names.py)

`describe_feature("leaf_glcm_l_d1_contrast")` tách theo `_` tối đa 3 phần → `("leaf", "glcm", "l_d1_contrast")` → vùng `leaf`, nhóm `texture`. Bảng `FEATURE_GROUPS_BY_PREFIX` ánh xạ tiền tố → nhóm: `hsv/lab/ab` → color, `glcm/lbp` → texture, `shape` → shape, `grad` → gradient. Tên không theo quy ước này → `ValueError`. **Khi thêm đặc trưng mới phải đặt tên theo quy ước này.**

---

## 6. Script trích đặc trưng — [scripts/extract_features.py](../scripts/extract_features.py)

`main()` ([dòng 173](../scripts/extract_features.py#L173)):

1. `load_samples`: xây bảng ảnh, chia train/test, thêm cột `is_train`. Trích đặc trưng cho **tất cả** ảnh một lần, rồi mới tách tệp theo cờ này.
2. `get_worker_count`: số tiến trình = `n_jobs` trong config nếu có, không thì số CPU − 1.
3. `compute_all_features`: `joblib.Parallel(backend="loky", return_as="generator")` — mỗi ảnh chạy ở một tiến trình riêng. `threadpool_limits(1)` và `inner_max_num_threads=1` ngăn NumPy/OpenCV/KMeans tự mở thêm luồng (tránh N tiến trình × M luồng làm máy nghẽn).
4. `compute_feature_row`: bắt **mọi** lỗi của một ảnh, trả về `(id, None, "Lỗi: ...")` thay vì làm sập cả lô. `collect_feature_rows` gom kết quả, in tiến độ mỗi 100 ảnh.
5. Có ảnh lỗi → in danh sách và trả mã thoát 1, **không** ghi tệp (tránh dữ liệu thiếu dòng).
6. `build_feature_archive`: tạo dict gồm `features (N,403) float64`, `label_ids`, `label_names`, `image_ids`, `is_train`, `feature_names/groups/regions`.
7. `save_split_feature_files` → `split_feature_arrays` tách mảng theo mẫu (`features`, `label_ids`, `image_ids`) bằng mặt nạ `is_train`; mảng siêu dữ liệu (tên cột, tên nhãn) chép nguyên sang cả hai tệp.
8. `write_feature_archives`: **ghi nguyên tử** — ghi vào thư mục tạm trong cùng thư mục đích, xong hết mới `replace` sang tên thật. Nếu đang ghi mà lỗi, tệp cũ không bị hỏng một nửa. Mẫu này lặp lại ở train.py, evaluate.py, feature_importance.py.

Đầu ra: `data/processed/features_train.npz` (1.006 dòng) và `features_test.npz` (336 dòng).

---

## 7. Huấn luyện

### 7.1. [models/builders.py](../src/coffee_leaf/models/builders.py)

- `build_svm_pipeline(class_weight)` = `make_pipeline(StandardScaler(), SVC(kernel="rbf", random_state=42, class_weight=...))`.
- `build_decision_tree_pipeline(class_weight)` = `make_pipeline(StandardScaler(), DecisionTreeClassifier(...))`.
- `make_pipeline` tự đặt tên bước theo tên lớp viết thường: `standardscaler`, `svc`, `decisiontreeclassifier` → vì thế tham số lưới có dạng `svc__C`.
- `validate_class_weight`: chỉ chấp nhận `None` hoặc `"balanced"`.
- Nếu không truyền config, đọc `configs/default.yaml` để lấy seed.

Vì sao scaler nằm **trong** pipeline: trong CV, scaler chỉ học mean/std trên phần train của mỗi fold → không rò rỉ thông tin của fold validation.

Vì sao SVM cần chuẩn hóa: RBF dựa trên khoảng cách Euclid; cột có thang lớn (ví dụ GLCM contrast hàng chục) sẽ lấn át cột histogram (0–1). Cây quyết định thì **không cần** scaler (chia ngưỡng không đổi khi co giãn tuyến tính) — để vào chỉ cho hai pipeline giống nhau, vô hại.

### 7.2. [models/search.py](../src/coffee_leaf/models/search.py)

- `build_parameter_grid("svm")` → `{"svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.003, 0.001, 0.0003, 0.0001]}`.
- `build_group_cross_validation` → `StratifiedGroupKFold(5, shuffle=True, random_state=42)`.
- `run_grid_search`: `GridSearchCV` với
  - `scoring={"f1_macro", "accuracy"}`, `refit="f1_macro"`: chọn tham số theo macro-F1, sau đó **fit lại** trên toàn bộ train với tham số tốt nhất → `best_estimator_`.
  - `return_train_score=True`: lưu điểm trên phần train của mỗi fold để đo quá khớp.
  - `n_jobs=-1`: dùng mọi CPU. `error_score="raise"`: một tổ hợp lỗi thì dừng ngay, không lặng lẽ cho điểm NaN.
  - `groups=image_ids`.
- `build_cv_predictions`: `cross_val_predict` — mỗi ảnh train được dự đoán bởi mô hình **không** thấy nó lúc fit (out-of-fold) → dùng để vẽ ma trận nhầm lẫn CV.

Số lần fit: SVM 20 tổ hợp × 5 fold = 100, cây 12 × 5 = 60; mỗi loại 2 phiên bản `class_weight` → 320 lần fit + 4 lần refit.

### 7.3. [scripts/train.py](../scripts/train.py)

`main()` ([dòng 324](../scripts/train.py#L324)):

1. `load_training_data`: đọc npz với `allow_pickle=False` (an toàn: không thực thi mã trong tệp), kiểm tra đủ khóa, đúng 403 cột, giá trị hữu hạn, `label_ids` là chỉ số hợp lệ.
2. `validate_label_names`: `label_names` trong tệp phải khớp `label_by_code` hiện tại (tránh train với config đã đổi nhãn mà chưa trích lại đặc trưng).
3. `split_validation`: `train_test_split(test_size=val_size, stratify=label_ids, random_state=seed)` trên chỉ số hàng → 804 train + 202 validation. Mảng theo từng ảnh (`features`, `label_ids`, `image_ids`) bị cắt; `label_names`, `feature_names` giữ nguyên cho cả hai.
4. `train_candidate_models`: lặp qua `CANDIDATE_OPTIONS` (4 ứng viên), mỗi cái chạy grid search trên 804 ảnh, đo thời gian bằng `perf_counter`, tóm tắt bằng `summarize_candidate`.
5. `score_on_validation`: mỗi ứng viên dự đoán 202 ảnh validation → thêm `val_accuracy`, `val_macro_f1` vào dict ứng viên.
6. `write_cv_summary` → `cv_results.csv` (có cột val); `print_training_summary` in bảng train / CV / val và **gap_f1** = F1 train − F1 val (mức quá khớp).
7. `select_best_candidate`: `max` theo khóa `(val_macro_f1, best_cv_macro_f1)` → F1 validation cao nhất; hòa thì F1 CV cao hơn; vẫn hòa thì ứng viên đứng trước trong danh sách.
8. `write_cv_diagnostics`: dự đoán out-of-fold trên 804 ảnh → `cv_confusion_matrix.csv`, `cv_per_class.csv`. `write_val_diagnostics`: dự đoán 202 ảnh validation → `val_confusion_matrix.csv`, `val_per_class.csv`.
9. `refit_on_train_and_val`: `clone` từng pipeline đã chọn (giữ tham số, bỏ phần đã học) rồi `fit` trên 1.006 ảnh = 804 train + 202 validation. Không tìm tham số lại, không chọn lại.
10. `save_candidate_models`: lưu cả 4 vào `candidates/<model>_<weight>.joblib` (evaluate cần cả 4).
11. `save_best_model`: `best_model.joblib` + `best_model_info.json` (tham số, điểm, tên lớp, phiên bản sklearn — vì joblib/pickle chỉ chắc chắn tải được với **cùng phiên bản** sklearn).

### 7.4. [evaluation/metrics.py](../src/coffee_leaf/evaluation/metrics.py)

- `summarize_candidate`: lấy các số ở `search.cv_results_[...][best_index_]` — ví dụ `mean_test_f1_macro` thực chất là **trung bình trên fold validation**, không phải tập test.
- `format_cv_summary_row`: `None` → `"none"`, tham số → JSON, số → 4 chữ số thập phân.
- `compute_accuracy_and_macro_f1`, `build_confusion_matrix_table` (hàng = lớp thật, cột = lớp dự đoán), `build_per_class_table` (precision, recall, F1, support từng lớp). `zero_division=0`: lớp không được dự đoán lần nào thì precision = 0 thay vì cảnh báo.

**Macro-F1 là gì, vì sao dùng:** F1 từng lớp rồi lấy trung bình cộng không trọng số. Dữ liệu lệch lớp (rust nhiều gấp ~3 lần cercospora), accuracy có thể cao chỉ nhờ đoán đúng lớp đông. Macro-F1 bắt mô hình phải tốt ở cả lớp ít mẫu.

---

## 8. Đánh giá, độ quan trọng, EDA

### 8.1. [scripts/evaluate.py](../scripts/evaluate.py)

1. Đọc `best_model_info.json`, đọc test npz (dùng lại hàm kiểm tra của `train`), kiểm tra tên lớp khớp cả config lẫn mô hình.
2. `load_cv_scores`: đọc `cv_results.csv`, bắt buộc đủ đúng 4 ứng viên.
3. `score_candidates`: tải **cả 4** mô hình, dự đoán test, ghép với điểm CV. Cột `selected_by_val` đánh dấu mô hình đã chọn bằng validation **trước khi nhìn test**.
4. Ghi `test_results.csv`, ma trận nhầm lẫn + per-class của mô hình được chọn, in bảng.

`if __package__: from . import train else: import train` — cho phép chạy cả `python scripts/evaluate.py` lẫn import như module trong test (`from scripts import evaluate`).

Tập test chỉ dùng để **báo cáo**; chấm cả 4 ứng viên cho minh bạch nhưng **không** dùng kết quả test để chọn lại (nếu chọn theo test thì điểm test không còn khách quan).

### 8.2. [evaluation/feature_importance.py](../src/coffee_leaf/evaluation/feature_importance.py) + [scripts/feature_importance.py](../scripts/feature_importance.py)

- `select_best_tree_name`: trong 2 cây, chọn theo F1 validation giảm dần, F1 CV giảm dần, ưu tiên `none`. Lần chạy cũ (chọn theo CV) ra `decision_tree_none`.
- `find_tree_classifier`: tìm bước `DecisionTreeClassifier` trong pipeline.
- `extract_tree_importances`: `feature_importances_` = tổng mức giảm Gini mà mỗi cột đem lại qua các lần chia, chuẩn hóa tổng = 1 (có kiểm tra).
- `summarize_importances`: `groupby` theo nhóm/vùng rồi cộng.
- Ghi 4 CSV: theo cột, theo nhóm, theo vùng, theo nhóm × vùng.

Vì sao chỉ đo trên cây? SVM RBF không có `feature_importances_`. Muốn đo cho SVM phải dùng `sklearn.inspection.permutation_importance` (gợi ý mở rộng).

### 8.3. EDA: [scripts/run_eda.py](../scripts/run_eda.py), [analysis/summaries.py](../src/coffee_leaf/analysis/summaries.py), [analysis/plots.py](../src/coffee_leaf/analysis/plots.py)

Chỉ dùng tập **train** (không nhìn test). Sinh vào `docs/eda/`:
- Bảng: số dòng theo mã, số train/test mỗi lớp, chéo đa nhãn (một ảnh bật nhiều cờ bệnh `miner/rust/phoma/cercospora`), mức độ bệnh `severity`, kích thước ảnh, tỷ lệ tổn thương theo lớp, số ảnh có khối tổn thương toàn 0, cột hằng số, cặp cột tương quan |r| ≥ 0,9, PCA (bao nhiêu thành phần đạt 90% phương sai).
- 8 hình: phân bố lớp, đa nhãn, severity, ảnh mẫu, lớp phủ tách vùng, tỷ lệ tổn thương, heatmap tương quan, PCA 2D.
- `plt.switch_backend("Agg")`: vẽ không cần màn hình.

---

## 9. Công thức sửa và thêm chức năng

Quy tắc chung: **đổi đặc trưng → chạy lại từ `extract_features`**; **đổi mô hình/lưới → chạy lại từ `train`**. Thứ tự đầy đủ:

```bash
python scripts/extract_features.py
python scripts/train.py
python scripts/evaluate.py
python scripts/feature_importance.py
python -m pytest
```

### 9.1. Đổi lưới tham số, số fold, tỷ lệ test

Chỉ sửa [configs/default.yaml](../configs/default.yaml). Ví dụ thêm `C: [0.1, 1, 10, 100, 1000]`. Đổi `test_size` hoặc `seed` → phải trích lại đặc trưng (vì cờ `is_train` nằm trong npz).

### 9.2. Thêm một mô hình mới (ví dụ Random Forest)

1. [builders.py](../src/coffee_leaf/models/builders.py): thêm
   ```python
   from sklearn.ensemble import RandomForestClassifier

   def build_random_forest_pipeline(class_weight, configuration=None):
       validate_class_weight(class_weight)
       seed = get_model_seed(configuration)
       classifier = RandomForestClassifier(random_state=seed, class_weight=class_weight)
       return make_pipeline(StandardScaler(), classifier)
   ```
2. [search.py `build_parameter_grid`](../src/coffee_leaf/models/search.py#L17): thêm nhánh `elif model_name == "random_forest": estimator_name = "randomforestclassifier"`.
3. Config: thêm khối
   ```yaml
   random_forest:
     n_estimators: [100, 300]
     max_depth: [null, 10, 20]
   ```
4. [train.py](../scripts/train.py): thêm `("random_forest", None), ("random_forest", "balanced")` vào `CANDIDATE_OPTIONS`; thêm `"random_forest": build_parameter_grid("random_forest", configuration)` vào `build_candidate_parameter_grids`; sửa `train_candidate_model` thành chọn builder theo tên (hiện tại `else` mặc định là cây).
5. Thông báo lỗi "four candidates" trong train.py/evaluate.py và các test đếm `== 4` trong [tests/test_evaluation.py](../tests/test_evaluation.py) phải sửa thành 6.

Mô hình **không** có `class_weight` (ví dụ KNN) thì `validate_class_weight` và vòng `class_weight` cần nhánh riêng — đó là lý do chọn Random Forest làm ví dụ.

### 9.3. Thêm một đặc trưng mới (ví dụ 3 số: tỷ lệ pixel tối/vàng/nâu trên lá)

1. Viết hàm `compute_xxx(...)` trả `np.ndarray` **độ dài cố định**, luôn hữu hạn, và `list_xxx_names()` trả đúng số tên.
2. Tên theo quy ước `<lesion|leaf>_<tiền tố nhóm>_<chi tiết>`, ví dụ `leaf_hsv_dark_ratio` (tiền tố `hsv` → nhóm color). Tiền tố mới phải thêm vào `FEATURE_GROUPS_BY_PREFIX`.
3. Trong [extractor.py](../src/coffee_leaf/features/extractor.py): nối vào `compute_leaf_features` (hoặc `compute_lesion_features`) **và** `list_feature_names` ở **cùng vị trí**.
4. Đổi số cứng 403 ở **3 chỗ**: `extractor.EXPECTED_FEATURE_COUNT`, `train.EXPECTED_FEATURE_COUNT`, `feature_importance.EXPECTED_FEATURE_COUNT`; nếu đặc trưng thuộc vùng tổn thương đổi thêm `LESION_FEATURE_COUNT = 135`.
5. Sửa các test kiểm tra 403/135/268 ([tests/test_features.py](../tests/test_features.py), [tests/test_extract_features.py](../tests/test_extract_features.py), [tests/test_evaluation.py](../tests/test_evaluation.py)).
6. Chạy lại toàn bộ chuỗi.

### 9.4. Viết phần suy luận ảnh mới (đang trống)

[src/coffee_leaf/inference/predictor.py](../src/coffee_leaf/inference/predictor.py) — bản tối giản tái dùng đúng đường trích đặc trưng lúc train:

```python
import json
from pathlib import Path

from coffee_leaf.features.extractor import extract_features_from_path
from coffee_leaf.models.persistence import load_model


def load_predictor(model_path, info_path):
    model = load_model(model_path)
    class_names = json.loads(Path(info_path).read_text(encoding="utf-8"))["class_names"]
    return model, class_names


def predict_image(image_path, model, class_names, max_side=256):
    features = extract_features_from_path(image_path, max_side)
    label_id = int(model.predict(features.reshape(1, -1))[0])  # mô hình cần mảng 2D (1, 403)
    return class_names[label_id]
```

Mô hình có sẵn trong repo: `models/candidates/svm_balanced.joblib` (chính là mô hình được chọn) và `models/best_model_info.json`. `best_model.joblib` bị `.gitignore` nên không có trong repo. Cần đúng sklearn 1.9.1 để tải.

`model.predict` trả **label_id**; `class_names[label_id]` đổi thành tên nhờ `class_names` trong JSON được ghi theo `best_model.classes_` (0..4). Lưu ý `max_side` phải trùng `image_max_size` lúc train.

Nếu cần xác suất: SVC đang không bật `probability=True` nên không có `predict_proba`; dùng `decision_function` để xếp hạng, hoặc train lại với `probability=True`.

Streamlit ([app/streamlit_app.py](../app/streamlit_app.py)) bản tối giản:

```python
import tempfile

import streamlit as st

from coffee_leaf.inference.predictor import load_predictor, predict_image

model, class_names = load_predictor("models/candidates/svm_balanced.joblib", "models/best_model_info.json")
uploaded = st.file_uploader("Ảnh lá cà phê", type=["jpg", "jpeg", "png"])
if uploaded:
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as image_file:
        image_file.write(uploaded.getvalue())
    st.image(uploaded)
    st.success(predict_image(image_file.name, model, class_names))
```

Chạy: `streamlit run app/streamlit_app.py`. Ảnh không tìm được lá sẽ ném `ValueError` từ `validate_leaf_area` — nên bọc `try/except` và hiện thông báo.

### 9.5. Thêm/bỏ một lớp bệnh

Sửa `label_by_code` và `ignored_codes` (và `classes` để test qua). Trích lại đặc trưng — `validate_label_names` trong train/evaluate sẽ báo lỗi nếu quên.

### 9.6. Đổi kích thước ảnh

`image_max_size` trong config. Ảnh càng nhỏ càng nhanh nhưng mất chi tiết đốm nhỏ; các ngưỡng pixel tuyệt đối (lá ≥ 40 px, đốm ≥ 3 px) có thể cần chỉnh theo.

---

## 10. Những điểm dễ bị hỏi vặn

1. **`StratifiedGroupKFold` với `groups=image_ids`** — mỗi ảnh là một nhóm riêng nên hiện tại **tương đương `StratifiedKFold`**. Thiết kế này để sẵn: nếu có ID cây/phiên chụp, chỉ cần truyền nhóm đó vào là các ảnh cùng cây không rơi vào cả train lẫn validation. Thành thật nói ra là điểm cộng.
2. **Scaler trước Decision Tree** là thừa về mặt toán học nhưng vô hại; giữ cho hai pipeline đồng nhất.
3. **`classes` trong config** không điều khiển thứ tự nhãn; `label_by_code` mới quyết định.
4. **Khối 135 số 0** khi vùng nghi tổn thương < 1% lá — tín hiệu có chủ đích, không phải lỗi. Nhưng chỉ 37/1.006 ảnh train rơi vào trường hợp này, kể cả lá khỏe chỉ 9/106: phần lớn lá khỏe vẫn có "vùng nghi tổn thương" do KMeans luôn tách ra một cụm màu khác biệt. Đừng nói "lá khỏe thì khối tổn thương bằng 0".
5. **Hai ảnh raw/processed** — biết chính xác khối nào dùng ảnh nào (bảng mục 5.2).
6. **Quá khớp:** SVM chọn: F1 train 0,983, CV 0,808, val 0,838, test 0,807. Cây `balanced` có khoảng cách train–val lớn nhất (0,873 vs 0,669). Ở lần chạy cũ, cây `balanced` với `min_samples_leaf=1` đạt train 1,000 nhưng CV 0,709: quá khớp nặng.
7. **CV, val và test gần nhau** (0,808 / 0,838 / 0,807) → ước lượng đáng tin; test thấp hơn val một chút vì val đã được dùng để chọn.
8. **`class_weight="balanced"`**: trọng số lớp = `n_mẫu / (n_lớp × n_mẫu_lớp_đó)`. Với SVM, chỉ hơn 0,001 F1 CV — nhỏ hơn độ lệch giữa các fold, nên khác biệt không có ý nghĩa thống kê. Nó được chọn đơn giản vì F1 CV cao hơn (0,8209 vs 0,8200); std thấp hơn (0,012 vs 0,021) là điểm cộng thêm, không phải lý do chọn.
9. **`gamma="scale"`** = `1 / (n_features × X.var())`; sau chuẩn hóa ≈ 1/403 ≈ 0,0025. Tham số thắng 0,001 nhỏ hơn → ranh giới mượt hơn. `C` lớn → phạt lỗi mạnh hơn, biên hẹp hơn, dễ quá khớp hơn.
10. **cercospora yếu nhất** (F1 test 0,608): ma trận test cho thấy bị nhầm với rust (4), leaf_miner (4); ngược lại 9 ảnh rust bị đoán thành cercospora. Lý do có thể: 52/147 ảnh cercospora cũng bật cờ rust (ảnh đa bệnh), triệu chứng đốm nâu tròn giống nhau ở 256 px.
11. **Không có epoch**: SVM giải bài toán tối ưu lồi một lần; cây xây tham lam một lần.
12. **Nhóm shape độ quan trọng 0** chỉ nói về một cây cụ thể, không có nghĩa đặc trưng vô dụng với SVM.
13. **An toàn khi đọc tệp**: `yaml.safe_load`, `np.load(allow_pickle=False)`. Riêng `joblib.load` dùng pickle → chỉ tải mô hình từ nguồn tin cậy.
14. **Ghi nguyên tử** (thư mục tạm + `replace`) để không bao giờ để lại tệp kết quả hỏng nửa chừng.
15. **Song song hóa** có giới hạn luồng bên trong để tránh oversubscription.
16. **Train / validation / test = 804 / 202 / 336 (≈ 60/15/25).** Validation tách từ tập train trong `train.py`, không rò rỉ vì đặc trưng tính riêng từng ảnh; tập test giữ nguyên. CV 5-fold chọn tham số, validation chọn 1 trong 4 ứng viên, test chỉ báo cáo. Sau khi chốt, cả 4 ứng viên học lại trên 1.006 ảnh train + validation với đúng tham số đã chọn, rồi mới chấm test.

---

## 11. Câu hỏi tự kiểm tra

Trả lời được hết là đủ tự tin vấn đáp. Đáp án nằm trong các mục trên.

1. Vì sao `select_leaf_region` cần hạt giống thay vì chỉ chọn vùng lớn nhất?
2. Vì sao KMeans chạy trên (a\*, b\*) mà không phải RGB hay có L\*?
3. Cụm tổn thương được chọn theo quy tắc nào? Khi nào trả "không có tổn thương"?
4. `binary_fill_holes` giải quyết vấn đề gì?
5. Tính nhanh: vì sao lesion có 135 cột? leaf có 268?
6. Mẹo nào giúp tính GLCM chỉ trong vùng mặt nạ?
7. Vì sao lấy căn bậc hai các histogram?
8. Vì sao `StandardScaler` phải ở trong `Pipeline` khi chạy CV?
9. `refit="f1_macro"` làm gì sau khi grid search xong?
10. Vì sao chấm cả 4 mô hình trên test nhưng không chọn lại theo test?
11. Nếu thêm 5 đặc trưng mới cho toàn lá, phải sửa những số nào ở đâu?
12. `model.predict` trả về gì và đổi sang tên lớp thế nào?
13. Một ảnh nền vàng, lá rất nhỏ — chỗ nào trong mã có thể ném lỗi?
14. Nếu đổi `seed`, những tệp nào phải tạo lại?

---

## 12. Bài tập thực hành (theo độ khó)

1. Đổi `LESION_MIN_AREA_RATIO` từ 0,01 thành 0,02, chạy lại test xem test nào hỏng và vì sao.
2. Thêm `C: 1000` vào lưới SVM, train lại, so sánh `cv_results.csv`.
3. Viết `predictor.py` theo mục 9.4 và thêm một test trong [tests/test_predictor.py](../tests/test_predictor.py) (đang rỗng) dùng mô hình giả fit trên dữ liệu ngẫu nhiên 403 cột.
4. Thêm `permutation_importance` cho SVM trên tập test, gom theo nhóm như cây.
5. Thêm Random Forest theo mục 9.2.
