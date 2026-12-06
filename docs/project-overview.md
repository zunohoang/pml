# Tổng quan dự án: làm gì, dùng gì, chạy theo luồng nào

Đọc tài liệu này đầu tiên. Nó trả lời ba câu hỏi lớn bằng lời thường, không đi vào từng hàm. Muốn đi sâu: [code-walkthrough.md](code-walkthrough.md) (từng hàm), [change-playbook.md](change-playbook.md) (thêm chức năng, vẽ biểu đồ).

---

## 1. Dự án làm gì

**Nhìn một ảnh chụp cả chiếc lá cà phê và đoán lá đó thuộc 1 trong 5 loại:**

| Nhãn | Nghĩa | Số ảnh dùng |
| --- | --- | ---: |
| `healthy` | lá khỏe | 142 |
| `leaf_miner` | sâu đục lá: ấu trùng ăn bên trong lá, để lại mảng nâu khô | 253 |
| `rust` | bệnh gỉ sắt: đốm vàng cam | 465 |
| `brown_spot` | đốm nâu (trong BRACOL ứng với cờ `phoma`) | 346 |
| `cercospora` | đốm mắt cua do nấm Cercospora | 136 |

- **Đầu vào:** một ảnh JPG lá cà phê trên nền sáng.
- **Đầu ra:** một nhãn trong 5 nhãn trên.
- **Loại bài toán:** phân loại ảnh nhiều lớp (multi-class classification), học có giám sát.

Dữ liệu là bộ công khai **BRACOL** (Krohling và cộng sự, 2019, giấy phép CC BY 4.0). Từ 1.747 dòng CSV, dự án dùng được **1.342 ảnh**, chia **1.006 train / 336 test**. Lớp đông nhất (rust 465) gấp **3,4 lần** lớp ít nhất (cercospora 136) → dữ liệu **mất cân bằng**.

---

## 2. Hướng tiếp cận: học máy "cổ điển", không dùng mạng nơ-ron

Có hai cách làm phân loại ảnh:

| | Học sâu (CNN) | **Dự án này: đặc trưng thủ công + bộ phân loại** |
| --- | --- | --- |
| Ai quyết định "nhìn vào đâu" | mạng tự học từ pixel | con người thiết kế công thức đo màu, kết cấu, hình dạng |
| Đầu vào của mô hình | ảnh thô | vector 403 con số |
| Cần bao nhiêu dữ liệu | nhiều (hàng chục nghìn ảnh, hoặc mô hình pretrained) | ít hơn (1.006 ảnh vẫn chạy được) |
| Cần GPU | thường có | không |
| Giải thích được | khó | mỗi cột có ý nghĩa rõ, đo được độ quan trọng |

Vì vậy dự án có **hai nửa** rõ rệt:

1. **Xử lý ảnh (computer vision):** biến mỗi ảnh thành 403 con số mô tả màu sắc, kết cấu, gradient và hình dạng của lá và của vùng nghi bị bệnh.
2. **Học máy (machine learning):** dạy hai mô hình **SVM** và **Decision Tree** đoán nhãn từ 403 con số đó, chọn mô hình tốt nhất bằng cross-validation, rồi chấm trên tập test.

---

## 3. Dùng gì

### 3.1. Thư viện

| Thư viện | Dùng để làm gì | Ở đâu |
| --- | --- | --- |
| **NumPy** | mảng số: ảnh là mảng `(H, W, 3)`, mặt nạ là mảng `True/False`, vector đặc trưng | khắp nơi |
| **pandas** | bảng dữ liệu: đọc CSV, lọc dòng, gán nhãn, ghi kết quả CSV | `data/`, `evaluation/`, `analysis/`, scripts |
| **Pillow (PIL)** | mở ảnh JPG, xoay theo EXIF, thu nhỏ | `preprocessing/image.py` |
| **OpenCV (cv2)** | đổi màu RGB↔LAB, CLAHE, phép hình thái học (mở/đóng) | `preprocessing/` |
| **scikit-image** | đổi màu HSV/Lab, đánh số vùng liên thông, LBP, GLCM, thuộc tính vùng | `preprocessing/`, `features/` |
| **SciPy** | lấp lỗ mặt nạ, co mặt nạ (erosion), khoảng cách tới mép lá | `segmentation.py`, `masks.py`, `shape.py` |
| **scikit-learn** | KMeans (tách vết bệnh), chia train/test, `StandardScaler`, `SVC`, `DecisionTreeClassifier`, `GridSearchCV`, chỉ số đánh giá, PCA | `segmentation.py`, `data/split.py`, `models/`, `evaluation/` |
| **joblib** | chạy song song nhiều ảnh; lưu/tải mô hình `.joblib` | `extract_features.py`, `models/persistence.py` |
| **threadpoolctl** | giới hạn số luồng bên trong mỗi tiến trình để máy không bị quá tải | scripts, `models/search.py` |
| **PyYAML** | đọc tệp cấu hình | `config.py` |
| **Matplotlib** | vẽ biểu đồ | `evaluation/plots.py`, `analysis/plots.py` |
| **pytest** | kiểm thử tự động | `tests/` |
| **Streamlit** | (dự kiến) giao diện web upload ảnh — **chưa viết** | `app/streamlit_app.py` |

Môi trường: Python 3.12, cài bằng `pip install -e .`. Huấn luyện chạy trên **Google Colab** ([notebooks/02_train_colab.ipynb](../notebooks/02_train_colab.ipynb)), trích đặc trưng chạy trên máy có ảnh hoặc ngay trên Colab (mục 4 của notebook, từ `data/raw/leaf.zip`).

### 3.2. Kỹ thuật / thuật toán

| Kỹ thuật | Một câu giải thích | Dùng cho |
| --- | --- | --- |
| Không gian màu **HSV** | tách màu (H), độ đậm màu (S), độ sáng (V) | lọc pixel lá, tìm điểm chói |
| Không gian màu **CIELAB** | L = sáng, a = xanh↔đỏ, b = xanh dương↔vàng; khoảng cách gần với cảm nhận mắt người | tách vết bệnh, đặc trưng màu |
| **Cân bằng trắng gray-world** | giả định trung bình ảnh là xám, chỉnh từng kênh để bỏ ám màu do ánh sáng | tiền xử lý |
| **CLAHE** | cân bằng độ sáng theo từng ô nhỏ, có giới hạn | tiền xử lý |
| **Excess Green (2g−r−b)** | chỉ số "độ xanh lá" của pixel | tìm hạt giống của lá |
| **Hình thái học** (mở, đóng, co, lấp lỗ) | dọn nhiễu, lấp khe trên mặt nạ đen trắng | mặt nạ lá |
| **KMeans** (k=3) | gom pixel thành 3 nhóm màu; nhóm khác xa nhóm đông nhất = nghi bệnh | mặt nạ vết bệnh |
| **Histogram** | đếm pixel theo khoảng giá trị | đặc trưng màu, gradient |
| **LBP** | mã hóa kiểu sáng–tối quanh mỗi pixel | đặc trưng kết cấu |
| **GLCM** | đếm các cặp mức xám cạnh nhau → độ tương phản, đồng nhất… | đặc trưng kết cấu |
| **Gradient** | mức thay đổi giữa pixel kề nhau | đặc trưng biên/độ gồ ghề |
| **Thuộc tính vùng** | số đốm, kích thước, độ dẹt, độ đặc, vị trí so với mép lá | đặc trưng hình dạng |
| **StandardScaler** | đưa mỗi cột về trung bình 0, độ lệch 1 | trước mô hình |
| **SVM, kernel RBF** | tìm ranh giới phi tuyến tách các lớp dựa trên khoảng cách giữa các mẫu | mô hình 1 |
| **Decision Tree** | chuỗi câu hỏi "cột X > ngưỡng?" | mô hình 2, đo độ quan trọng đặc trưng |
| **Grid search + 5-fold CV** | thử mọi tổ hợp tham số, mỗi tổ hợp chấm 5 lần trên 5 phần train khác nhau | chọn tham số |
| **Tập validation cố định** | 202 ảnh tách từ train, không dùng để học | chọn 1 trong 4 mô hình |
| **Macro-F1** | F1 từng lớp rồi lấy trung bình đều → lớp ít mẫu cũng quan trọng như lớp đông | tiêu chí chọn |
| **class_weight="balanced"** | tăng trọng số lỗi của lớp ít mẫu | xử lý mất cân bằng |

---

## 4. Luồng chạy

### 4.1. Toàn cảnh: 3 giai đoạn, mỗi giai đoạn là một lệnh

```
 ┌──────────────────────────── GIAI ĐOẠN 1: TRÍCH ĐẶC TRƯNG (máy có ảnh) ───────────────────────────┐
 │  dataset.csv + 1.401 ảnh JPG                                                                       │
 │     │ lọc nhãn 0–4, bỏ dòng thiếu ảnh            → 1.342 ảnh có nhãn                               │
 │     │ chia phân tầng 75/25, seed 42               → cờ train / test                                │
 │     │ mỗi ảnh → 403 số (chạy song song)                                                            │
 │     ▼                                                                                              │
 │  features_train.npz (1.006 × 403)      features_test.npz (336 × 403)                               │
 └────────────────────────────────────────────────────────────────────────────────────────────────────┘
                     │ (chép 2 tệp npz lên Google Drive — không cần chép ảnh)
 ┌──────────────────────────── GIAI ĐOẠN 2: HUẤN LUYỆN (Colab) — chỉ dùng features_train.npz ────────┐
 │  tách 1.006 ảnh → train 804 + validation 202 (phân tầng, seed 42)                                  │
 │  4 ứng viên: SVM / Cây  ×  class_weight none / balanced                                            │
 │  mỗi ứng viên: grid search tham số trên 804 ảnh, chấm bằng macro-F1 trung bình 5 fold              │
 │  chấm 4 ứng viên trên 202 ảnh validation → chọn ứng viên có macro-F1 validation cao nhất           │
 │  ghi: 4 mô hình .joblib, cv_results.csv, ma trận nhầm lẫn CV + val, best_model_info.json           │
 └────────────────────────────────────────────────────────────────────────────────────────────────────┘
                     │
 ┌──────────────────────────── GIAI ĐOẠN 3: ĐÁNH GIÁ & BÁO CÁO ───────────────────────────────────────┐
 │  evaluate.py           chấm 4 mô hình trên TEST (chỉ để báo cáo)  → accuracy 0,851, macro-F1 0,807 │
 │  feature_importance.py cây quyết định dùng cột nào nhiều nhất     → màu chiếm 76%                  │
 │  run_eda.py            thống kê + biểu đồ khám phá dữ liệu (chỉ trên train) → docs/eda/            │
 └────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

Vì sao tách 3 giai đoạn qua tệp trung gian:
- Xử lý ảnh **chậm** (KMeans, LBP, GLCM cho từng ảnh) nhưng chỉ cần làm **một lần**. Thử mô hình nhiều lần thì chỉ đọc lại tệp npz, rất nhanh.
- Lên Colab chỉ cần mang 2 tệp npz nhỏ thay vì cả nghìn ảnh.
- Tập test bị khóa riêng từ đầu, giai đoạn 2 không bao giờ nhìn thấy nó → điểm test khách quan.
- Validation được tách ở giai đoạn 2 vì đặc trưng tính riêng từng ảnh (không rò rỉ), nên không phải trích lại đặc trưng và tập test giữ nguyên.

### 4.2. Hành trình của MỘT bức ảnh (giai đoạn 1)

Ví dụ ảnh `123.jpg`, kích thước gốc 2048 × 1024:

```
1. Đọc & thu nhỏ          123.jpg ──► raw_rgb  (128 × 256 × 3, uint8)      xoay EXIF, cạnh dài ≤ 256
2. Tìm điểm chói          raw_rgb ──► glare_mask (128 × 256, True/False)    pixel rất sáng & gần trắng
3. Chỉnh màu              raw_rgb ──► processed_rgb                         cân bằng trắng + CLAHE
4. Khoanh chiếc lá        raw_rgb ──► leaf_mask                             lọc màu HSV, chọn vùng có nhiều
                                                                            pixel xanh nhất, lấp lỗ
5. Khoanh vùng nghi bệnh  processed_rgb + leaf_mask − glare ──► lesion_mask
                                                                            KMeans 3 nhóm màu (a*, b*);
                                                                            nhóm khác xa nhóm đông nhất
6. Đo 403 con số
   ├─ trên vùng nghi bệnh (135):  màu 102 · kết cấu 26 · hình dạng 7
   │      (nếu vùng nghi bệnh < 1% lá → 135 số 0)
   └─ trên toàn lá (268):         màu 100 · kết cấu LBP 90 · gradient 24 · kết cấu GLCM 54
7. Kiểm tra đủ 403 số, không có NaN  ──► một hàng trong features.npz
```

Hình minh họa bước 4–5 (lá tô xanh, vùng nghi bệnh tô cam): `docs/eda/figures/05_segmentation_overlays.png` (sinh ra khi chạy `run_eda.py`).

### 4.3. Hành trình của tập train trong huấn luyện (giai đoạn 2)

```
features_train.npz (1.006 ảnh)
   │
   ├─ tách validation 202 ảnh (cất riêng) ─────────────────────────┐
   │                                                                │
   ├─ 804 ảnh train còn lại: chia 5 phần (giữ tỷ lệ lớp)            │
   │
   ├─ với mỗi ứng viên (4) và mỗi tổ hợp tham số (SVM 20, cây 12):
   │     lặp 5 lần: học trên 4 phần  ─►  chấm macro-F1 trên phần còn lại
   │     (StandardScaler cũng chỉ học trên 4 phần đó → không rò rỉ)
   │     điểm của tổ hợp = trung bình 5 lần
   │
   ├─ mỗi ứng viên giữ tổ hợp tốt nhất, học lại trên cả 804 ảnh     │
   │                                                                │
   ├─ chấm 4 ứng viên trên validation ◄─────────────────────────────┘
   │      └─ chọn ứng viên có macro-F1 validation cao nhất
   │
   └─ học lại cả 4 ứng viên (giữ nguyên tham số) trên 804 + 202 = 1.006 ảnh ─► lưu
```

Tổng cộng 320 lần huấn luyện thử + 4 lần học lại trên 804 ảnh + 4 lần học lại trên 1.006 ảnh.

### 4.4. Luồng dự đoán một ảnh mới (chưa viết code, dự kiến)

```
ảnh mới ─► đúng 7 bước ở 4.2 ─► vector 403 số ─► mô hình .joblib (Scaler → SVM) ─► số 0..4 ─► tên lớp
```

Mẫu code: [code-walkthrough.md mục 9.4](code-walkthrough.md#94-viết-phần-suy-luận-ảnh-mới-đang-trống).

### 4.5. Cấu trúc thư mục ứng với luồng

```
configs/default.yaml        ← mọi tham số: nhãn, tỷ lệ chia, lưới tham số, seed
src/coffee_leaf/
  data/                     ← giai đoạn 1: đọc CSV, chia train/test
  preprocessing/            ← giai đoạn 1: đọc ảnh, chỉnh màu, khoanh lá & vết bệnh
  features/                 ← giai đoạn 1: đo 403 con số
  models/                   ← giai đoạn 2: tạo pipeline, grid search, lưu/tải
  evaluation/               ← giai đoạn 2–3: chỉ số, độ quan trọng, biểu đồ kết quả
  analysis/                 ← giai đoạn 3: thống kê và biểu đồ EDA
  inference/                ← (trống) dự đoán ảnh mới
scripts/                    ← các lệnh chạy từng giai đoạn
notebooks/                  ← 01 EDA, 02 huấn luyện trên Colab
models/                     ← kết quả đã chạy (mô hình .joblib, CSV điểm số)
tests/                      ← kiểm thử
docs/                       ← tài liệu
```

Quy tắc: `src/` chứa **hàm** (không tự chạy), `scripts/` chứa **lệnh** gọi các hàm đó theo thứ tự.

---

## 5. Kết quả và cách đọc

| Mô hình | Macro-F1 train | Macro-F1 CV | Macro-F1 val | Macro-F1 test | Accuracy test |
| --- | ---: | ---: | ---: | ---: | ---: |
| **SVM none (được chọn)** | 0,983 | 0,808 | **0,838** | **0,807** | **0,851** |
| SVM balanced | 0,959 | 0,812 | 0,832 | 0,785 | 0,827 |
| Cây none | 0,828 | 0,685 | 0,744 | 0,736 | 0,783 |
| Cây balanced | 0,873 | 0,681 | 0,669 | 0,669 | 0,711 |

Train, CV, val tính trên bản học 804 ảnh; test tính trên bản học lại 1.006 ảnh (train + val, giữ nguyên tham số).

Đọc:
- **SVM tốt hơn cây rõ rệt** (~0,81 vs ~0,69 trên CV, 0,807 vs 0,736 trên test). Dữ liệu 403 chiều, nhiều cột tương quan → ranh giới mượt của SVM hợp hơn các phép chia từng cột của cây.
- **Hai bản SVM gần như ngang nhau**: CV nghiêng về balanced (+0,004), validation nghiêng về none (+0,006). Quy tắc chọn đã cố định từ trước: validation quyết định.
- **Test (0,807) thấp hơn val (0,838) một chút** → đúng như dự kiến, vì val đã được dùng để chọn; test không tham gia lựa chọn nào.
- **Train cao hơn val nhiều** (0,983 vs 0,838) → có quá khớp ở mức vừa phải; cây `balanced` có khoảng cách lớn nhất (0,203).
- **Lớp khó nhất: cercospora** (F1 test 0,56, đúng 19/34 ảnh), 9 ảnh bị nhầm thành rust. Nhiều ảnh cercospora cũng mang dấu hiệu rust (ảnh nhiều bệnh nhưng chỉ có một nhãn).
- **Màu là tín hiệu mạnh nhất**: trong cây quyết định, nhóm màu chiếm 76% độ quan trọng, hình dạng 0%.

## 6. Những gì chưa có và hạn chế

- **Chưa có:** dự đoán ảnh mới (`inference/predictor.py`) và giao diện Streamlit (`app/streamlit_app.py`) — hai tệp rỗng.
- Mỗi ảnh chỉ một nhãn dù có ảnh mang nhiều bệnh.
- Không có ID cây/lần chụp → không kiểm chứng được mô hình có tổng quát sang cây mới hay không.
- Vùng nghi bệnh dựa hoàn toàn vào màu, không có mặt nạ vẽ tay để đo độ đúng; ngay cả lá khỏe cũng thường có "vùng nghi bệnh".
- Ảnh trong BRACOL chụp trên nền sáng đồng đều; ảnh ngoài thực địa (nền lá khác, đất) có thể làm bước khoanh lá sai.

## 7. Lệnh chạy

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
python -m pip install -e .
# đặt dữ liệu vào data/raw/leaf/dataset.csv và data/raw/leaf/images/
python scripts/extract_features.py     # giai đoạn 1
python scripts/train.py                # giai đoạn 2 (hoặc notebook Colab)
python scripts/evaluate.py             # giai đoạn 3
python scripts/feature_importance.py
python scripts/run_eda.py
python -m pytest
```

Tất cả chạy từ thư mục gốc dự án.

---

## 8. Bài nói 1 phút

> Dự án phân loại ảnh lá cà phê thành 5 lớp: khỏe, sâu đục lá, gỉ sắt, đốm nâu và cercospora, dùng 1.342 ảnh của bộ BRACOL. Em đi theo hướng học máy cổ điển: thay vì cho mạng nơ-ron tự học, em xử lý ảnh để đo 403 đặc trưng có ý nghĩa. Đầu tiên thu nhỏ ảnh, cân bằng trắng và CLAHE để giảm ảnh hưởng ánh sáng; khoanh chiếc lá bằng ngưỡng màu HSV và chỉ số độ xanh; rồi dùng KMeans trên kênh màu Lab để khoanh vùng nghi bệnh. Từ đó đo màu, kết cấu LBP và GLCM, gradient và hình dạng, riêng cho vùng nghi bệnh và cho toàn lá. Với vector 403 chiều, em so sánh SVM và Decision Tree, có và không cân bằng trọng số lớp, dữ liệu chia train, validation, test là 804, 202 và 336 ảnh. Em chọn tham số bằng grid search 5-fold CV trên tập train theo macro-F1 vì dữ liệu lệch lớp, rồi chọn mô hình bằng tập validation và học lại mô hình đó trên cả train lẫn validation. SVM không cân bằng trọng số, C bằng 10, đạt macro-F1 validation 0,84; trên tập test giữ riêng đạt accuracy 0,85 và macro-F1 0,81. Lớp khó nhất là cercospora vì hay lẫn với gỉ sắt. Phân tích cây quyết định cho thấy đặc trưng màu đóng góp nhiều nhất.

---

## 9. Từ điển thuật ngữ

| Thuật ngữ | Nghĩa ngắn |
| --- | --- |
| Đặc trưng (feature) | một con số mô tả ảnh; mỗi ảnh có 403 đặc trưng |
| Mặt nạ (mask) | ảnh đen trắng cùng kích thước, `True` = pixel thuộc vùng cần xét |
| Train / test | dữ liệu để học / dữ liệu giữ riêng để chấm cuối cùng |
| Cross-validation (CV) | chia train thành 5 phần, lần lượt lấy 1 phần làm validation, 4 phần học |
| Validation | phần dữ liệu để chấm trong lúc chọn tham số (khác test) |
| Siêu tham số | tham số chọn trước khi học: `C`, `gamma` của SVM; `max_depth`, `min_samples_leaf` của cây |
| `C` (SVM) | mức phạt khi phân loại sai; lớn → bám dữ liệu hơn, dễ quá khớp |
| `gamma` (SVM RBF) | phạm vi ảnh hưởng của mỗi mẫu; lớn → ranh giới uốn éo |
| Quá khớp (overfitting) | học thuộc train, kém trên dữ liệu mới |
| Precision / Recall / F1 | đoán là X thì đúng bao nhiêu / X thật thì bắt được bao nhiêu / trung bình điều hòa của hai cái |
| Macro-F1 | trung bình F1 của 5 lớp, mỗi lớp nặng như nhau |
| Ma trận nhầm lẫn | bảng lớp thật × lớp đoán, đường chéo là đoán đúng |
| Pipeline | chuỗi bước gói làm một mô hình: `StandardScaler → SVC` |
| Độ quan trọng đặc trưng | cây quyết định dùng cột đó để chia nhiều và hiệu quả đến mức nào |
| `.npz` | tệp nén chứa nhiều mảng NumPy |
| `.joblib` | tệp lưu mô hình đã học |
