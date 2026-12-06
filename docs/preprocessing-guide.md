# Tiền xử lý từ A đến Z

Tài liệu cho người phụ trách phần tiền xử lý: hiểu từng bước làm gì, vì sao làm vậy, trên ảnh thật ra số nào, sai ở đâu và sửa thế nào. Bảng tham số chi tiết của phần tách vùng ở [segmentation-explained.md](segmentation-explained.md), tên và ý nghĩa từng cột trong 403 đặc trưng ở [feature-catalog.md](feature-catalog.md).

Các con số "đo thật" trong tài liệu lấy từ ảnh BRACOL `4.jpg` (healthy), `24.jpg` (leaf_miner), `103.jpg` (rust), `234.jpg` (brown_spot), `466.jpg` (cercospora).

---

## 0. Bức tranh tổng

**Đầu vào:** 1 tệp ảnh JPG 2048 × 1024 px và nhãn của nó.
**Đầu ra:** 1 hàng 403 số thực, không có NaN, nằm trong `features_train.npz` hoặc `features_test.npz`.

```
                 ┌─────────────── A. DỮ LIỆU (một lần cho cả bộ) ────────────────┐
dataset.csv ───► │ lọc mã 0–4 · gán tên lớp · tìm ảnh · bỏ dòng thiếu ảnh        │ loader.py
images/*.jpg     │ chia train/test 75/25, giữ tỷ lệ lớp, seed 42                 │ split.py
                 └───────────────────────────────┬───────────────────────────────┘
                                                 ▼ (lặp cho từng ảnh, song song)
                 ┌─────────────── B. XỬ LÝ ẢNH (mỗi ảnh độc lập) ────────────────┐
                 │ B1 đọc, xoay EXIF, thu nhỏ ≤256       → raw_rgb   128×256×3   │ image.py
                 │ B2 tìm điểm chói trên raw              → glare_mask           │ image.py
                 │ B3 cân bằng trắng + CLAHE              → processed_rgb        │ image.py
                 │ B4 khoanh lá trên raw                  → leaf_mask            │ segmentation.py
                 │ B5 khoanh vết bệnh trên processed      → lesion_mask          │ segmentation.py
                 └───────────────────────────────┬───────────────────────────────┘
                                                 ▼
                 ┌─────────────── C. TRÍCH ĐẶC TRƯNG ───────────────────────────┐
                 │ vùng vết bệnh 135 số (0 hết nếu vết < 1% lá)                  │ extractor.py
                 │ toàn lá 268 số                                                │ color/texture/
                 │ kiểm tra đủ 403 số hữu hạn                                    │ shape/gradient.py
                 └───────────────────────────────┬───────────────────────────────┘
                                                 ▼
                 features_train.npz (1.006 hàng) · features_test.npz (336 hàng)   extract_features.py
```

Hàm điều phối một ảnh: [`extract_features_from_path`](../src/coffee_leaf/features/extractor.py#L81), đúng 5 dòng, đọc nó trước:

```python
raw_rgb = load_resized_rgb(image_path, max_side)                       # B1
glare_mask = find_glare_mask(raw_rgb)                                  # B2
processed_rgb = preprocess_rgb(raw_rgb)                                # B3
leaf_mask = find_leaf_mask(raw_rgb)                                    # B4
lesion_mask = find_lesion_mask(processed_rgb, leaf_mask, glare_mask)   # B5
return extract_features(raw_rgb, processed_rgb, leaf_mask, lesion_mask, glare_mask)  # C
```

Có **hai phiên bản ảnh** chạy song song suốt pipeline. Đây là ý quan trọng nhất cần nhớ:

| Phiên bản | Là gì | Dùng cho |
| --- | --- | --- |
| `raw_rgb` | Ảnh đã xoay và thu nhỏ, **chưa chỉnh màu** | Tìm chói, khoanh lá, kết cấu LBP/GLCM toàn lá, gradient toàn lá |
| `processed_rgb` | `raw_rgb` sau cân bằng trắng và CLAHE | Khoanh vết bệnh, màu vết bệnh, kết cấu vết bệnh, màu toàn lá |

---

## 1. Kiến thức nền cần có

| Khái niệm | Hiểu ngắn gọn | Trong dự án |
| --- | --- | --- |
| Ảnh số | Mảng `numpy` cao × rộng × 3 kênh, kiểu `uint8` (0–255) | `raw_rgb.shape == (128, 256, 3)` |
| Mặt nạ (mask) | Mảng `bool` cao × rộng, `True` = pixel thuộc vùng | `leaf_mask`, `lesion_mask`, `glare_mask` |
| **RGB** | Đỏ, lục, lam. Trộn lẫn màu và độ sáng nên khó đặt ngưỡng | Ảnh đọc vào |
| **HSV** | H = sắc (góc 0–360°), S = độ bão hòa (0–1), V = độ sáng (0–1) | Khoanh lá, tìm chói: dễ nói "xanh lá, đậm màu, không quá tối" |
| **Lab** | L = độ sáng (0–100), a\* = lục (−) ↔ đỏ (+), b\* = lam (−) ↔ vàng (+). Khoảng cách trong Lab gần với cảm nhận mắt người | Khoanh vết bệnh (chỉ a\*, b\*), CLAHE (chỉ L), đặc trưng màu |
| Vùng liên thông | Nhóm pixel `True` chạm nhau. 4-liên thông = chung cạnh | Chọn vùng lá, đếm số vết bệnh |
| Hình thái học | Co (erode) làm vùng mỏng đi, nở (dilate) làm dày lên. Mở = co rồi nở (bỏ đốm lẻ), đóng = nở rồi co (lấp khe) | Dọn mặt nạ lá |
| Histogram chuẩn hóa | Đếm pixel theo khoảng giá trị rồi chia tổng, để ra tỷ lệ | Hầu hết đặc trưng màu và kết cấu |

Màu thật đo trên ảnh `4.jpg`, để có cảm giác về Lab:

| Vùng | L | a\* | b\* | Đọc là |
| --- | ---: | ---: | ---: | --- |
| Nền (ngoài lá) | 75 | 0,3 | 4,2 | Sáng, gần trung tính, hơi vàng: nền màu kem |
| Lá | 36 | −19,7 | 37,2 | Tối hơn, lục và vàng: xanh lá |

---

## 2. Phần A: chuẩn bị dữ liệu

### A1. Đọc bảng nhãn: [`build_image_table`](../src/coffee_leaf/data/loader.py#L48)

1. Đọc `data/raw/leaf/dataset.csv`: 1.747 dòng, cột `id, predominant_stress, miner, rust, phoma, cercospora, severity`.
2. Bỏ dòng có mã trong `ignored_codes: [5]` → còn 1.685 dòng.
3. Đổi mã thành tên lớp theo `label_by_code` (0 healthy, 1 leaf_miner, 2 rust, 3 brown_spot, 4 cercospora). Gặp mã lạ thì báo lỗi, không lặng lẽ bỏ qua.
4. Ghép đường dẫn `images/<id>.jpg`, bỏ dòng không có ảnh → **1.342 ảnh**.
5. Chỉ giữ 3 cột `id, label, image_path`. Các cờ bệnh phụ và `severity` không đi vào mô hình (chỉ EDA dùng).

### A2. Chia train/test: [`split_train_test`](../src/coffee_leaf/data/split.py#L4)

`train_test_split(test_size=0.25, stratify=label, random_state=42)` → 1.006 train, 336 test, tỷ lệ lớp giữ nguyên ở hai bên. Validation 202 ảnh được tách sau, trong `train.py`, từ 1.006 ảnh train.

**Vì sao chia trước khi trích đặc trưng?** Để mỗi ảnh được đánh dấu `is_train` ngay từ đầu, rồi ghi ra hai tệp riêng. Bước trích đặc trưng **không học gì từ dữ liệu** (mục 6), nên thứ tự chia trước hay sau không làm rò rỉ.

---

## 3. Phần B: xử lý một bức ảnh

### B1. Đọc, xoay, thu nhỏ: [`load_resized_rgb`](../src/coffee_leaf/preprocessing/image.py#L18)

```python
oriented_image = ImageOps.exif_transpose(image_file)            # xoay theo EXIF
rgb_image = oriented_image.convert("RGB")                       # bỏ kênh alpha / ảnh xám
rgb_image.thumbnail((256, 256), Image.Resampling.LANCZOS)       # cạnh dài ≤ 256, giữ tỷ lệ
```

- **EXIF:** điện thoại lưu ảnh "nằm ngang" kèm thẻ "hãy xoay 90°". Không xoay thì cùng một lá có thể vào mô hình theo hai hướng khác nhau.
- **`thumbnail`** giữ tỷ lệ khung và **không bao giờ phóng to**. 2048 × 1024 → **256 × 128**, tức 32.768 pixel thay vì 2,1 triệu (giảm 64 lần).
- **LANCZOS** là bộ lọc thu nhỏ chất lượng cao, chống răng cưa, giữ được các đốm nhỏ tốt hơn cách lấy mẫu thô.
- Tham số `image_max_size: 256` nằm trong `configs/default.yaml`.

**Vì sao 256?** Màu và kết cấu của vết bệnh vẫn còn thấy rõ ở độ phân giải này, trong khi KMeans, LBP, GLCM chạy nhanh hơn hàng chục lần. Cái giá: vết bệnh rất nhỏ (vài pixel ở ảnh gốc) có thể biến mất.

### B2. Tìm điểm chói: [`find_glare_mask`](../src/coffee_leaf/preprocessing/image.py#L27)

```python
bright_pixel_mask = value >= 0.98          # V ≥ 0,98: kênh sáng nhất ≥ 250/255
low_saturation_mask = saturation <= 0.10   # S ≤ 0,10: gần như trắng / xám
return bright_pixel_mask & low_saturation_mask
```

Mặt lá cà phê bóng, phản chiếu đèn thành **đốm trắng**. Trong Lab, đốm trắng có a\*, b\* gần 0, rất xa màu lá, nên nếu không loại ra thì KMeans sẽ coi chúng là "vết bệnh". Mặt nạ chói **không xóa pixel khỏi ảnh**, chỉ được trừ ra khỏi vùng xét vết bệnh (B5) và khỏi vùng đo đặc trưng vết bệnh (C1).

Đo thật: `4.jpg`, `24.jpg`, `103.jpg` có 0 pixel chói. `234.jpg` có 17. `466.jpg` có 115 (0,35% ảnh).

### B3. Chỉnh màu: [`preprocess_rgb`](../src/coffee_leaf/preprocessing/image.py#L56) = cân bằng trắng rồi CLAHE

**a) Cân bằng trắng gray-world:** [`balance_white`](../src/coffee_leaf/preprocessing/image.py#L35)

Giả định: *trung bình màu của cả ảnh phải là xám*. Kênh nào trung bình thấp thì nhân lên, cao thì nhân xuống:

```
hệ số kênh = (trung bình 3 kênh) / (trung bình kênh đó),  chặn trong [0,5; 2,0]
```

Đo thật trên `4.jpg`: trung bình R, G, B = 141,8 / 147,9 / 112,3 → hệ số **0,94 / 0,91 / 1,19**. Ảnh BRACOL ám vàng (thiếu lam), nên kênh lam được kéo lên khoảng 1,17–1,19 ở cả 5 ảnh mẫu. Chặn [0,5; 2] để ảnh có một màu áp đảo (ví dụ lá chiếm gần hết khung) không bị chỉnh quá tay.

Giả định gray-world dùng được với BRACOL vì nền sáng gần trung tính chiếm khoảng 60% ảnh. Hệ quả nhìn thấy được: nền kem của ảnh gốc bị đẩy sang **tím nhạt** sau khi chỉnh (xem hình ở mục 10), còn màu lá gần như giữ nguyên. Nếu ảnh chụp trên nền cỏ xanh, giả định này sẽ sai.

**b) CLAHE trên kênh L:** [`equalize_lightness`](../src/coffee_leaf/preprocessing/image.py#L47)

```python
lab_image = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)          # OpenCV: L, a, b đều 0–255
equalizer = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
lab_image[:, :, 0] = equalizer.apply(lab_image[:, :, 0])  # chỉ đụng vào L
```

- **CLAHE** = cân bằng histogram thích nghi, có giới hạn tương phản. Ảnh chia thành lưới 8 × 8 ô (mỗi ô 32 × 16 px), mỗi ô tự giãn độ sáng, rồi nội suy ở biên ô để không lộ đường kẻ.
- **`clipLimit=2.0`** chặn mức khuếch đại, tránh làm nổi nhiễu ở vùng phẳng.
- **Chỉ chỉnh L**, không đụng a\*, b\*, nên **sắc màu của vết bệnh không đổi**, chỉ rõ hơn ở chỗ tối hoặc bị bóng.

### B4. Khoanh chiếc lá: [`find_leaf_mask`](../src/coffee_leaf/preprocessing/segmentation.py#L100), chạy trên **raw_rgb**

Sáu bước nhỏ:

| # | Hàm | Làm gì | Vì sao |
| --- | --- | --- | --- |
| 1 | [`find_leaf_color_candidates`](../src/coffee_leaf/preprocessing/segmentation.py#L49) | Giữ pixel có H trong 8°–170°, S > 0,15, V > 0,06 | H 8°–170° phủ cam → vàng → lục → lục lam, nên **giữ cả phần lá vàng, cam, nâu nhạt do bệnh**. S > 0,15 loại nền trắng xám (S thấp). V > 0,06 loại bóng đen |
| 2 | [`calculate_excess_green`](../src/coffee_leaf/preprocessing/segmentation.py#L36) | ExG = 2g − r − b, với r, g, b là tỷ lệ của từng kênh trong tổng 3 kênh | Đo "độ xanh" không phụ thuộc độ sáng: lá sáng hay tối đều cho ExG tương tự |
| 3 | [`find_leaf_seed_mask`](../src/coffee_leaf/preprocessing/segmentation.py#L61) | Hạt giống = ExG > 0,04 và S > 0,15 | Pixel **chắc chắn là lá xanh**, dùng để bầu chọn vùng ở bước 5 |
| 4 | [`clean_leaf_candidates`](../src/coffee_leaf/preprocessing/segmentation.py#L69) | Mở rồi đóng với kernel 3 × 3 | Mở xóa đốm lẻ ngoài nền, đóng lấp khe nhỏ trong lá |
| 5 | [`select_leaf_region`](../src/coffee_leaf/preprocessing/segmentation.py#L78) | Gán nhãn vùng liên thông, **chọn vùng chứa nhiều hạt giống nhất**. Không có hạt giống thì lấy vùng lớn nhất | Ứng viên màu có thể gồm vết bẩn vàng trên nền hay mẩu lá khác. Vùng nhiều pixel xanh chắc chắn nhất là chiếc lá chính |
| 6 | `binary_fill_holes` + [`validate_leaf_area`](../src/coffee_leaf/preprocessing/segmentation.py#L94) | Lấp mọi lỗ bên trong vùng, rồi đòi tối thiểu 40 pixel | Vết bệnh **nâu sẫm, hoại tử** có thể trượt ngưỡng S/V/H và tạo thành lỗ. Lấp lỗ đưa chúng trở lại lá. Dưới 40 px thì báo lỗi |

Đo thật:

| Ảnh | Ứng viên màu | Hạt giống | Lá cuối |
| --- | ---: | ---: | ---: |
| healthy 4 | 40,7% | 38,7% | 40,6% |
| leaf_miner 24 | 34,7% | 31,3% | 34,6% |
| rust 103 | 34,5% | 34,4% | 34,5% |
| brown_spot 234 | 40,6% | 38,5% | 40,7% |
| cercospora 466 | 39,5% | 39,0% | 39,6% |

Lá chiếm khoảng 35–41% khung. Ứng viên gần bằng lá cuối, tức trên BRACOL nền sạch, bước chọn vùng ít khi phải loại gì. Nó là lớp bảo vệ cho ảnh có vật lạ.

**Vì sao khoanh lá trên `raw_rgb` mà không phải `processed_rgb`?** CLAHE kéo sáng vùng tối và cân bằng trắng dịch màu, có thể làm bóng đổ hay nền ngả màu lọt qua ngưỡng HSV. Ngưỡng được đặt cho màu gốc của ảnh, nên khoanh trên ảnh gốc ổn định hơn.

### B5. Khoanh vết bệnh: [`find_lesion_mask`](../src/coffee_leaf/preprocessing/segmentation.py#L150), chạy trên **processed_rgb**

```python
lesion_roi_mask = leaf_mask & ~glare_mask                    # chỉ xét lá, bỏ chói
roi_chroma_values = rgb2lab(processed_rgb)[roi][:, 1:]       # chỉ lấy a*, b* (bỏ L)
color_model = KMeans(n_clusters=3, n_init=10, random_state=42).fit(roi_chroma_values)
```

Ý tưởng: trên một chiếc lá, **màu phổ biến nhất là mô lá khỏe**. Vết bệnh là nhóm màu **khác xa nhất** so với màu đó.

1. Gom tất cả pixel lá thành **3 cụm màu** trong mặt phẳng a\*b\*. Thường là: mô xanh khỏe, vùng chuyển tiếp (ngả vàng, quầng quanh vết), và vết bệnh.
2. [`select_lesion_cluster`](../src/coffee_leaf/preprocessing/segmentation.py#L128): cụm **đông pixel nhất** làm mốc. Tính khoảng cách Euclid từ tâm từng cụm tới tâm mốc. Cụm **xa nhất** là vết bệnh, **nếu khoảng cách ≥ 8**. Dưới 8 thì coi như lá đồng màu, không có vết.
3. [`remove_tiny_lesions`](../src/coffee_leaf/preprocessing/segmentation.py#L143): xóa vùng vết dưới 3 pixel (nhiễu).

**Vì sao bỏ L?** Bóng râm, gân lá hay chỗ sáng hơn chỉ khác **độ sáng**. Dùng L thì KMeans sẽ tách "lá sáng" với "lá tối" thay vì "lá khỏe" với "vết bệnh". a\*b\* chỉ chứa **sắc màu**.

**Vì sao KMeans?** BRACOL **không có mặt nạ vết bệnh vẽ tay**, nên không thể học có giám sát để phân vùng. KMeans không cần nhãn và chạy riêng trên từng ảnh.

**Vì sao ngưỡng 8?** Trong Lab, chênh lệch khoảng 2–3 đơn vị là mức mắt người vừa nhận ra. 8 đơn vị là chênh lệch nhìn rõ, đủ chắc đó là một màu khác chứ không phải dao động tự nhiên.

Đo thật (tâm cụm a\*, b\*; số pixel; khoảng cách tới cụm đông nhất):

| Ảnh | Cụm mốc (lá khỏe) | Cụm vết bệnh | Cụm thứ ba | Vết / lá |
| --- | --- | --- | --- | ---: |
| healthy 4 | (−18,6; 37,5) 9.756 px | (5,7; −5,3) 857 px, cách **49,3** | (−15,2; 25,0) cách 13,0 | 5,4% |
| leaf_miner 24 | (−20,8; 37,1) 6.436 px | (4,9; −1,0) 1.338 px, cách **46,0** | (−14,2; 26,3) cách 12,6 | 10,6% |
| rust 103 | (−20,9; 40,9) 6.884 px | (−2,6; 6,4) 393 px, cách **39,1** | (−17,1; 31,4) cách 10,3 | 2,2% |
| brown_spot 234 | (−20,1; 37,6) 9.996 px | (5,9; 8,5) 1.187 px, cách **39,0** | (−12,5; 25,1) cách 14,6 | 8,0% |
| cercospora 466 | (−16,3; 38,0) 8.654 px | (−1,1; 7,1) 980 px, cách **34,4** | (−13,0; 28,4) cách 10,1 | 6,4% |

Đọc bảng:
- Mô lá khỏe luôn nằm quanh **a\* ≈ −20, b\* ≈ 38** (xanh lục vàng).
- Cụm vết bệnh luôn gần **a\* ≈ 0, b\* ≈ 0–8**: mất màu xanh, ngả nâu xám.
- **Cụm thứ ba** (chuyển tiếp, cách khoảng 10–15) **không được tính là vết bệnh**, vì code chỉ lấy một cụm xa nhất. Quầng vàng quanh vết gỉ sắt hay cercospora rơi vào cụm này.
- **Lá healthy vẫn có 5,4% "vết bệnh"**. Cụm (5,7; −5,3) gần trung tính. Hình ở mục 10 (ảnh cercospora 466) cho thấy nguyên nhân chính: **các vệt phản sáng trên mặt lá bóng** có màu gần xám, chưa đủ sáng để thành "chói" (V ≥ 0,98), nên lọt vào vùng xét và bị KMeans xếp vào cụm xa nhất. Viền lá lẫn nền cũng góp phần. Đốm bệnh thật vẫn được khoanh (các chấm tròn nhỏ), nhưng lẫn với vệt phản sáng. Đây là lý do EDA ghi "vùng **nghi** tổn thương". Mô hình vẫn học được phần nào, vì vệt phản sáng thường dài và mảnh, còn đốm bệnh tròn và đặc.

---

## 4. Phần C: trích 403 đặc trưng

Điều phối: [`extract_features`](../src/coffee_leaf/features/extractor.py#L71).

1. [`build_lesion_roi_mask`](../src/coffee_leaf/features/masks.py#L20): vùng đo vết bệnh = `lesion & leaf & ~glare`.
2. [`compute_lesion_features`](../src/coffee_leaf/features/extractor.py#L44): nếu vết < **1% diện tích lá**, trả **135 số 0** và bỏ qua phần đo vết bệnh. Lý do: vài chục pixel không đủ để histogram hay GLCM có nghĩa, đo ra chỉ là nhiễu. Trên 1.006 ảnh train có **37 ảnh** rơi vào trường hợp này (healthy 9, rust 19, leaf_miner 6, cercospora 2, brown_spot 1).
3. [`compute_leaf_features`](../src/coffee_leaf/features/extractor.py#L56): 268 số trên toàn lá, **gồm cả phần vết bệnh**.
4. [`validate_feature_vector`](../src/coffee_leaf/features/extractor.py#L64): đúng 403 số, tất cả hữu hạn. Sai là báo lỗi ngay, không để lỗi lan sang bước train.

### Vùng vết bệnh: 135 số

| Khối | Số | Ảnh đo | Cách tính | Nắm bắt điều gì |
| --- | ---: | --- | --- | --- |
| Histogram HSV | 48 | processed | Mỗi kênh H, S, V chia 16 khoảng, chuẩn hóa tổng 1 | Vết màu gì: nâu, vàng cam, xám |
| Histogram Lab | 48 | processed | Mỗi kênh L, a\*, b\* chia 16 khoảng | Như trên, trong không gian gần cảm nhận mắt |
| Trung bình + độ lệch chuẩn Lab | 6 | processed | mean, std của L, a\*, b\* | Màu trung bình và độ loang lổ. `lesion_lab_std_l` là **đặc trưng quan trọng nhất của cây** (0,218) |
| GLCM xám | 6 | processed | Mức xám gộp 16 mức, khoảng cách 1, trung bình 4 hướng | Vết mịn hay sần, đồng đều hay lốm đốm |
| LBP xám | 20 | processed | Bán kính 1 và 2, mỗi cái 10 mã | Hoa văn vi mô: chấm, cạnh, vùng phẳng |
| Hình dạng | 7 | mặt nạ | Xem bảng dưới | Vết to hay nhỏ, tròn hay dài, nằm ở mép hay giữa lá |

Bảy đặc trưng hình dạng ([shape.py](../src/coffee_leaf/features/shape.py#L28)):

| Tên | Ý nghĩa | rust 103 | brown_spot 234 | cercospora 466 |
| --- | --- | ---: | ---: | ---: |
| `region_count` | Số vết rời | 28 | 31 | 40 |
| `mean_area_ratio` | Diện tích trung bình một vết / diện tích lá | 0,001 | 0,003 | 0,002 |
| `max_area_ratio` | Vết to nhất / lá | 0,008 | 0,040 | 0,015 |
| `mean_eccentricity` | 0 = tròn, gần 1 = dài | 0,977 | 0,902 | 0,905 |
| `mean_solidity` | Diện tích / bao lồi: 1 = đặc, nhỏ = méo mó | 0,951 | 0,880 | 0,898 |
| `mean_border_distance` | Khoảng cách trung bình tới mép lá / √(diện tích lá) | 0,013 | 0,052 | 0,095 |
| `area_ratio` | Tổng diện tích vết / lá | 0,022 | 0,080 | 0,064 |

Ví dụ đọc: vết gỉ sắt ở ảnh này nhỏ li ti và nằm sát mép lá (0,013). Cercospora nằm vào sâu trong lá hơn (0,095).

### Toàn lá: 268 số

| Khối | Số | Ảnh đo | Cách tính | Nắm bắt điều gì |
| --- | ---: | --- | --- | --- |
| Histogram 2D a\*b\* | 100 | processed | Lưới 10 × 10 trên a\* ∈ [−50; 50], b\* ∈ [−30; 70], rồi lấy căn bậc hai | Phân bố màu của **cả lá**: bao nhiêu phần xanh, vàng, nâu. Nhóm này chiếm phần lớn độ quan trọng của cây |
| LBP Lab | 90 | **raw** | 3 kênh L, a\*, b\* × 3 bán kính (1, 2, 3) × 10 mã, lấy căn bậc hai | Kết cấu bề mặt lá ở 3 tỷ lệ |
| Gradient | 24 | **raw** | Độ lớn gradient của L, a\*, b\* trên lá đã co 3 × 3 (bỏ viền), histogram 8 khoảng, lấy căn bậc hai | Lá nhiều cạnh, chuyển màu gắt (vết đốm) hay mượt (lá khỏe) |
| GLCM Lab | 54 | **raw** | 3 kênh × 3 khoảng cách (1, 2, 4) × 6 thuộc tính, trung bình 4 hướng | Kết cấu thô hay mịn ở các tỷ lệ khác nhau |

Tổng theo nhóm: **màu 202, kết cấu 170, gradient 24, hình dạng 7**. Tổng theo vùng: **vết bệnh 135, toàn lá 268**.

### Các kỹ thuật nhỏ đáng giải thích

- **Chuẩn hóa histogram về tổng 1:** lá to hay nhỏ, vết nhiều hay ít thì histogram vẫn so sánh được. Đặc trưng thành "tỷ lệ phần trăm pixel" thay vì "số pixel".
- **Căn bậc hai histogram (Hellinger):** kéo các ô nhỏ lên, ép các ô lớn xuống, để vài ô chiếm đa số không lấn át. Khoảng cách Euclid trên căn bậc hai histogram xấp xỉ khoảng cách Hellinger giữa hai phân bố, hợp với SVM RBF vốn dùng khoảng cách Euclid.
- **LBP "uniform" với 8 điểm lân cận:** mỗi pixel được mã hóa theo kiểu so sánh sáng tối với 8 điểm quanh nó. Có 9 mẫu "đều" (cạnh, góc, điểm, vùng phẳng) cộng 1 nhóm "không đều" → **10 mã**. Chỉ đếm pixel mà cả vòng lân cận nằm trong mặt nạ ([`shrink_mask`](../src/coffee_leaf/features/masks.py#L29)), để nền không xen vào.
- **GLCM chỉ trên cặp pixel cùng nằm trong mặt nạ:** [`list_valid_pairs`](../src/coffee_leaf/features/texture.py#L66) tự lọc cặp, rồi đưa cho `graycomatrix` dưới dạng ảnh 2 cột. Thư viện mặc định tính cả nền, cách này thì không. Trung bình 4 hướng (0°, 45°, 90°, 135°) để lá xoay hướng nào cũng cho kết quả gần nhau. Vùng đồng màu tuyệt đối làm `correlation` ra NaN, code thay bằng 1.
- **Co mặt nạ trước khi đo gradient:** viền lá chạm nền trắng tạo gradient rất lớn, không liên quan đến bệnh. Co mặt nạ 3 × 3 để loại viền.

**Vì sao kết cấu và gradient toàn lá đo trên `raw_rgb`?** CLAHE giãn tương phản **khác nhau ở từng ô** của lưới 8 × 8, nên cùng một kiểu bề mặt lá có thể cho kết cấu khác nhau chỉ vì nằm ở ô khác. Đo trên ảnh chưa chỉnh giữ kết cấu đúng như thật. Ngược lại, **màu** đo trên `processed_rgb` vì cần loại ám màu do ánh sáng. Riêng kết cấu vết bệnh lại đo trên `processed_rgb` (ảnh xám). Đây là điểm không hoàn toàn nhất quán trong thiết kế; câu trả lời thật thà là vết bệnh nhỏ và tối nên cần CLAHE làm rõ chi tiết trước khi đo.

---

## 5. Chạy hàng loạt: [scripts/extract_features.py](../scripts/extract_features.py)

1. [`load_samples`](../scripts/extract_features.py#L26): dựng bảng ảnh (A1), chia train/test (A2), gắn cờ `is_train`.
2. [`compute_all_features`](../scripts/extract_features.py#L65): chạy song song bằng `joblib` (số tiến trình = số CPU − 1), mỗi tiến trình giới hạn 1 luồng cho numpy/OpenCV để không tranh CPU. In tiến độ mỗi 100 ảnh.
3. [`compute_feature_row`](../scripts/extract_features.py#L41): bọc từng ảnh trong `try`. Ảnh lỗi không làm dừng giữa chừng, mà được ghi lại.
4. Nếu có **bất kỳ** ảnh lỗi: in danh sách và **không ghi tệp nào**. Lý do: thiếu ảnh âm thầm sẽ làm lệch tập train/test mà không ai biết.
5. [`build_feature_archive`](../scripts/extract_features.py#L97): kiểm tra ma trận đúng (số ảnh × 403), hữu hạn, rồi thêm `feature_names`, `feature_groups`, `feature_regions`, `label_ids`, `label_names`, `image_ids`.
6. [`write_feature_archives`](../scripts/extract_features.py#L132): ghi vào thư mục tạm rồi mới thay tệp thật, nên nếu bị ngắt giữa chừng thì không để lại tệp hỏng.

---

## 6. Những câu "vì sao" quan trọng

**Có rò rỉ dữ liệu không?** Không. Mọi phép tính trong phần B và C chỉ dùng **chính ảnh đó**: cân bằng trắng dùng trung bình của ảnh đó, CLAHE theo từng ô của ảnh đó, KMeans chạy riêng trên từng ảnh. Không có thông số nào học từ nhiều ảnh. Bước duy nhất học thống kê cả tập là `StandardScaler`, và nó nằm trong pipeline của mô hình, chỉ học trên phần train của từng fold.

**Tham số (256, 0,98, 8°–170°, k = 3, 8, 1%...) chọn thế nào?** Đặt bằng tay theo kiến thức xử lý ảnh và kiểm tra bằng mắt trên ảnh train (hình phủ mặt nạ ở EDA câu 5). Chúng **không được tối ưu theo điểm validation hay test**. Đó là điểm mạnh về độ khách quan, nhưng cũng có nghĩa là chưa chắc đã tối ưu.

**Vì sao không đưa thẳng ảnh vào SVM?** Ảnh 256 × 128 × 3 có khoảng 98.000 giá trị, trong khi chỉ có 804 ảnh train. Mô hình sẽ học thuộc lòng. 403 đặc trưng được thiết kế theo dấu hiệu mà chuyên gia nhìn: **màu, kết cấu, hình dạng vết**.

**Vì sao đặc trưng thủ công thay vì CNN?** Giải thích được (biết màu chiếm 76% độ quan trọng), chạy trên CPU trong vài phút, phù hợp với số ảnh ít. Đổi lại độ chính xác thấp hơn CNN.

**Lá khỏe sao vẫn có "vết bệnh"?** KMeans luôn tìm ra 3 cụm. Nếu cụm xa nhất cách ≥ 8 thì nó thành "vết", kể cả khi đó là viền hay gân. Mô hình vẫn phân biệt được vì vùng đó ở lá khỏe có màu, kích thước và vị trí khác vết bệnh thật.

---

## 7. Điểm yếu và hướng cải thiện

| Điểm yếu | Hậu quả | Hướng cải thiện |
| --- | --- | --- |
| **Vệt phản sáng** trên lá bóng bị khoanh thành vết | Vùng "vết bệnh" lẫn vệt sáng, nhất là ở lá khỏe | Hạ ngưỡng chói, hoặc loại pixel có L rất cao và a\*b\* gần 0 trước khi chạy KMeans |
| Chỉ lấy **một** cụm xa nhất làm vết | Quầng vàng quanh vết gỉ sắt hay cercospora bị bỏ qua | Lấy cả cụm chuyển tiếp nếu đủ xa, hoặc đo riêng làm khối "quầng" |
| Ngưỡng cố định | Ảnh chụp ngoài đồng, nền cỏ, ánh sáng gắt có thể khoanh sai | Thử nghiệm và tinh chỉnh ngưỡng trên ảnh nguồn khác |
| Không có mặt nạ gán tay | Không đo được độ chính xác phân vùng, chỉ kiểm tra bằng mắt | Vẽ tay mặt nạ cho vài chục ảnh để đo IoU |
| Vết < 1% lá → 135 số 0 | Lá bệnh nhẹ mất toàn bộ tín hiệu vết bệnh | Hạ ngưỡng hoặc thêm cờ "có vết hay không" |
| Thu nhỏ còn 256 px | Vết rất nhỏ biến mất | Thử 384 hoặc 512 (chậm hơn) |
| Lấp lỗ chỉ lấp lỗ kín | Vết ở mép lá (hở ra nền) có thể bị cắt khỏi mặt nạ lá | Mở rộng ngưỡng màu cho nâu sẫm |
| Gray-world giả định nền xám | Ảnh không có nền trắng sẽ bị chỉnh màu sai | Cân bằng trắng dựa trên vùng nền đã khoanh |

---

## 8. Câu hỏi vấn đáp thường gặp

| Câu hỏi | Trả lời gọn |
| --- | --- |
| Tiền xử lý gồm những bước nào? | Đọc, xoay EXIF, thu nhỏ 256 → tìm chói → cân bằng trắng + CLAHE → khoanh lá bằng HSV + ExG → khoanh vết bằng KMeans trên a\*b\* → đo 403 đặc trưng |
| Vì sao cần cân bằng trắng? | Ảnh chụp dưới ánh sáng khác nhau bị ám màu. BRACOL ám vàng, kênh lam được kéo lên khoảng 1,18 lần. Không chỉnh thì mô hình học nhầm màu ánh sáng thay vì màu bệnh |
| CLAHE khác cân bằng histogram thường thế nào? | Làm theo từng ô (8 × 8) thay vì cả ảnh, và giới hạn mức khuếch đại (`clipLimit` 2) để không làm nổi nhiễu |
| Vì sao CLAHE chỉ trên L? | Để chỉ đổi độ sáng, giữ nguyên sắc màu a\*b\* là thứ dùng để nhận diện bệnh |
| Vì sao dùng HSV để khoanh lá? | H tách riêng "màu gì", S tách "đậm hay nhạt". Nền trắng có S thấp, lá có S cao, nên một ngưỡng S là tách được |
| ExG để làm gì khi đã có HSV? | HSV chọn ra ứng viên (gồm cả phần vàng nâu). ExG chọn hạt giống chắc chắn là lá xanh, dùng để quyết định vùng nào là chiếc lá chính |
| Vì sao phải lấp lỗ? | Vết hoại tử nâu sẫm có thể không qua ngưỡng màu, thành lỗ trong mặt nạ. Lấp lỗ đưa chúng trở lại lá để còn đo vết bệnh |
| Vì sao KMeans k = 3? | Lá bệnh thường có 3 nhóm màu: mô khỏe, vùng chuyển tiếp, vết bệnh. k = 2 dễ gộp vùng chuyển tiếp vào vết, k lớn hơn dễ chia nhỏ mô khỏe |
| KMeans có `random_state`, vậy có ngẫu nhiên không? | KMeans khởi tạo ngẫu nhiên. Cố định seed 42 và chạy 10 lần lấy kết quả tốt nhất, nên chạy lại luôn ra cùng mặt nạ |
| Có rò rỉ dữ liệu từ test không? | Không. Mọi bước chỉ dùng chính ảnh đó, không học gì từ ảnh khác |
| Làm sao biết khoanh đúng? | Kiểm tra bằng mắt trên hình phủ mặt nạ (EDA câu 5). Chưa đo định lượng được vì không có mặt nạ gán tay. Đây là hạn chế |
| Vết bệnh nhỏ hơn 1% thì sao? | 135 số vết bệnh bằng 0, vẫn còn 268 số toàn lá. Có 37/1.006 ảnh train như vậy |
| Đặc trưng nào quan trọng nhất? | Theo cây quyết định: nhóm màu 76%, đứng đầu là `lesion_lab_std_l` (độ loang lổ độ sáng của vết) và histogram a\*b\* toàn lá |
| Vì sao lấy căn bậc hai histogram? | Để vài ô chiếm đa số không lấn át, và khoảng cách Euclid trên đó gần với khoảng cách giữa hai phân bố (Hellinger) |
| Ảnh không phải lá cà phê thì sao? | Không có vùng nào màu vàng–lục đủ đậm → mặt nạ lá < 40 px → báo lỗi. Có vùng như vậy (lá cây khác, vật màu xanh) → vẫn đi qua và bị phân vào 1 trong 5 lớp |

---

## 9. Sửa đổi thường gặp

**Mọi thay đổi ở phần B, C đều bắt buộc chạy lại `extract_features.py`, rồi train lại.** Tệp `.npz` cũ không tự cập nhật.

| Muốn | Sửa ở đâu | Cần chú ý |
| --- | --- | --- |
| Đổi độ phân giải | `image_max_size` trong `configs/default.yaml` | Không đổi số đặc trưng, chỉ chậm hoặc nhanh hơn |
| Đổi ngưỡng chói, CLAHE | Hằng số đầu [image.py](../src/coffee_leaf/preprocessing/image.py#L7) | Chạy `pytest tests/` để kiểm tra |
| Đổi ngưỡng khoanh lá, k, khoảng cách 8 | Hằng số đầu [segmentation.py](../src/coffee_leaf/preprocessing/segmentation.py#L15) | Xem lại hình phủ mặt nạ trên vài ảnh mỗi lớp |
| Đổi ngưỡng 1% | `LESION_MIN_AREA_RATIO` trong [extractor.py](../src/coffee_leaf/features/extractor.py#L20) | Không đổi số đặc trưng |
| Thêm hoặc bớt đặc trưng | Hàm `compute_*` và `list_*_names` tương ứng, `LESION_FEATURE_COUNT` và `EXPECTED_FEATURE_COUNT` ở extractor.py, `EXPECTED_FEATURE_COUNT` ở `train.py`, `evaluate.py`, `feature_importance.py` | Tên mới phải theo dạng `<vùng>_<nhóm>_<chi tiết>` để [feature_names.py](../src/coffee_leaf/features/feature_names.py) xếp đúng nhóm. Xem [change-playbook.md](change-playbook.md) |

---

## 10. Tự xem các bước trên một ảnh

Chạy từ thư mục gốc dự án, bằng `.venv`. Đoạn này lưu một hình 6 ô: ảnh gốc, ảnh đã chỉnh màu, ứng viên màu, mặt nạ lá, vết bệnh, chói.

```python
import sys; sys.path.insert(0, "src")
import matplotlib.pyplot as plt
from skimage.color import rgb2hsv
from coffee_leaf.preprocessing.image import load_resized_rgb, find_glare_mask, preprocess_rgb
from coffee_leaf.preprocessing import segmentation as seg

path = "data/raw/leaf/images/466.jpg"          # đổi id để xem ảnh khác
raw = load_resized_rgb(path, 256)
glare = find_glare_mask(raw)
processed = preprocess_rgb(raw)
candidates = seg.find_leaf_color_candidates(rgb2hsv(raw))
leaf = seg.find_leaf_mask(raw)
lesion = seg.find_lesion_mask(processed, leaf, glare)

panels = [("raw_rgb", raw), ("processed_rgb", processed), ("ứng viên màu", candidates),
          ("leaf_mask", leaf), ("lesion_mask", lesion), ("glare_mask", glare)]
figure, axes = plt.subplots(2, 3, figsize=(12, 5))
for axis, (title, image) in zip(axes.ravel(), panels):
    axis.imshow(image, cmap=None if image.ndim == 3 else "gray")
    axis.set_title(title)
    axis.axis("off")
figure.tight_layout()
figure.savefig("pipeline_466.png", dpi=150)
```

Kết quả với ảnh 466 (cercospora): ứng viên màu và `leaf_mask` khớp đúng chiếc lá, chỗ rách ở mép dưới không bị lấp vì hở ra nền. `lesion_mask` bắt được các đốm nâu tròn nhưng cũng bắt nhiều vệt phản sáng dài trên mặt lá. `glare_mask` chỉ có vài điểm ở mép lá và chỗ rách.

Notebook EDA (câu 5) vẽ sẵn ảnh phủ mặt nạ cho 2 ảnh mỗi lớp: lá tô xanh, vết bệnh tô cam. Hình này nên đưa vào slide phần tiền xử lý.
