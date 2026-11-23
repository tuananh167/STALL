# Báo cáo Khoa học — Nhánh 1: Phân tích Lỗi Báo nhầm Video Thật thành AI (`Real → AI` False Positives) trên Thuật toán STALL (CVPR 2026)

> [!IMPORTANT]
> **Tính tái lập & Toàn vẹn dữ liệu:** Toàn bộ **453 clip thật** trong nghiên cứu này đã được kiểm duyệt trực quan từng khung hình qua *contact sheets*, tách embedding bằng đúng mã nguồn gốc không chỉnh sửa của **STALL** (`dinov3_vitl16`, trọng số `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`, `float32` thuần không autocast/không TF32, 8 FPS, cửa sổ 2 giây `seed=42`, hiệu chuẩn VATEX đóng băng `stall_params_vatex_dino_v3.npz`) và đã được lưu trữ tái lập tại HuggingFace Dataset: **[`Nqhieu517/stall-spatial-optical-embeddings`](https://huggingface.co/datasets/Nqhieu517/stall-spatial-optical-embeddings)**. Toàn bộ đường cơ sở AI gồm **3.400 video AI thế hệ mới** (`1.700` Sora + `1.700` VEO3) và **1.698 video thật đối chiếu MSVD** từ **ComGenVid** (`OmerXYZ/comgenvid`, sai số tái lập `max_abs_diff = 0.00e+00`).

---

## 1. Tóm tắt Phát hiện Cốt lõi (Executive Summary)

1. **Sụp đổ nghiêm trọng và có hệ thống trên cả 3 miền quang học phi-VATEX (`N = 295`):**
   - Trong khi nhóm đối chứng đời thường **`Doi_Chung_UCF101` (`N = 119`)** đạt **ROC AUC = `0.9386`** (tỷ lệ báo nhầm Real FPR chỉ **`4.2%`** tại ngưỡng tối ưu Youden `< 0.0903`), hiệu năng của STALL sụp đổ liên tiếp theo mức độ khác biệt quang học:
     - **Quang học dưới nước (`Quang_Hoc_Duoi_Nuoc`, `N = 128`):** Real FPR tăng gấp **11,3 lần** lên **`47.7%`** (`75.8%` tại ngưỡng ComGenVid `< 0.1638`), **AUC giảm còn `0.7456`**, riêng **nhánh Spatial đảo ngược hoàn toàn (`AUC = 0.4359 < 0.50`)**.
     - **Phản chiếu mặt nước (`Phan_Chieu_Mat_Nuoc`, `N = 45`, pre-2022):** Real FPR đạt **`84.4%`** (`93.3%` tại `< 0.1638`), **AUC = `0.5385` [95% CI: `0.465–0.605`]** — **không khác gì tung đồng xu ngẫu nhiên**, nhánh Temporal đảo ngược (`AUC = 0.4355`).
     - **Nội soi lâm sàng (`Quang_Hoc_Noi_Soi`, `N = 122`, EndoSCOP-V):** **`122/122` clip thật (`100.0%`) bị kết luận nhầm là AI** ở cả hai ngưỡng (`94.3%` thậm chí rơi dưới ngưỡng nghiêm ngặt `< 0.05`). **AUC = `0.3059` [95% CI: `0.275–0.335`]** — **đảo ngược toàn diện cả hai nhánh** (`Spatial = 0.3279`, `Temporal = 0.3648`): STALL chấm video nội soi thật giống AI *hơn cả* video do Sora và VEO3 tạo ra.
   - Gộp cả 3 miền quang học (`Pooled_3_Optical`, `N = 295`), **Real FPR đạt `74.9%` (`88.5%` ở ngưỡng CGV)** và **AUC tụt về `0.5322`** (`p = 9.15 × 10⁻⁸²`, Cliff's `δ = -0.698` so với MSVD; `p = 5.80 × 10⁻⁴⁵`, `δ = -0.883` so với UCF101).
2. **Điều kiện biên có giá trị phản chứng — `Mua_Roi` (`N = 39`, pre-2022):**
   - Trái với dự đoán ban đầu rằng mọi cảnh nghệ thuật trình diễn đều làm sập STALL, nhóm **`Mua_Roi`** đạt **AUC = `0.9002`** và **không có khác biệt thống kê với tập thật chuẩn MSVD** (`MWU p = 0.346`, `δ = +0.088`). Chỉ `7/39` clip (`17.9%`) bị lỗi — tập trung vào các sân khấu tối/ánh sáng tím hoặc góc rộng rối nước có đuôi `PC 769–1024` tăng vọt (`2.06` vs `1.16`, `p = 3.90 × 10⁻⁶`). Phát hiện này củng cố ranh giới nguyên nhân: **sự lạ mặt về ngữ nghĩa (con rối) KHÔNG đủ làm sập STALL; sự dịch chuyển vật lý quang học ở dải vi kết cấu mới là tác nhân quyết định.**
3. **Cơ chế toán học hộp trắng — Nghịch lý Thống trị Đuôi (`Tail-Dominance Paradox`):**
   - Trên toàn bộ `453` clip thật, năng lượng ở **25% chiều trị riêng nhỏ nhất (`PC 769–1024`)** chi phối điểm STALL theo quan hệ gần-tất-định: **`Spearman ρ = -0.9744` (`p = 2.66 × 10⁻²⁹⁴`)** cho nhánh Spatial và **`ρ = -0.9443` (`p = 9.60 × 10⁻²²⁰`)** cho nhánh Temporal.
   - Đáng chú ý, trên `Pooled_3_Optical`, **không một dải PCA nào trong cả 6 dải của không gian whitening VATEX đạt `AUC > 0.504`**, chứng minh lỗ hổng không thể vá chỉ bằng cách đổi trọng số các dải PCA trên ma trận VATEX cố định.
4. **Bác bỏ hoàn toàn giả thiết nhiễu độ phân giải & ánh sáng (Confound Controls):**
   - Khi cố định cùng **độ phân giải HD (`≥ 720p`)**, Real FPR vẫn nhảy vọt từ **`16.0%`** (`Mua_Roi`, `n=25`) → **`60.4%`** (`Duoi_Nuoc`, `n=91`) → **`85.3%`** (`Phan_Chieu`, `n=34`) → **`100.0%`** (`Noi_Soi`, `n=122`).
   - Khi cố định cùng **độ sáng đủ sáng (`mean_luma ≥ 90`)**, nhóm `Phan_Chieu_Mat_Nuoc` (`luma trung vị = 127.7`, **sáng hơn cả UCF101 `116.5`**) vẫn có **FPR = `83.9%`** (so với `4.7%` của UCF101), và `Noi_Soi` (`luma = 99.8`) vẫn **FPR = `100.0%`**. Kiểm định hồi quy lồng nhau (Nested OLS F-test) xác nhận hiệu ứng miền quang học độc lập rất mạnh sau khi đã loại bỏ đồng thời `log(pixels)`, `mean_luma`, `fps`, `frame_spread`: **`ΔR² = +0.1449`, `F = 37.08`, `p < 10⁻¹⁶`**.

---

## 2. Thiết kế Thí nghiệm & Quy chuẩn Kiểm định

### 2.1. Tập dữ liệu và Giao thức trích xuất
- **Khung đánh giá:** Sử dụng nguyên bản `STALL` (CVPR 2026, `arXiv:2603.15026`, mã nguồn [src/stall.py](src/stall.py) và [src/whitening_transform.py](src/whitening_transform.py)) với tham số hiệu chuẩn VATEX gốc (`33.976` video thật làm nền phân vị).
- **Đối chuẩn AI thế hệ mới:** `3.400` video AI đã gắn nhãn trong tập **ComGenVid** (`1.700` Sora + `1.700` VEO3), tách chính xác theo `2_sec_idxs` gốc. Các ngưỡng vận hành được xác định *chỉ* trên ComGenVid chuẩn (`MSVD` vs `Sora+VEO3`), hoàn toàn không nhìn thấy dữ liệu 453 clip kiểm thử:
  - **Ngưỡng Youden tối ưu (ComGenVid):** `τ_Youden = 0.0903` (tối đa hóa `TPR − FPR` trên ComGenVid).
  - **Ngưỡng cân bằng ComGenVid:** `τ_CGV = 0.1638` (ngưỡng cân bằng FPR/FNR trên ComGenVid).
  - **Ngưỡng đuôi nghiêm ngặt:** `τ_Strict = 0.0500` (5% đáy phân phối VATEX).
- **Phương pháp thống kê:** Khoảng tin cậy 95% cho FPR tính theo **Wilson score interval**; khoảng tin cậy 95% cho ROC AUC tính bằng **stratified bootstrap (`B = 2.000`, `seed = 42`)**; so sánh cặp điểm số bằng kiểm định phi tham số **Mann–Whitney U (2 phía)** kèm kích thước hiệu ứng **Cliff's `δ`** và **Fisher's exact test (Odds Ratio)** cho tỷ lệ báo nhầm.

### 2.2. Kiểm duyệt làm sạch dữ liệu (Data Hygiene & Provenance Audit)
Mọi tập video đều trải qua 2 vòng lọc: (1) kiểm tra kỹ thuật độ dài `≥ 2s` / FPS `≥ 8` và (2) kiểm duyệt thị giác 100% khung hình giữa qua *contact sheets* để loại bỏ triệt để CGI, đồ họa game, watermark stock, slow-motion và clip lệch chủ đề. Toàn bộ danh sách loại bỏ được lưu minh bạch trong `excluded_clips.json` của từng thư mục trên HuggingFace:

| Thư mục trong Bundle | Nguồn gốc | Số clip giữ lại (`N`) | Số clip bị loại & Lý do minh bạch |
| :--- | :--- | :---: | :--- |
| `Doi_Chung_UCF101` | `bitmind/UCF101-Videos` (2012, đối chứng hành động) | **119** | `1` clip ngắn hơn 2s (`v_BasketballDunk_g07_c05.avi`, `1.48s`). |
| `Mua_Roi` | YouTube `upload_date < 2022-01-01` (sân khấu múa rối thật) | **39** | Loại toàn bộ clip hòa nhạc rock/phỏng vấn trước khi chạy + loại `2` clip phóng sự AP đẽo gỗ hậu trường sau kiểm duyệt *contact sheet*. |
| `Quang_Hoc_Duoi_Nuoc` | `Voxel51/WebUOT-238-Test` (`≤ 10 MB`) | **128** | `1` clip ngắn (`1.96s`) + **`6` clip CGI/game bị phát hiện và xóa sạch** (`000071`, `000072` tàu ngầm 3D; `000073`, `000121` game *Subnautica* có HUD; `000094` Kraken CGI; `000148` giao diện màn hình camera). |
| `Phan_Chieu_Mat_Nuoc` | YouTube `upload_date < 2022-01-01` (phản chiếu mặt nước tự nhiên) | **45** | Loại toàn bộ clip watermark stock (`videohive`/`shutterstock`/`pond5`) trước khi chạy + loại `7` clip ở vòng audit cuối (`2` slow-motion/240fps, `2` lệch chủ đề không có mặt nước, `1` tối đen, `1` trùng lặp `bridge_night`, `1` ảnh bìa game *Risk of Rain 2*). |
| `Quang_Hoc_Noi_Soi` | `Abhi25t/EndoSCOP-V` (`≤ 30 MB`, nội soi tiêu hóa lâm sàng) | **122** | `5` clip ngắn hơn 2s (`1.00s–1.96s`). |
| **Tổng cộng** | **5 miền (1 đối chứng + 1 điều kiện biên + 3 miền quang học)** | **453** | **100% clip thật đã xác minh thị giác (`29.85 MiB` `.npz`)** |

---

## 3. Kết quả Thống kê Chính & Đánh giá Phân loại

### 3.1. Bảng kết quả tổng hợp (vs. 3.400 video Sora + VEO3)

| Tập dữ liệu (Tất cả là Video Thật) | `N` | `final` Trung vị `[IQR]` | `spat` / `temp` Trung vị | Real FPR `< 0.0903` `[95% Wilson CI]` | Real FPR `< 0.1638` `[95% Wilson CI]` | ROC AUC tổng `[95% Bootstrap CI]` | Spatial / Temporal AUC | So với MSVD (`MWU p`, `Cliff's δ`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Doi_Chung_UCF101`** *(Đối chứng)* | 119 | `0.402` `[0.216–0.584]` | `0.272` / `0.454` | **`4.2%`** `[1.8–9.5%]` | `19.3%` `[13.2–27.3%]` | **`0.9386`** `[0.920–0.955]` | `0.937` / `0.906` | `4.92e-8`, `+0.299` |
| **`Mua_Roi`** *(Điều kiện biên)* | 39 | `0.300` `[0.136–0.434]` | `0.174` / `0.365` | `17.9%` `[9.0–32.7%]` | `28.2%` `[16.5–43.8%]` | **`0.9002`** `[0.858–0.936]` | `0.908` / `0.872` | `0.346 (NS)`, `+0.088` |
| *`Ref_ComGenVid_MSVD`* *(Chuẩn paper)* | 1,698 | `0.240` `[0.109–0.440]` | `0.184` / `0.264` | `21.3%` `[19.4–23.3%]` | `35.5%` `[33.3–37.8%]` | `0.8525` `[0.842–0.863]` | `0.840` / `0.820` | *(Chuẩn tham chiếu)* |
| **`Quang_Hoc_Duoi_Nuoc`** *(WebUOT)* | 128 | `0.098` `[0.058–0.161]` | **`0.008`** / `0.173` | **`47.7%`** `[39.2–56.3%]` | **`75.8%`** `[67.7–82.4%]` | **`0.7456`** `[0.713–0.778]` | **`0.436`** / `0.782` | `2.90e-19`, `-0.475` |
| **`Phan_Chieu_Mat_Nuoc`** *(Pre-2022)* | 45 | `0.040` `[0.021–0.082]` | `0.033` / **`0.026`** | **`84.4%`** `[71.2–92.3%]` | **`93.3%`** `[82.1–97.7%]` | **`0.5385`** `[0.465–0.605]` | `0.649` / **`0.435`** | `7.45e-17`, `-0.727` |
| **`Quang_Hoc_Noi_Soi`** *(EndoSCOP-V)* | 122 | **`0.014`** `[0.009–0.020]` | **`0.005`** / **`0.021`** | **`100.0%`** `[96.9–100%]` | **`100.0%`** `[96.9–100%]` | **`0.3059`** `[0.275–0.335]` | **`0.328`** / **`0.365`** | `7.78e-65`, `-0.920` |
| **`Pooled_3_Optical`** *(Gộp 3 miền)* | **295** | **`0.034`** `[0.014–0.090]` | **`0.007`** / `0.043` | **`74.9%`** `[69.7–79.5%]` | **`88.5%`** `[84.3–91.6%]` | **`0.5322`** `[0.499–0.565]` | **`0.424`** / `0.557` | **`9.15e-82`, `-0.698`** |

*Ghi chú tách riêng theo bộ sinh AI:* Kết quả sụp đổ nhất quán với cả hai mô hình AI hàng đầu — trên `Pooled_3_Optical`, ROC AUC vs. **Sora** là **`0.5088`** (`[0.475, 0.542]`) và vs. **VEO3** là **`0.5555`** (`[0.522, 0.589]`); trên `Quang_Hoc_Noi_Soi`, AUC vs. **Sora** là **`0.2826`** và vs. **VEO3** là **`0.3292`**. So với đối chứng `UCF101`, tỷ số chênh (Odds Ratio) báo nhầm tại ngưỡng Youden lần lượt là **`20.8×`** (`Duoi_Nuoc`, `Fisher p = 4.03e-16`), **`123.8×`** (`Phan_Chieu`, `p = 1.24e-24`), **`∞`** (`Noi_Soi`, `p = 1.43e-63`) và **`68.1×`** (`Pooled_3_Optical`, `p = 4.98e-44`).

![Hình 1: Đường cong ROC và tỷ lệ báo nhầm Real FPR kèm khoảng tin cậy Wilson 95%](reports/figures/branch1_fig1_roc_and_fpr.png)

---

## 4. Bóc tách Cơ chế Không gian vs. Thời gian (Spatial–Temporal Divergence)

Một phát hiện nổi bật khi bóc tách công thức hợp nhất `final_score = 0.5 × spat_pct + 0.5 × temp_pct` là **3 miền quang học không thất bại theo cùng một kiểu**, mà tạo thành 3 mẫu hình vật lý–hình học tách biệt rõ ràng trên mặt phẳng `(spat_pct, temp_pct)` (Hình 2):

![Hình 2: Phân bố điểm Không gian vs. Thời gian và bóc tách ROC AUC từng nhánh](reports/figures/branch1_fig2_spatial_temporal_scatter.png)

1. **Dưới nước (`Quang_Hoc_Duoi_Nuoc`) — Thất bại đơn nhánh Spatial (Spatial Collapse, Temporal Intact):**
   - Tán xạ Rayleigh/Mie trong môi trường nước và suy giảm phổ đỏ làm lệch hoàn toàn thống kê không gian của khung hình: **`82.8%` clip có `spat_pct < 0.05`** (trung vị `0.0083`), kéo **Spatial-only AUC đảo ngược xuống `0.4359`**.
   - Tuy nhiên, chuyển động của cá/thợ lặn/sinh vật biển vẫn là chuyển động vật thể cứng trơn tru trong thế giới thực nên nhánh Temporal vẫn tương đương video bình thường (**`temp_pct` trung vị `0.173`, Temporal AUC `0.7822`**). Chính nhờ phép trung bình `0.5 × (S + T)` mà nhánh Temporal kéo vớt được một nửa số clip khỏi ngưỡng `0.0903` (dù FPR vẫn lên tới `47.7%` / `75.8%`).
2. **Phản chiếu mặt nước (`Phan_Chieu_Mat_Nuoc`) — Sụp đổ kép, đặc biệt đảo ngược nhánh Temporal:**
   - Không chỉ ảnh đơn bị méo gương quang học (`60.0%` có `spat_pct < 0.05`), **biến dạng sóng gợn phi-cứng liên tục** (non-rigid continuous shimmering ripples) giữa từng cặp khung hình liên tiếp `x_{t+1} − x_t` đánh thẳng vào phân phối chuyển động `W_temp`: **`68.9%` clip có `temp_pct < 0.05`** (trung vị `0.0264`), làm **Temporal-only AUC đảo ngược xuống `0.4355`**.
3. **Nội soi lâm sàng (`Quang_Hoc_Noi_Soi`) — Sụp đổ toàn diện cả hai nhánh (Dual-Branch Inversion):**
   - Kết hợp đồng thời **hình học trường nhìn tròn tối viền (vignetting) + tán xạ quang học bề mặt niêm mạc ướt bóng + đèn LED đồng trục (coaxial specular reflection) di chuyển sát mô mềm**, khiến **`97.5%` clip có `spat_pct < 0.05`** (trung vị `0.0049`) và **`91.0%` có `temp_pct < 0.05`** (trung vị `0.0211`). Cả hai nhánh đều đảo ngược sâu (`Spatial AUC = 0.3279`, `Temporal AUC = 0.3648`).

> [!NOTE]
> **Bác bỏ giả thiết "nhiễu 1 cặp khung hình ngoại lai (`min` operator)" trên cả 3 miền quang học:**
> Trong `src/stall.py`, điểm Temporal sử dụng toán tử `min` trên 15 bước chuyển `t → t+1`. Khi thay `min` bằng giá trị nhỏ thứ 2 (`2nd-min`, tức loại bỏ cặp khung hình tệ nhất), tỷ lệ clip được cứu khỏi vùng `temp_pct < 0.05` bằng **`0.0%`** trên cả `Duoi_Nuoc`, `Phan_Chieu`, `Noi_Soi` và `Mua_Roi` (so với chỉ `2.55%` trên `MSVD`). Điều này chứng minh sự sụp đổ Temporal là **mang tính hệ thống trên mọi bước chuyển khung hình**, không phải do chuyển cảnh đột ngột hay 1 khung hình bị nhòe.

---

## 5. Cơ chế Toán học Hộp trắng: Nghịch lý Thống trị Đuôi (`PC 769–1024`)

Trong STALL, mỗi vector đặc trưng khung hình `x_t ∈ ℝ¹⁰²⁴` (từ `dinov3_vitl16`) và sai phân chuẩn hóa `Δ_t` được biến đổi trắng (PCA whitening) qua `W_spat` (`1024 × 1024`, số điều kiện `cond = 753.2`) và `W_temp` (`1024 × 1023`, `cond = 26.3`; trục thứ 1024 bị loại do siêu phẳng LayerNorm). Log-likelihood Gaussian đẳng hướng tỷ lệ nghịch tuyến tính với tổng năng lượng bình phương sau whitening:

$$-\log p(y) \propto \sum_{k=1}^{D} y_k^2, \quad \text{với } \mathbb{E}_{\text{VATEX}}[y_k^2] = 1.0 \text{ cho mọi chiều } k$$

Khi phân rã năng lượng trung bình `E[y_k²]` theo **6 dải thành phần chính (từ phương sai lớn `PC 1–64` đến đuôi phương sai cực nhỏ `PC 769–1024`)**, ta thu được chữ ký quang phổ sắc nét giải thích trọn vẹn mọi kết quả thực nghiệm (Bảng dưới & Hình 3):

| Tập dữ liệu | Spatial `PC 1–64` | Spatial `PC 129–256` | Spatial `PC 513–768` | **Spatial `PC 769–1024`** | Temporal `PC 1–64` | Temporal `PC 513–768` | **Temporal `PC 769–1023`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Doi_Chung_UCF101`** *(Thật)* | `1.239` | `1.030` | `0.960` | **`1.039`** | `0.826` | `1.184` | **`1.328`** |
| **`Mua_Roi`** *(Thật — Biên)* | `0.687` | `0.924` | `1.222` | **`1.322`** | `0.637` | `1.255` | **`1.337`** |
| *`MSVD (ComGenVid)`* *(Thật chuẩn)* | `0.833` | `1.081` | `1.354` | **`1.408`** | `0.640` | `1.345` | **`1.440`** |
| **`Quang_Hoc_Duoi_Nuoc`** *(Thật)* | `0.587` | `1.739` | `2.448` | **`2.571`** | `0.480` | `1.462` | **`1.430`** *(≈ MSVD!)* |
| **`Phan_Chieu_Mat_Nuoc`** *(Thật)* | `0.488` | `1.123` | `2.062` | **`2.389`** | `0.417` | `1.753` | **`2.163`** *(≈ AI!)* |
| **`Quang_Hoc_Noi_Soi`** *(Thật)* | `0.558` | `1.710` | `2.817` | **`2.925`** *(> Sora!)* | `0.399` | `1.673` | **`2.349`** *(> Sora & VEO3!)* |
| *`Sora AI`* *(ComGenVid)* | `0.575` | `1.255` | `2.191` | **`2.645`** | `0.479` | `1.571` | **`2.215`** |
| *`VEO3 AI`* *(ComGenVid)* | `0.568` | `1.366` | `2.430` | **`3.092`** | `0.466` | `1.574` | **`2.209`** |

![Hình 3: Phổ năng lượng sau whitening trên 6 dải PCA của nhánh Spatial và Temporal](reports/figures/branch1_fig3_6band_pca_profiles.png)

### Ba hệ quả toán học quan trọng từ phổ 6 dải PCA:
1. **Quan hệ gần-tất-định với đuôi whitening (`N = 453`):**
   - Năng lượng `Spatial PC 769–1024` tương quan hạng với `spat_pct` ở mức **`Spearman ρ = -0.9744` (`p = 2.66 × 10⁻²⁹⁴`)** (Hình 4b), và với `final_score` ở mức **`ρ = -0.8482` (`p = 1.53 × 10⁻¹²⁶`)**.
   - Tương tự, `Temporal PC 769–1023` tương quan với `temp_pct` ở mức **`Spearman ρ = -0.9443` (`p = 9.60 × 10⁻²²⁰`)**.
   - Điều này giải thích tại sao **`Quang_Hoc_Duoi_Nuoc`** chỉ gãy nhánh Spatial: `Spatial PC 769–1024 = 2.571` bùng nổ tiệm cận Sora (`2.645`), trong khi `Temporal PC 769–1023 = 1.430` khớp gần như tuyệt đối với video thật MSVD (`1.440`)! Ngược lại, **`Quang_Hoc_Noi_Soi`** vượt qua cả Sora ở Spatial (`2.925 > 2.645`) lẫn **vượt qua cả Sora và VEO3 ở Temporal (`2.349 > 2.215` và `2.209`)**.
2. **Tại sao phương sai nhỏ của VATEX lại "phạt nhầm" quang học tự nhiên?**
   - Phép biến đổi whitening chia mỗi chiều cho `√λ_k`. Vì VATEX gần như chỉ chứa video hành động người bình thường ngoài không khí (`YouTube action clips`), các hướng đặc trưng DINOv3 đại diện cho tán xạ môi trường nước, phản chiếu gợn sóng và quang học nội soi gần như không xuất hiện trong tập huấn luyện VATEX → có trị riêng `λ_k` cực nhỏ → bị khuếch đại bình phương lên hàng trăm lần khi chiếu qua `W_spat` và `W_temp`.
3. **Bằng chứng không thể cứu chữa bằng cách lọc dải PCA trên VATEX:**
   - Nếu thử tính ROC AUC (vs. 3.400 Sora+VEO3) riêng lẻ trên từng dải PCA không gian, kết quả cho thấy sự tương phản tuyệt đối:

| Nhóm thật | `PC 1–64` | `PC 65–128` | `PC 129–256` | `PC 257–512` | `PC 513–768` | `PC 769–1024` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Doi_Chung_UCF101` | `0.068` | `0.367` | `0.727` | `0.926` | `0.941` | **`0.953`** |
| `Mua_Roi` | `0.275` | `0.559` | `0.868` | `0.866` | `0.878` | **`0.896`** |
| **`Pooled_3_Optical`** | `0.447` | `0.402` | `0.256` | `0.382` | `0.404` | **`0.504`** |
| `Quang_Hoc_Noi_Soi` | `0.420` | `0.530` | `0.159` | `0.298` | `0.293` | `0.424` |

> [!WARNING]
> Trên nhóm `Pooled_3_Optical`, **mọi dải PCA đơn lẻ từ `PC 1` đến `PC 1024` đều có `AUC ≤ 0.504`**. Điều này chứng minh STALL không phát hiện "dấu vết tổng hợp đặc thù của AI" mà thực chất đang hoạt động như một **bộ phát hiện ngoại lai (Out-of-Distribution detector) so với tập VATEX**: bất kỳ phân phối quang học thật nào nằm ngoài bao lồi phương sai của VATEX đều chồng lấn hoàn toàn với vùng AI-generated trên mọi dải tần đặc trưng.

---

## 6. Kiểm soát Biến nhiễu (Confound Controls) & Phân tích Điều kiện Biên `Mua_Roi`

Một phản biện khoa học bắt buộc phải trả lời: *Liệu các miền quang học bị lỗi đơn thuần vì chúng có độ phân giải cao hơn UCF101 (`320×240`) hay vì tối hơn?* Ba kiểm định đối chứng chặt chẽ đã **bác bỏ hoàn toàn** giả thiết này (Hình 4a):

### 6.1. So sánh cố định Độ phân giải (`HD ≥ 720p`) và Độ sáng (`mean_luma ≥ 90`)

| Miền video thật | **Cố định Độ phân giải HD (`≥ 720p`)** (`n`, FPR`<0.0903`, `PC 769–1024`) | **Cố định Đủ sáng (`mean_luma ≥ 90`)** (`n`, `luma` trung vị, FPR`<0.0903`, `PC 769–1024`) |
| :--- | :---: | :---: |
| **`Doi_Chung_UCF101`** | *N/A* (100% là `320×240`) | `n = 64`, `luma = 116.5`, **FPR = `4.7%`**, `PC = 1.05` |
| **`Mua_Roi`** *(HD đối chứng)* | `n = 25`, **FPR = `16.0%`**, `med = 0.343`, `PC = 1.38` | `n = 19`, `luma = 110.2`, **FPR = `10.5%`**, `PC = 1.17` |
| **`Quang_Hoc_Duoi_Nuoc`** | `n = 91`, **FPR = `60.4%`**, `med = 0.079`, `PC = 2.81` | `n = 63`, `luma = 112.6`, **FPR = `34.9%`**, `PC = 2.32` |
| **`Phan_Chieu_Mat_Nuoc`** | `n = 34`, **FPR = `85.3%`**, `med = 0.032`, `PC = 2.60` | `n = 31`, **`luma = 127.7`** *(sáng nhất!)*, **FPR = `83.9%`**, `PC = 2.18` |
| **`Quang_Hoc_Noi_Soi`** | `n = 122`, **FPR = `100.0%`**, `med = 0.014`, `PC = 2.92` | `n = 93`, `luma = 99.8`, **FPR = `100.0%`**, `PC = 2.98` |

### 6.2. Kiểm định Hồi quy Lồng nhau (Nested OLS Rank-Regression F-test, `N = 453`)
Khi hồi quy hạng của `final_score` theo toàn bộ 4 biến nhiễu kỹ thuật (`log(pixels)`, `mean_luma`, `fps`, `frame_spread`):
- **Mô hình chỉ có biến nhiễu:** `R² = 0.4213`
- **Mô hình thêm biến chỉ báo Miền (`+ Domain`):** `R² = 0.5662`
- **Phần phương sai giải thích riêng bởi bản chất miền quang học:** **`ΔR² = +0.1449`**, **`F = 37.08`**, **`p < 10⁻¹⁶`**.

![Hình 4: Kiểm soát biến nhiễu độ sáng, độ phân giải và quan hệ gần-tất-định với đuôi PC 769–1024](reports/figures/branch1_fig4_confound_controls.png)

### 6.3. Phân tích sâu Điều kiện Biên `Mua_Roi` (`7` clip lỗi vs. `32` clip đạt)
Nhóm `Mua_Roi` cung cấp bài kiểm tra tự nhiên cực kỳ giá trị ngay bên trong một miền nghệ thuật duy nhất:
- **32 clip đạt (`final ≥ 0.0903`):** Sân khấu đủ sáng (`luma` trung vị `93.9`), chuyển động mạnh (`frame_spread = 3.79`), có hình dáng nhân vật/người điều khiển rõ ràng → `PC 769–1024` trung vị chỉ **`1.16`**.
- **7 clip lỗi (`final < 0.0903`, `17.9%`):** Chủ yếu là các cảnh sân khấu tối hoặc có mặt nước/ánh đèn màu mạnh (`luma` trung vị `48.3`, `p_luma = 0.089`; `frame_spread` tĩnh hơn `2.51`), đẩy **`PC 769–1024` tăng lên `2.06`** (`MWU p = 3.90 × 10⁻⁶`).

| ID Clip `Mua_Roi` bị lỗi (`< 0.0903`) | `spat_pct` | `temp_pct` | `final_score` | `mean_luma` | `Spatial PC 769–1024` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `puppet_20110725_2HrHziup_I4` | `0.0127` | `0.0343` | **`0.0235`** | `86.8` | `2.888` |
| `puppet_20180703_5hHuoPHe550` | `0.0336` | `0.0935` | **`0.0635`** | `107.1` | `2.345` |
| `puppet_20101011_LWLA36uWhyw` | `0.0598` | `0.0748` | **`0.0673`** | `28.3` | `1.626` |
| `puppet_20060426_eYP0gd2uEaQ` | `0.0325` | `0.1079` | **`0.0702`** | `40.4` | `1.853` |
| `puppet_20191204_fENljSAki60` | `0.0395` | `0.1034` | **`0.0715`** | `48.3` | `1.934` |
| `puppet_20090928_5Ql7DxcWILE` | `0.1487` | `0.0084` | **`0.0785`** | `2.0` | `1.890` |
| `puppet_20151118_HEO1wlQGv9E` | `0.0277` | `0.1346` | **`0.0811`** | `91.1` | `1.916` |

---

## 7. Kết luận Nhánh 1 & Tệp Dữ liệu Tham chiếu

**Kết luận tổng quát Nhánh 1:** STALL là một bộ phát hiện **dựa trên phân phối mật độ ngoại lai theo tập tham chiếu VATEX**, bị chi phối gần như hoàn toàn bởi **25% chiều trị riêng nhỏ nhất (`PC 769–1024`)** của ma trận whitening. Chính cơ chế giúp STALL đạt AUC `0.85` trên video hành động phổ thông lại trở thành **điểm gãy chí mạng** khi triển khai trên các miền quang học tự nhiên hợp lệ (nội soi y tế `100.0%` FPR, phản chiếu mặt nước `84.4%` FPR, dưới nước `47.7%` FPR), ngay cả khi đã kiểm soát chặt chẽ độ phân giải HD và độ sáng.

**Tài nguyên & Dữ liệu tái lập:**
- **Dataset trên HuggingFace:** [`Nqhieu517/stall-spatial-optical-embeddings`](https://huggingface.co/datasets/Nqhieu517/stall-spatial-optical-embeddings)
- **Toàn bộ số liệu kiểm định JSON:** [reports/data/branch1_full_statistics.json](reports/data/branch1_full_statistics.json)
- **Bảng chi tiết 453 clip CSV:** [reports/data/branch1_all453_detailed.csv](reports/data/branch1_all453_detailed.csv)
- **Trích dẫn gốc:** Ben-Hayun et al., *"Training-free Detection of Generated Videos via Spatial-Temporal Likelihoods"*, CVPR 2026 (`arXiv:2603.15026`).
