# Báo cáo Phát hiện Khoa học: Đối ngẫu Thất bại Hai chiều (`Real → AI` & `AI → Real`) và Tính Mong manh Đuôi Phổ của Thuật toán STALL (CVPR 2026)

> [!IMPORTANT]
> **Phạm vi & Tính tái lập:** Báo cáo tổng hợp độc lập toàn bộ phát hiện từ hai nhánh điều tra bổ trợ nhau trên mã nguồn và tham số gốc không chỉnh sửa của **STALL** (*"Training-free Detection of Generated Videos via Spatial-Temporal Likelihoods"*, CVPR 2026, `arXiv:2603.15026`, [src/stall.py](src/stall.py)):
> - **Tổng quy mô kiểm định:** **`34.004` video** (cộng nền hiệu chuẩn **`33.976` video VATEX**), gồm **453 clip thật** thuộc 5 miền đã kiểm duyệt trực quan từng khung hình ([`Nqhieu517/stall-spatial-optical-embeddings`](https://huggingface.co/datasets/Nqhieu517/stall-spatial-optical-embeddings)), **5.098 video ComGenVid** (`1.700` Sora + `1.700` VEO3 + `1.698` MSVD, sai số tái lập `max_abs_diff = 0.00e+00`) và **28.453 video VideoFeedback** (`24.373` video AI từ 10 mô hình + `4.080` video thật `DiDeMo + Panda70M`).
> - Báo cáo này đóng vai trò **Báo cáo Phát hiện (Diagnostic Findings Report)**; chi tiết phụ lục từng nhánh xem thêm tại [B1_Report.md](B1_Report.md) và [B2_Report.md](B2_Report.md).

---

## 1. Tóm tắt Điều hành & Luận điểm Thống nhất (Executive Summary)

Qua kiểm định thực nghiệm đa miền kết hợp giải phẫu hộp trắng (white-box spectral & kinematic analysis), chúng tôi chứng minh rằng hai dạng lỗi tưởng như trái ngược của STALL — **báo nhầm hàng loạt video thật là AI (Nhánh 1)** và **bỏ lọt gần một nửa video AI thế hệ mới ở ngưỡng triển khai thực tế (Nhánh 2)** — thực chất là **hai mặt đối xứng của cùng một cơ chế toán học duy nhất**:

$$\text{Tính Mong manh Đuôi Phổ (Spectral Tail Fragility): } \mathbf{PC\ 769\text{--}1024} \text{ chỉ chiếm } \mathbf{3.13\%} \text{ phương sai gốc VATEX nhưng bị khuếch đại } \mathbf{498.8\times}$$

```mermaid
flowchart LR
    V["Đầu vào DINOv3 ViT-L/16<br/>(16 frame x 1024 chiều)"] --> W["Ma trận Whitening VATEX đóng băng<br/>W_spat (cond = 753.2) & W_temp (cond = 26.3)"]
    W --> T["Nghịch lý Thống trị Đuôi<br/>PC 769-1024: 3.13% phương sai gốc -> 498.8x trọng số"]
    T --> B1["NHÁNH 1: Real -> AI (False Positives)<br/>Quang học phi-VATEX kích nổ đuôi phổ<br/>Nội soi 100.0% | Phản chiếu 84.4% | Dưới nước 47.7% FPR"]
    T --> B2["NHÁNH 2: AI -> Real (False Negatives)<br/>Sora/VEO3 làm phẳng đuôi + Temporal che Spatial<br/>45.2% lọt @ 10% FPR | 62.4% lọt @ 5% FPR"]
    B2 --> K["Điểm mù kiến trúc bổ sung<br/>Chuẩn hóa L2 xóa biên độ chuyển động<br/>& Phép gộp 0.5(S+T) tạo Bẫy Pareto"]
```

### Bốn phát hiện định lượng trụ cột
1. **Va chạm đảo ngược hoàn toàn giữa Video Thật quang học và Video AI trên trục điểm STALL (Hình 0a):**
   - Trong khi đối chứng đời thường `UCF101` (`N = 119`) đạt trung vị `0.402` (`AUC = 0.9386`, `FPR@0.0903 = 4.2%`), **3 miền quang học tự nhiên (`N = 295`)** rơi thẳng xuống đáy phân phối AI: **Nội soi lâm sàng `EndoSCOP-V`** (`N = 122`) có **`100.0%` báo nhầm** (`med = 0.014`, **`AUC = 0.3059`** — thấp hơn cả Sora & VEO3!), **Phản chiếu mặt nước pre-2022** (`N = 45`) có **`84.4%` báo nhầm** (`AUC = 0.5385`, ngẫu nhiên), và **Dưới nước `WebUOT-238`** (`N = 128`) có **`47.7%` báo nhầm** (`75.8%` tại `< 0.1638`, nhánh Spatial đảo ngược `AUC = 0.4359`). Hiện tượng này giữ nguyên sau khi cố định độ phân giải **HD (`≥ 720p`)** và **độ sáng đủ sáng (`luma ≥ 90`)** (`Nested OLS F = 37.08, p < 10⁻¹⁶`).
2. **Khủng hoảng bỏ lọt (FNR) trên 12 bộ sinh AI (`27.773` video) tại ngưỡng triển khai thực tế:**
   - Khi thiết lập ngưỡng ở mức báo nhầm video thật chấp nhận được (**`10%` Real FPR**), **`48.9%` Sora** (`831/1.700`), **`41.6%` VEO3** (`707/1.700`) — **`45.2%` gộp Frontier** — và **`47.8%` VideoFeedback** (`11.651/24.373`) qua mặt STALL. Ở ngưỡng nghiêm ngặt **`5%` Real FPR**, **`62.4%` Sora+VEO3** (`65.4%` Sora, `59.5%` VEO3) và **`63.5%` VideoFeedback** hoàn toàn lọt lưới. Ngay tại ngưỡng Youden gắt (`0.0903`), **`23.1%` Frontier AI (`787` clip)** vẫn lọt lưới, trong đó **`218` clip (`6.4%`)** có điểm cao hơn cả trung vị video thật MSVD (`0.240`).
3. **Ba vùng chồng lấn hình học trong không gian pha đuôi `(Spatial PC 769–1024, Temporal PC 769–1023)` (Hình 0b):**
   - **Vùng ① (Lõi VATEX):** Nhóm AI lọt mạnh (`Sora/VEO3 ≥ 0.240`) nằm trùng khít bên trong cụm video thật chuẩn (`UCF101`, `Múa rối`, `MSVD`), bắt chước trọn cả 6 dải PCA.
   - **Vùng ② (Va chạm đơn nhánh):** Video thật **Dưới nước** (`S_tail = 2.57, T_tail = 1.43`) chiếm **chính xác cùng tọa độ pha** với **Loại A — Video AI bị Temporal che Spatial** (`S_tail = 2.40, T_tail = 1.36`, chiếm tới **`47.6%` tổng số clip VEO3 lọt lưới**!).
   - **Vùng ③ (Ngoại lai kép):** Video thật **Nội soi** (`2.92, 2.35`) và **Phản chiếu mặt nước** (`2.39, 2.16`) nằm chồng hoàn toàn vào cụm **Sora & VEO3 bị bắt** (`3.01–3.40, 2.42–2.48`).
4. **Tính mong manh đối kháng hộp trắng & Tín hiệu động học bị bỏ phí:**
   - Làm dịu chỉ **50% năng lượng đuôi `PC 769–1024`** trên `3.400` clip Sora+VEO3 (giữ **Cosine Similarity DINOv3 gốc ở mức `0.9896`**) đẩy **FNR@0.0903 từ `23.1% → 77.4%`** và đánh sập **AUC về `0.5545`** (triệt tiêu đuôi đẩy FNR lên **`95.8%`**, `AUC = 0.4006`).
   - Ngược lại, bước chuẩn hóa L2 sai phân `diff_normalized_embeddings` của STALL đã xóa bỏ các đặc trưng động học (`med_step_norm`, `dir_coherence`, `step_norm_cv`) vốn vẫn đạt **AUC tồn dư `0.60–0.69`** (`p < 10⁻²⁴`) trên chính nhóm VEO3/Sora *đã qua mặt hoàn toàn STALL*.

![Hình 0: Toàn cảnh đối ngẫu thất bại hai chiều của STALL trên trục điểm số và không gian pha đuôi phổ PC 769–1024](reports/figures/unified_fig0_dual_failure_overview.png)

---

## 2. Thiết kế Thực nghiệm, Quy mô Dữ liệu & Quy chuẩn Kiểm định

### 2.1. Tổng hợp toàn bộ các tập dữ liệu kiểm định (`34.004` video + `33.976` nền VATEX)

| Nhánh | Nhóm dữ liệu | Nguồn gốc & Xác minh | Số clip (`N`) | Vai trò khoa học |
| :---: | :--- | :--- | :---: | :--- |
| **Nền** | **VATEX Calibration** | `stall_params_vatex_dino_v3.npz` (đóng băng gốc) | `33.976` | Phân phối tham chiếu `W_spat`, `W_temp` và phân vị gốc |
| **B1** | `Doi_Chung_UCF101` | `bitmind/UCF101-Videos` (2012, loại `1` clip `< 2s`) | `119` | Nhóm đối chứng hành động thật |
| **B1** | `Mua_Roi` | YouTube pre-2022 (`< 2022-01-01`), kiểm duyệt thị giác | `39` | Điều kiện biên nghệ thuật (kiểm chứng giới hạn giả thiết) |
| **B1** | `Quang_Hoc_Duoi_Nuoc` | `Voxel51/WebUOT-238-Test` (`≤ 10 MB`, xóa sạch `6` clip CGI/game) | `128` | Miền quang học tán xạ/suy giảm phổ dưới nước |
| **B1** | `Phan_Chieu_Mat_Nuoc` | YouTube pre-2022 (`< 2022-01-01`, xóa watermark/slow-mo/game) | `45` | Miền quang học phản chiếu gương & sóng gợn phi-cứng |
| **B1** | `Quang_Hoc_Noi_Soi` | `Abhi25t/EndoSCOP-V` (`≤ 30 MB`, loại `5` clip `< 2s`) | `122` | Miền quang học y tế nội soi (đèn đồng trục + viền tròn) |
| **B1/B2** | **ComGenVid (`MSVD`, `Sora`, `VEO3`)** | `OmerXYZ/comgenvid` (đúng `2_sec_idxs`, `max_abs_diff = 0.0`) | `5.098` | Đối chuẩn thật MSVD (`1.698`) & AI thế hệ mới (`1.700` Sora + `1.700` VEO3) |
| **B2** | **VideoFeedback (10 bộ sinh + 2 tập thật)** | Tensor `.pt` gốc `embeddings_2s/` (`DiDeMo`, `Panda70M` + 10 AI) | `28.453` | Kiểm chứng tổng quát hóa xuyên thế hệ AI (`24.373` AI + `4.080` thật) |

### 2.2. Giao thức trích xuất và Quy chuẩn thống kê
- **Giao thức đồng nhất 100% với STALL gốc:** `dinov3_vitl16` (`dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`), `float32` thuần không autocast/không TF32 trên RTX 4060, `Resize((224, 224), antialias=True)`, chuẩn hóa ImageNet, `8 FPS`, cửa sổ `2 giây = 16 frame` (`seed = 42`). Toàn bộ 453 embedding + `excluded_clips.json` + *contact sheets* Nhánh 1 được lưu tái lập tại [`Nqhieu517/stall-spatial-optical-embeddings`](https://huggingface.co/datasets/Nqhieu517/stall-spatial-optical-embeddings).
- **Hệ ngưỡng vận hành độc lập (xác định hoàn toàn trên ComGenVid chuẩn):** `τ_Youden = 0.0903` (Real FPR trên MSVD = `21.3%`), `τ_CGV = 0.1638` (ngưỡng cân bằng ComGenVid), `τ_FPR10 = 0.0380` (cố định `10%` MSVD Real FPR; trên VideoFeedback là `0.0254`), `τ_FPR05 = 0.0197` (cố định `5%` MSVD Real FPR; VideoFeedback là `0.0152`), và `τ_Med = 0.2404` (trung vị video thật MSVD).
- **Kiểm định thống kê:** Khoảng tin cậy 95% Wilson cho tỷ lệ (FPR/FNR), Stratified Bootstrap (`B = 2.000`) cho ROC AUC, kiểm định phi tham số Mann–Whitney U (2 phía) kèm Cliff's `δ`, Fisher's exact test (Odds Ratio), Kruskal–Wallis và hồi quy lồng nhau Nested OLS F-test.

---

## 3. Cơ chế Hộp trắng Cốt lõi: Giải phẫu Ma trận Whitening & Định lý Đối ngẫu Phổ

Trong STALL, mỗi vector đặc trưng khung hình `x_t ∈ ℝ¹⁰²⁴` và sai phân chuẩn hóa `u_t = (x_{t+1} − x_t) / ‖x_{t+1} − x_t‖₂` được biến đổi trắng qua `W_spat` (`1024 × 1024`, số điều kiện `cond = 753.2`) và `W_temp` (`1024 × 1023`, `cond = 26.3`; trục thứ 1024 bị loại tự động do siêu phẳng LayerNorm của `dinov3_vitl16`). Log-likelihood Gaussian chuẩn tỷ lệ nghịch tuyến tính với tổng năng lượng bình phương sau whitening:

$$-\log p(y) \propto \sum_{k=1}^{D} y_k^2 = \sum_{k=1}^{D} \frac{1}{\lambda_k} \left((x - \mu)^\top v_k\right)^2, \quad \mathbb{E}_{\text{VATEX}}[y_k^2] = 1.0$$

Phân rã trực tiếp phổ trị riêng `λ_k = 1 / ‖W[:, k]‖₂²` từ `stall_params_vatex_dino_v3.npz` (sai số trực giao `≤ 3.58 × 10⁻⁶`) bộc lộ **hai nghịch lý nền tảng**:

1. **Nghịch lý Mất cân xứng Phương sai (`3.13%` vs `498.8×`, Hình 1a):**
   - Trong `W_spat`, 64 thành phần chính đầu tiên (`PC 1–64`) nắm giữ **`41.51%`** tổng phương sai DINOv3 gốc trên VATEX (trọng số chuẩn `1.0×`).
   - Trái lại, **256 chiều đuôi (`PC 769–1024`) chỉ nắm vỏn vẹn `3.13%` tổng phương sai gốc**, nhưng bị chia cho trị riêng cực nhỏ `λ_k` dẫn tới **hệ số khuếch đại trọng số lên tới `498.8×`** so với `PC 1–64`! Tương tự ở `W_temp`, `PC 769–1023` chỉ chiếm `6.63%` phương sai nhưng bị khuếch đại `17.5×`.
2. **Nghịch lý Thống trị Đuôi (`Tail-Dominance Paradox`):**
   - Trên ComGenVid chuẩn (`MSVD` vs `Sora+VEO3`), 64 chiều ngữ nghĩa lớn nhất **`PC 1–64` hoàn toàn ĐẢO NGƯỢC** (`Spatial AUC = 0.266`, `Temporal AUC = 0.242`), trong khi **chỉ riêng dải đuôi `PC 769–1024`** đã đạt `Spatial AUC = 0.8621` (vượt cả toàn bộ 1024 chiều `0.8397` lẫn điểm tổng STALL `0.8525`).
   - Hệ quả tất yếu: mọi năng lực phân tách của STALL bị đặt cược gần như 100% vào một **không gian con vi mô `3.13%` phương sai** (`Spearman ρ = -0.9744, p = 2.66 × 10⁻²⁹⁴` giữa `Spatial PC 769–1024` và `spat_pct` trên 453 clip thật; `ρ = -0.9443, p = 9.60 × 10⁻²²⁰` ở nhánh Temporal). Bất kỳ yếu tố vật lý nào *làm tăng* năng lượng trong vùng `3.13%` này đều gây báo nhầm thảm khốc (Nhánh 1), còn bất kỳ quá trình tạo sinh hay hậu xử lý nào *làm dịu* vùng `3.13%` này đều làm STALL mù hoàn toàn (Nhánh 2, Hình 1b).

![Hình 1: Đối ngẫu phổ 3.1% vs 498.8x và mô phỏng hộp trắng làm dịu đuôi phổ trên 3.400 video Sora+VEO3](reports/figures/branch2_fig4_spectral_duality_and_perturbation.png)

---

## 4. Phát hiện Nhánh 1: Lỗi Báo nhầm Video Thật (`Real → AI` False Positives)

### 4.1. Sụp đổ có hệ thống trên 3 miền quang học phi-VATEX (vs. 3.400 Sora + VEO3)

| Tập Video Thật (100% xác minh thị giác) | `N` | `final` Trung vị `[IQR]` | `spat` / `temp` Trung vị | Real FPR `< 0.0903` `[95% CI]` | Real FPR `< 0.1638` `[95% CI]` | ROC AUC tổng `[95% CI]` | `S` / `T` AUC | So với MSVD (`MWU p`, `δ`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Doi_Chung_UCF101`** *(Đối chứng)* | 119 | `0.402` `[0.216–0.584]` | `0.272` / `0.454` | **`4.2%`** `[1.8–9.5%]` | `19.3%` `[13.2–27.3%]` | **`0.9386`** `[0.920–0.955]` | `0.937` / `0.906` | `4.92e-8`, `+0.299` |
| **`Mua_Roi`** *(Điều kiện biên)* | 39 | `0.300` `[0.136–0.434]` | `0.174` / `0.365` | `17.9%` `[9.0–32.7%]` | `28.2%` `[16.5–43.8%]` | **`0.9002`** `[0.858–0.936]` | `0.908` / `0.872` | `0.346 (NS)`, `+0.088` |
| *`Ref_ComGenVid_MSVD`* *(Chuẩn CGV)* | 1,698 | `0.240` `[0.109–0.440]` | `0.184` / `0.264` | `21.3%` `[19.4–23.3%]` | `35.5%` `[33.3–37.8%]` | `0.8525` `[0.842–0.863]` | `0.840` / `0.820` | *(Chuẩn tham chiếu)* |
| **`Quang_Hoc_Duoi_Nuoc`** *(WebUOT)* | 128 | `0.098` `[0.058–0.161]` | **`0.008`** / `0.173` | **`47.7%`** `[39.2–56.3%]` | **`75.8%`** `[67.7–82.4%]` | **`0.7456`** `[0.713–0.778]` | **`0.436`** / `0.782` | `2.90e-19`, `-0.475` |
| **`Phan_Chieu_Mat_Nuoc`** *(Pre-2022)* | 45 | `0.040` `[0.021–0.082]` | `0.033` / **`0.026`** | **`84.4%`** `[71.2–92.3%]` | **`93.3%`** `[82.1–97.7%]` | **`0.5385`** `[0.465–0.605]` | `0.649` / **`0.435`** | `7.45e-17`, `-0.727` |
| **`Quang_Hoc_Noi_Soi`** *(EndoSCOP-V)* | 122 | **`0.014`** `[0.009–0.020]` | **`0.005`** / **`0.021`** | **`100.0%`** `[96.9–100%]` | **`100.0%`** `[96.9–100%]` | **`0.3059`** `[0.275–0.335]` | **`0.328`** / **`0.365`** | `7.78e-65`, `-0.920` |
| **`Pooled_3_Optical`** *(Gộp 3 miền)* | **295** | **`0.034`** `[0.014–0.090]` | **`0.007`** / `0.043` | **`74.9%`** `[69.7–79.5%]` | **`88.5%`** `[84.3–91.6%]` | **`0.5322`** `[0.499–0.565]` | **`0.424`** / `0.557` | **`9.15e-82`, `-0.698`** |

![Hình 2: Đường cong ROC và tỷ lệ báo nhầm Real FPR trên 5 miền video thật](reports/figures/branch1_fig1_roc_and_fpr.png)

### 4.2. Phân tách cơ chế Không gian vs. Thời gian & Phổ 6 dải PCA
Ba miền quang học biểu hiện **3 kiểu sụp đổ vật lý khác nhau** (Hình 3 & Hình 4):
- **Dưới nước (`WebUOT-238`) — Gãy đơn nhánh Spatial:** Tán xạ môi trường nước và mất phổ đỏ đẩy `Spatial PC 769–1024 = 2.571` (`82.8%` clip có `spat < 0.05`, **Spatial AUC đảo ngược `0.436`**), trong khi chuyển động vật thể cứng giữ `Temporal PC 769–1023 = 1.430` tương đương MSVD (`1.440`, Temporal AUC `0.782`).
- **Phản chiếu mặt nước (`Pre-2022`) — Sụp đổ kép, đảo ngược Temporal:** Biến dạng sóng gợn phi-cứng liên tục giữa các khung hình làm `Temporal PC 769–1023` vọt lên `2.163` (ngang Sora `2.215`), kéo **Temporal AUC đảo ngược xuống `0.435`**.
- **Nội soi lâm sàng (`EndoSCOP-V`) — Đảo ngược toàn diện cả hai nhánh:** Kết hợp trường nhìn tròn tối viền + niêm mạc ướt bóng + đèn LED đồng trục di chuyển sát mô mềm khiến `Spatial PC 769–1024 = 2.925` (> Sora `2.645`) và `Temporal PC 769–1023 = 2.349` (> cả Sora `2.215` & VEO3 `2.209`) → **`122/122` clip (`100.0%`) bị gán nhầm AI**, `AUC = 0.3059`.
- **Bác bỏ giả thiết "nhiễu 1 bước chuyển ngoại lai (`min`)":** Thay `min` bằng `2nd-min` cứu được **`0.0%`** số clip `temp < 0.05` trên cả 3 miền quang học (`2.55%` trên MSVD), chứng tỏ sai lệch Temporal là mang tính hệ thống trên mọi bước chuyển.
- **Bất khả cứu bằng tái trọng số dải PCA trên VATEX:** Trên `Pooled_3_Optical`, **không một dải PCA đơn lẻ nào trong cả 6 dải vượt quá `AUC = 0.504`** (`PC 1–64: 0.447`, `65–128: 0.402`, `129–256: 0.256`, `257–512: 0.382`, `513–768: 0.404`, `769–1024: 0.504`), chứng minh các miền quang học thật nằm chồng lấn toàn diện với AI trong hình học VATEX cố định.

![Hình 3: Phân bố Không gian vs. Thời gian và bóc tách ROC AUC từng nhánh (Nhánh 1)](reports/figures/branch1_fig2_spatial_temporal_scatter.png)

![Hình 4: Phổ năng lượng 6 dải PCA của 5 miền thật so với MSVD, Sora và VEO3](reports/figures/branch1_fig3_6band_pca_profiles.png)

### 4.3. Bác bỏ biến nhiễu (HD & Ánh sáng) và Điều kiện Biên `Mua_Roi`
- **Cố định Độ phân giải HD (`≥ 720p`):** Real FPR vẫn leo dốc từ **`16.0%`** (`Mua_Roi`, `n=25`) → **`60.4%`** (`Duoi_Nuoc`, `n=91`) → **`85.3%`** (`Phan_Chieu`, `n=34`) → **`100.0%`** (`Noi_Soi`, `n=122`).
- **Cố định Đủ sáng (`mean_luma ≥ 90`):** `Phan_Chieu_Mat_Nuoc` có độ sáng trung vị **`127.7` (sáng hơn cả `UCF101` `116.5`)** nhưng vẫn bị **FPR = `83.9%`** (so với `4.7%` của `UCF101`), và `Noi_Soi` (`luma = 99.8`) vẫn **FPR = `100.0%`**. Kiểm định hồi quy lồng nhau Nested OLS trên 453 clip xác nhận tác động độc lập rất lớn của bản chất miền quang học sau khi đã kiểm soát `log(pixels)`, `mean_luma`, `fps`, `frame_spread`: **`ΔR² = +0.1449`, `F = 37.08`, `p < 10⁻¹⁶`** (Hình 5a).
- **Ý nghĩa phản chứng của `Mua_Roi` (`N = 39`):** Không khác biệt thống kê với MSVD (`MWU p = 0.346`, `AUC = 0.9002`); chỉ `7/39` clip (`17.9%`) bị lỗi — tập trung ở sân khấu tối/rối nước có `PC 769–1024` tăng vọt (`2.06` vs `1.16`, `p = 3.90 × 10⁻⁶`). Kết luận: **sự lạ mặt về ngữ nghĩa (con rối) KHÔNG đủ đánh sập STALL; chỉ dịch chuyển quang học vật lý ở đuôi phổ mới phá vỡ hệ thống.**

![Hình 5: Kiểm soát biến nhiễu độ sáng/độ phân giải và quan hệ tất định với PC 769–1024](reports/figures/branch1_fig4_confound_controls.png)

---

## 5. Phát hiện Nhánh 2: Lỗi Bỏ lọt Video AI (`AI → Real` False Negatives)

### 5.1. Khủng hoảng bỏ lọt tại ngưỡng triển khai thực tế (`12` bộ sinh, `27.773` video AI)

| Bộ sinh AI | `N` | `final` Trung vị (`S` / `T`) | FNR @ Youden `≥ 0.0903` | **FNR @ `10%` Real FPR** | **FNR @ `5%` Real FPR** | Vượt trung vị MSVD (`≥ 0.240`) | ROC AUC (`S` / `T`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Sora`** *(ComGenVid)* | 1,700 | `0.036` (`0.018` / `0.042`) | **`25.8%`** (`438`) | **`48.9%`** (`831`) | **`65.4%`** (`1.111`) | **`7.3%`** (`124`) | `0.8402` (`0.816` / `0.816`) |
| **`VEO3`** *(ComGenVid)* | 1,700 | `0.027` (`0.010` / `0.038`) | **`20.5%`** (`349`) | **`41.6%`** (`707`) | **`59.5%`** (`1.011`) | **`5.5%`** (`94`) | `0.8647` (`0.863` / `0.825`) |
| **`Gộp Sora + VEO3`** *(CGV)* | **3,400** | `0.032` (`0.014` / `0.040`) | **`23.1%`** (`787`) | **`45.2%`** (`1.538`) | **`62.4%`** (`2.122`) | **`6.4%`** (`218`) | **`0.8525`** (`0.840` / `0.820`) |
| `ZeroScope-576w` *(VF — Khó nhất)* | 2,022 | `0.045` (`0.043` / `0.030`) | `25.4%` | **`67.7%`** | **`81.8%`** | `5.6%` (`114`) | `0.7872` (`0.679` / `0.839`) |
| `Pika` *(VF)* | 1,906 | `0.035` (`0.016` / `0.040`) | **`26.8%`** | **`58.7%`** | **`71.6%`** | `7.1%` (`136`) | `0.7977` (`0.786` / `0.769`) |
| `VideoCrafter2` *(VF — Dễ nhất)* | 3,543 | `0.010` (`0.006` / `0.010`) | `3.6%` | `20.5%` | `34.7%` | `0.4%` (`14`) | `0.9373` (`0.882` / `0.934`) |
| **`Gộp VideoFeedback (10 mô hình)`** | **24,373** | `0.024` (`0.015` / `0.022`) | **`16.7%`** (`4.070`) | **`47.8%`** (`11.651`) | **`63.5%`** (`15.477`) | `3.9%` (`945`) | **`0.8470`** (`0.786` / `0.853`) |

*Ghi chú:* Sora lọt lưới nhiều hơn VEO3 có ý nghĩa thống kê (`MWU p = 7.60 × 10⁻⁶, δ = +0.089`), đến hoàn toàn từ nhánh Spatial (`p = 4.04 × 10⁻²⁵, δ = +0.205`) trong khi Temporal tương đương (`p = 0.513, δ = +0.013`). Chi tiết đủ cả 10 mô hình VideoFeedback xem tại [B2_Report.md](B2_Report.md).

![Hình 6: Tỷ lệ AI lọt lưới trên 12 bộ sinh và đường cong đánh đổi FNR–FPR](reports/figures/branch2_fig1_fnr_and_12generators.png)

### 5.2. Giải phẫu 4 kiểu lọt lưới, Bẫy Pareto & Phản chứng Toán tử Gộp
- **Sự dịch chuyển thế hệ sang Loại A (Temporal che Spatial, Hình 7):** Trên `787` video Frontier AI lọt lưới (`≥ 0.0903`), có tới **`47.6%` VEO3 (`166/349`)** và **`31.7%` Sora (`139/438`)** (**`38.8%` gộp**, so với `23.9%` ở VideoFeedback) đã bị bắt rõ ràng ở Spatial (`spat < 0.05` — riêng `10.3%` VEO3 lọt lưới thậm chí có `spat < 0.01`!), nhưng vẫn thoát nhờ công thức trung bình cộng `0.5 × (S + T)`. Trong khi đó, Loại B (`temp < 0.05` được Spatial cứu) giảm mạnh từ `12.9%` (VideoFeedback) xuống chỉ còn **`0.9%` trên VEO3** (`2.2%` gộp), còn Loại C (lọt kép cả hai nhánh) chiếm **`59.1%`** (`65.1%` Sora, `51.6%` VEO3; `19.9%` lọt kép mạnh `S, T ≥ 15%`).
- **Bẫy Pareto của phép gộp nhánh (Counterfactual Fusion Ablation):** Mọi nỗ lực thay `0.5(S+T)` bằng phép gộp kiểu AND (`√(ST)`, trung bình điều hòa, `min(S,T)`, tổng log Fisher) để chặn Loại A đều **làm tăng FNR tại ngưỡng triển khai `5%–10%` Real FPR** (Sora FNR@5%FPR tăng từ `65.4% → 77.2%` Geo → `85.2%` Min; Sora FNR@10%FPR tăng `48.9% → 59.9%` Min; VideoFeedback AUC giảm `0.847 → 0.817`; Nhánh 1 Quang học giảm `0.532 → 0.443`), do bản thân video thật MSVD (`22.5%` có `spat < 0.05`) và Dưới nước (`82.8%`) cũng hay tụt đơn nhánh.
- **Kiểm định phản chứng `max`/`min` và `zero_diff → +inf`:** Tái hiệu chuẩn chính xác trên `33.976` VATEX cho thấy `S=max, T=min` gốc (`AUC = 0.8525, FNR@10%FPR = 45.2%`) **vẫn thắng mọi toán tử thay thế** (`q75: 0.8457`, `mean: 0.8404`, `median: 0.8399`, `mean+mean: 0.8212`, `FNR = 57.4%`) vì video thật MSVD có độ biến thiên khung hình `max − median` lớn hơn AI (`70.8` vs VEO3 `48.6–53.7`). Lỗ hổng `zero_diff → +inf` (`src/stall.py:285`) không xảy ra tự nhiên (`0/3.400` Sora/VEO3) nhưng vẫn là kẽ hở đối kháng khi cố tình lặp khung hình.

![Hình 7: Giải phẫu 3.400 video Sora+VEO3 trên mặt phẳng (S, T) và cơ cấu 4 kiểu lọt lưới](reports/figures/branch2_fig2_evasion_archetypes_and_fusion.png)

### 5.3. Bắt chước trọn phổ VATEX vs. Các tín hiệu động học bị STALL xóa bỏ
- **Phổ 6 dải PCA (Hình 8a):** Trong cả Sora lẫn VEO3, các clip AI lọt lưới mạnh (`≥ 0.240`, `n = 218`) không phải cảnh tĩnh mà là các clip giàu chuyển động (`med_step_norm`: Sora `ρ = +0.454`, VEO3 `ρ = +0.396`, `p < 10⁻⁶⁴`) và giàu phương sai ngữ nghĩa (`PC 1–64`: `ρ = +0.495 / +0.471`), bắt chước trọn 6 dải PCA của MSVD (`Sora PC 1–64 = 0.876, PC 769–1024 = 1.233`; `VEO3 T_PC 769–1023 = 1.192 < MSVD 1.440, p = 4.31 × 10⁻¹¹`).
- **Tín hiệu động học tồn dư (Hình 8b):** Vì STALL chuẩn hóa L2 sai phân `u_t = Δ_t / ‖Δ_t‖₂` và chỉ xét cặp Markov 2 khung hình, STALL **bỏ phí 3 tín hiệu động học vẫn phân tách mạnh nhóm AI đã lọt lưới khỏi MSVD thật**:
  - Trên **VEO3 đã lọt STALL (`n = 349`)**: độ mượt quỹ đạo `dir_coherence` đạt **AUC tồn dư `0.688`** (`p = 1.74 × 10⁻²⁸`, giữ **`0.640`** trên nhóm lọt mạnh `≥ 0.240`), biên độ chuyển động `med_step_norm` đạt **`0.674`** (`p = 1.26 × 10⁻²⁴`), và `frame_spread` đạt **`0.644`** (`p = 2.39 × 10⁻¹⁷`).
  - Trên **Sora đã lọt STALL (`n = 438`)**: độ đều nhịp bước `step_norm_cv` đạt **AUC tồn dư `0.599`** (`p = 1.63 × 10⁻¹⁰`, tăng lên **`0.615`** trên nhóm lọt mạnh `≥ 0.240`).
- **Loại trừ nhiễu Metadata & Kiểm định bất ổn cửa sổ `1s` vs `2s`:** Tỷ lệ lọt lưới Sora độc lập với hướng/tỷ lệ khung hình (`Kruskal–Wallis H = 1.29, p = 0.524`; VEO3 đồng nhất 100% `1280×720, 8s, 24fps`). Tuy nhiên, cắt cửa sổ thành hai nửa `1s` liên tiếp gây **bất đồng nhãn `12.4%`**, và chọn nửa `1s` lợi nhất đẩy Frontier FNR từ **`23.1% → 31.4%`** (`Sora 33.6%`, `VEO3 29.1%`), đảo nhãn `11.4%` clip AI từng bị bắt ở cửa sổ `2s`.

![Hình 8: Phổ 6 dải PCA của AI lọt mạnh và các tín hiệu động học bị STALL loại bỏ](reports/figures/branch2_fig3_spectral_and_kinematic_signatures.png)

---

## 6. Bảng Đối chiếu Giả thiết & Phân loại Lỗi Hai chiều (Unified Synthesis)

| Giả thiết / Câu hỏi nghiên cứu | Kết luận Thực nghiệm | Bằng chứng định lượng cốt lõi |
| :--- | :---: | :--- |
| **H1 (B1):** Quang học phi-VATEX gây báo nhầm video thật thành AI? | **Xác nhận cực mạnh** | Nội soi **`100.0%`**, Phản chiếu **`84.4%`**, Dưới nước **`47.7%`** FPR (`Pooled AUC = 0.532`, `p = 9.15e-82`). |
| **H2 (B1):** Lỗi B1 chỉ là nhiễu độ phân giải HD hay thiếu sáng? | **Bác bỏ hoàn toàn** | Cố định `HD ≥ 720p` (`16% → 100%`), cố định `luma ≥ 90` (`4.7% → 83.9% → 100%`), Nested OLS `F = 37.08, p < 10⁻¹⁶`. |
| **H3 (B1):** Lạ mặt ngữ nghĩa (Múa rối) đủ đánh sập STALL? | **Bác bỏ (Điều kiện biên)** | `Mua_Roi` không khác MSVD (`p = 0.346`, `AUC = 0.9002`); chỉ `7/39` clip sân khấu tối/rối nước bị lỗi đuôi phổ. |
| **H4 (B1):** Lỗi Temporal là do 1 cặp khung hình ngoại lai (`min`)? | **Bác bỏ hoàn toàn** | Thay `min → 2nd-min` cứu `0.0%` clip trên cả 3 miền quang học (`2.55%` trên MSVD). |
| **H5 (B2):** Video AI lọt lưới nặng tại ngưỡng triển khai thực tế? | **Xác nhận cực mạnh** | `@10%` Real FPR: **`48.9%` Sora**, **`41.6%` VEO3**, **`47.8%` VF** lọt (`62.4%` Frontier lọt `@5%` FPR). |
| **H6 (B2):** Công thức `0.5(S+T)` để Temporal che lỗi Spatial? | **Xác nhận + Bẫy Pareto** | **`47.6%` VEO3 lọt lưới** có `S < 5%` (`10.3%` có `S < 1%`), nhưng đổi sang gộp AND làm tăng FNR ở `5–10%` FPR. |
| **H7 (B2):** Toán tử `max` spatial hay `zero_diff` là thủ phạm chính? | **Bác bỏ trên dữ liệu tự nhiên** | `0/3.400` Sora/VEO3 có `zero_diff`; `S=max, T=min` vẫn vượt `mean`/`median` sau tái hiệu chuẩn chính xác. |
| **H8 (B2):** Đuôi `PC 769–1024` dễ bị đánh sập & STALL bỏ phí động học? | **Xác nhận cực mạnh** | Damping 50% `PC 769–1024` (`cos = 0.990`) đẩy FNR lên **`77.4%`** (`AUC = 0.555`); `dir_coherence`/`step_norm` giữ **AUC `0.67–0.69`** trên VEO3 lọt lưới. |

---

## 7. Kết luận (Conclusion)

Nghiên cứu độc lập trên quy mô **`34.004` video** (453 clip thật kiểm duyệt từng khung hình thuộc 5 miền + 5.098 ComGenVid + 28.453 VideoFeedback) đối chiếu với nền hiệu chuẩn **`33.976` video VATEX** đã chứng minh và chốt lại **4 luận điểm khoa học cốt lõi** về giới hạn bản chất của thuật toán STALL (CVPR 2026):

1. **Bản chất thực của STALL là bộ lọc ngoại lai trên đuôi phổ VATEX (`3.13%` phương sai / `498.8×` khuếch đại):**
   - Phân tích hộp trắng chứng minh năng lực phân loại của STALL không dựa trên phương sai ngữ nghĩa chính (`PC 1–64` chiếm `41.51%` phương sai gốc nhưng bị đảo ngược `AUC = 0.266`), mà phụ thuộc gần như tất định vào **25% chiều trị riêng nhỏ nhất (`PC 769–1024`)** — vùng chỉ chiếm **`3.13%`** phương sai gốc VATEX nhưng được khuếch đại **`498.8×`** (`Spearman ρ = -0.9744` với `spat_pct`, `ρ = -0.9443` với `temp_pct`). Chính cấu trúc này tạo ra **tính đối ngẫu thất bại hai chiều** giữa Nhánh 1 và Nhánh 2.
2. **Xác nhận giả thiết Nhánh 1 (`Real → AI`): Dịch chuyển quang học phi-VATEX đánh sập STALL một cách hệ thống và độc lập với biến nhiễu:**
   - Ba miền quang học tự nhiên hợp lệ đều bị gán nhầm thành AI ở mức nghiêm trọng theo 3 cơ chế tách biệt: **Nội soi lâm sàng `EndoSCOP-V`** (`100.0%` FPR, `AUC = 0.3059` — đảo ngược kép), **Phản chiếu mặt nước pre-2022** (`84.4%` FPR, `AUC = 0.5385` — đảo ngược Temporal `0.435` do sóng gợn phi-cứng), và **Dưới nước `WebUOT-238`** (`47.7%` FPR ở `< 0.0903` và `75.8%` ở `< 0.1638`, đảo ngược đơn nhánh Spatial `0.436`).
   - Kết luận này đứng vững hoàn toàn sau khi kiểm soát độ phân giải HD (`≥ 720p`) và độ sáng (`luma ≥ 90`, `Nested OLS F = 37.08, p < 10⁻¹⁶`), và không thể cứu vãn bằng tái trọng số các dải PCA trên ma trận VATEX cố định (mọi dải đơn lẻ đều có `AUC ≤ 0.504`). Đồng thời, kết quả đối chứng **`Mua_Roi` (`AUC = 0.9002`, `p = 0.346` so với MSVD)** xác lập ranh giới nguyên nhân rõ ràng: **sự lạ mặt về ngữ nghĩa không đủ làm sai STALL; tác nhân quyết định là dịch chuyển vật lý quang học làm bùng nổ đuôi `PC 769–1024`.**
3. **Xác nhận giả thiết Nhánh 2 (`AI → Real`): Khủng hoảng bỏ lọt ở ngưỡng triển khai thực tế, cơ chế "Temporal che Spatial" và Bẫy Pareto:**
   - Khi cố định tỷ lệ báo nhầm video thật ở mức triển khai thực tế **`10%` Real FPR**, **`45.2%` video AI thế hệ mới** (`48.9%` Sora, `41.6%` VEO3) và **`47.8%` toàn bộ 10 bộ sinh VideoFeedback** (`ZeroScope-576w` lên tới `67.7%`, `Pika` `58.7%`) qua mặt STALL; ở mức **`5%` Real FPR**, tỷ lệ bỏ lọt lên tới **`62.4%`** (ComGenVid) và **`63.5%`** (VideoFeedback).
   - Ở thế hệ AI mới (đặc biệt VEO3), đường thoát lớn nhất là **Loại A (`47.6%` số ca VEO3 lọt lưới**, `31.7%` Sora): video đã bị bắt rõ ràng ở Spatial (`spat < 5%`, `10.3%` dưới `1%`) nhưng được nhánh Temporal kéo thoát qua `0.5(S+T)`. Tuy nhiên, kiểm định đối chứng chứng minh đây là **Bẫy Pareto nội tại**: thay bằng phép gộp chặt kiểu AND (`min`, `√(ST)`, `Harmonic`, `Fisher`) lại làm tăng mạnh FNR tại `5%–10%` FPR do bản thân video thật cũng thường xuyên tụt đơn nhánh.
4. **Xác nhận hai phát hiện hộp trắng mới về độ mong manh đuôi phổ và điểm mù động học bị chuẩn hóa L2 xóa bỏ:**
   - **Độ mong manh đuôi phổ đối xứng với Nhánh 1:** Chỉ cần làm dịu `50%` biên độ trên dải `PC 769–1024` của `3.400` clip Sora+VEO3 (giữ **Cosine Similarity DINOv3 gốc `0.9896`**) đã đẩy **FNR@0.0903 từ `23.1% → 77.4%`** và kéo **AUC về `0.5545`** (đồng thời đánh sập cả Temporal AUC thành `0.441`). Ngoài ra, độ nhạy cửa sổ thời gian khiến hai nửa `1s` của cùng clip `2s` bất đồng nhãn `12.4%` (chọn nửa lợi nhất nâng Frontier FNR lên `31.4%`).
   - **Tín hiệu động học bị bỏ phí:** Nhóm AI lọt mạnh (`≥ 0.240`, `6.4%` Frontier AI) đã bắt chước trọn 6 dải PCA của VATEX, nhưng do STALL chuẩn hóa L2 sai phân khung hình (`diff_normalized_embeddings`) và chỉ dùng Markov bậc 1, STALL đã vô tình vứt bỏ các đặc trưng động học vẫn tách được chính nhóm AI đã lọt lưới khỏi video thật MSVD: độ mượt quỹ đạo `dir_coherence` (**AUC tồn dư `0.688`**, `p = 1.74 × 10⁻²⁸`), biên độ chuyển động `med_step_norm` (**AUC `0.674`**, `p = 1.26 × 10⁻²⁴`) trên VEO3, và độ đều nhịp `step_norm_cv` (**AUC `0.599–0.615`**, `p = 1.63 × 10⁻¹⁰`) trên Sora.
5. **Tóm lược các giả thiết phụ đã được loại trừ dứt khoát (tránh đi sai hướng khi cải tiến):**
   - Thực nghiệm đã bác bỏ giả thiết lỗi Nhánh 1 do độ phân giải HD/thiếu sáng, bác bỏ giả thiết lỗi Temporal do 1 cặp khung hình ngoại lai (`min → 2nd-min` cứu `0.0%`), bác bỏ vai trò của `zero_diff` tự nhiên (`0/3.400` Sora/VEO3) hay hướng khung hình Sora (`p = 0.524`), và khẳng định toán tử `S=max, T=min` gốc không thể sửa đơn thuần bằng cách đổi sang `mean`/`median`.

Tóm lại, mọi nỗ lực cải tiến STALL muốn giải quyết đồng thời cả **báo nhầm quang học (Nhánh 1)** lẫn **bỏ lọt AI thế hệ mới (Nhánh 2)** không thể dừng ở việc tinh chỉnh ngưỡng hay đổi công thức gộp `0.5(S+T)`, mà bắt buộc phải xử lý trực tiếp hai nguyên nhân gốc vừa được chứng minh: **(i) kiểm soát độ nhạy cực đoan `498.8×` của đuôi phổ VATEX đơn miền**, và **(ii) bổ sung các đặc trưng động học không chuẩn hóa biên độ mà kiến trúc hiện tại đang đánh mất**.

---

## 8. Định hướng Thảo luận cho Giai đoạn Cải tiến Tiếp theo (Open Discussion)

Từ các bằng chứng hộp trắng và kết luận trên, ba hướng cải tiến không cần huấn luyện lại (hoặc hiệu chuẩn nhẹ) nổi lên rõ ràng để thảo luận và cân nhắc thử nghiệm ở giai đoạn sau:

1. **Điều tiết phổ trị riêng & Hiệu chuẩn đa miền (Spectral Shrinkage / Multi-Domain Mixture):** Giảm bớt mức khuếch đại cực đoan `498.8×` ở `PC 769–1024` (ví dụ Ledoit–Wolf / ridge regularization `W_reg = V (Λ + γI)^{-1/2}` hoặc mô hình hỗn hợp Gaussian nhiều miền) để đánh giá xem liệu có thể giảm mạnh Real FPR trên Nội soi/Dưới nước/Phản chiếu mà không làm sụt sâu khả năng bắt Sora/VEO3.
2. **Khôi phục tín hiệu động học đa khung hình bị chuẩn hóa L2 xóa bỏ:** Bổ sung nhánh thống kê không chuẩn hóa biên độ (`med_step_norm`, `frame_spread`, `dir_coherence`, `step_norm_cv`) — các đại lượng đã chứng minh đạt **AUC tồn dư `0.60–0.69`** trên chính nhóm Sora/VEO3 lọt STALL mà gần như không chịu hiệu ứng khuếch đại `498.8×` của đuôi `W_spat`.
3. **Gia cố cửa sổ thời gian & Chốt an toàn `zero_diff`:** Đánh giá cơ chế gộp đa cửa sổ (multi-window sliding) để giảm bất đồng `12.4%` giữa các đoạn `1s` và vá quy tắc gán `+inf` cho cặp khung hình trùng lặp trong `src/stall.py:285`.

---

## 9. Tài nguyên & Dữ liệu Tái lập

- **Báo cáo chi tiết từng nhánh:** [B1_Report.md](B1_Report.md) (Nhánh 1: `Real → AI`) · [B2_Report.md](B2_Report.md) (Nhánh 2: `AI → Real`)
- **Dataset Nhánh 1 trên HuggingFace:** [`Nqhieu517/stall-spatial-optical-embeddings`](https://huggingface.co/datasets/Nqhieu517/stall-spatial-optical-embeddings) (`453` clip, 5 thư mục, `contact sheets`, `excluded_clips.json`)
- **Toàn bộ số liệu kiểm định trong repo:**
  - [reports/data/branch1_full_statistics.json](reports/data/branch1_full_statistics.json) · [reports/data/branch1_all453_detailed.csv](reports/data/branch1_all453_detailed.csv)
  - [reports/data/branch2_full_statistics.json](reports/data/branch2_full_statistics.json) · [reports/data/branch2_comgenvid_detailed.csv](reports/data/branch2_comgenvid_detailed.csv)
- **Tài liệu gốc:** Ben-Hayun et al., *"Training-free Detection of Generated Videos via Spatial-Temporal Likelihoods"*, CVPR 2026 (`arXiv:2603.15026`).
