# Báo cáo Khoa học — Nhánh 2: Phân tích Lỗi Bỏ lọt Video AI (`AI → Real` False Negatives) trên Thuật toán STALL (CVPR 2026)

> [!IMPORTANT]
> **Quy mô & Tính tái lập:** Toàn bộ kiểm định Nhánh 2 được thực hiện trực tiếp trên **27.773 video sinh bởi AI thuộc 12 họ mô hình** — gồm **3.400 video AI thế hệ mới** từ **ComGenVid** (`1.700` OpenAI **Sora** + `1.700` Google **VEO3**, đối chiếu với `1.698` video thật MSVD, sai số tái lập `max_abs_diff = 0.00e+00`) và **24.373 video AI thuộc 10 mô hình** trong **VideoFeedback** (đối chiếu với `4.080` video thật `DiDeMo + Panda70M`). Mọi kiểm định đối chứng (counterfactual fusion, thay thế toán tử gộp `max`/`min`, cắt cửa sổ `1s` vs `2s`) đều được **tái hiệu chuẩn chính xác trên toàn bộ `33.976` video gốc VATEX** (`calib_ll_spat`, `calib_ll_temp`) bằng mã nguồn không chỉnh sửa [src/stall.py](src/stall.py).

---

## 1. Tóm tắt Phát hiện Cốt lõi (Executive Summary)

1. **Khủng hoảng bỏ lọt (False Negative Crisis) tại ngưỡng triển khai thực tế (`FPR ≤ 10%`):**
   - Chỉ số tổng hợp ROC AUC (`0.8525` trên ComGenVid, `0.8470` trên VideoFeedback) che giấu tỷ lệ lọt lưới rất cao khi vận hành ở mức báo nhầm video thật chấp nhận được:
     - **Tại ngưỡng `10%` Real FPR trên MSVD (`τ = 0.0380`):** **`48.9%` video Sora** (`831/1.700`) và **`41.6%` video VEO3** (`707/1.700`) — **`45.2%` gộp chung (`1.538/3.400`)** — **qua mặt hoàn toàn STALL**. Tương tự, **`47.8%` toàn bộ VideoFeedback (`11.651/24.373`)** lọt lưới tại `10%` Real FPR (`ZeroScope-576w` lên tới **`67.7%`**, `Pika` **`58.7%`**).
     - **Tại ngưỡng `5%` Real FPR trên MSVD (`τ = 0.0197`):** **`65.4%` Sora** và **`59.5%` VEO3** (**`62.4%` gộp chung**) bị chấm nhầm là video thật (`63.5%` trên VideoFeedback).
     - **Ngay cả tại ngưỡng Youden rất gắt (`τ = 0.0903`, vốn đã báo nhầm `21.3%` video thật MSVD và `100%` nội soi ở Nhánh 1):** **`25.8%` Sora (`438`)** và **`20.5%` VEO3 (`349`)** vẫn lọt lưới; **`6.4%` (`218` clip)** thậm chí đạt điểm **cao hơn trung vị video thật MSVD (`≥ 0.2404`)**, và **`21` clip (`14` Sora + `7` VEO3)** vượt qua cả trung vị VATEX (`≥ 0.50`).
   - **Sora khó phát hiện hơn VEO3 có ý nghĩa thống kê** (`MWU p = 7.60 × 10⁻⁶`, Cliff's `δ = +0.089`), do chênh lệch **thuần túy ở nhánh Spatial** (`p = 4.04 × 10⁻²⁵`, `δ = +0.205`) trong khi nhánh Temporal tương đương nhau (`p = 0.513`, `δ = +0.013`).
2. **Giải phẫu cơ chế lọt lưới — Hiệu ứng "Temporal che Spatial" & Bẫy Pareto của phép gộp nhánh:**
   - Trong `787` video Sora+VEO3 lọt lưới tại `≥ 0.0903`, có tới **`47.6%` video VEO3 lọt lưới (`166/349`)** và **`31.7%` Sora (`139/438`)** thuộc **Loại A (Temporal-Masked Spatial Fakes)**: đã bị nhánh Spatial bắt quả tang (`spat_pct < 0.05`), nhưng vẫn thoát nhờ công thức trung bình cộng `0.5 × (S + T)`. Thậm chí **`10.3%` VEO3 lọt lưới (`36` clip)** có `spat_pct < 0.01` (đáy 1% VATEX!) mà vẫn thoát nhờ `temp_pct` cao. Ngược lại, **Loại B (`temp < 0.05` được Spatial cứu)** tụt từ `12.9%` (VideoFeedback) xuống chỉ còn **`0.9%` trên VEO3** (`2.2%` gộp).
   - **Phản chứng quan trọng (Bẫy Pareto):** Thay `0.5(S+T)` bằng phép nhân hình học `√(S·T)`, trung bình điều hòa, `min(S,T)` hay tổng log Fisher **KHÔNG giải quyết được bài toán ở FPR thấp** — trái lại còn làm **tăng FNR tại 10% Real FPR** (Sora tăng từ `48.9%` → `52.9%` Fisher → `59.9%` Min; ở 5% FPR tăng từ `65.4%` → `85.2%` Min) và đánh sập thêm AUC miền quang học Nhánh 1 (`0.532 → 0.443`), vì bản thân video thật cũng hay tụt đơn nhánh.
3. **Bắt chước trọn phổ VATEX ở nhóm lọt mạnh — nhưng vẫn để lộ dấu vết động học bị STALL xóa bỏ:**
   - Nhóm AI lọt lưới mạnh (`final ≥ 0.240`, `n = 218`) **không phải các clip tĩnh/đơn điệu**: trái lại, điểm STALL tương quan dương rất mạnh với độ giàu chuyển động (`med_step_norm`: Sora `ρ = +0.454`, VEO3 `ρ = +0.396`, `p < 10⁻⁶⁴`) và độ mở ngữ nghĩa `PC 1–64` (`ρ = +0.495 / +0.471`). Các clip này tái lập gần như trọn vẹn phổ 6 dải PCA của MSVD (`Sora PC 1–64 = 0.876`, `PC 769–1024 = 1.233`; `VEO3 T_PC 769–1023 = 1.192 < MSVD 1.440`, `p = 4.31 × 10⁻¹¹`).
   - Tuy nhiên, vì STALL **chuẩn hóa L2 sai phân khung hình (`diff_normalized_embeddings`)** và chỉ xét cặp Markov 2 khung hình liên tiếp, STALL đã **vứt bỏ 3 tín hiệu động học vẫn tách được các clip AI đã lọt lưới khỏi MSVD thật**:
     - Biên độ chuyển động `‖x_{t+1} − x_t‖` (`VEO3 evaders = 2.84` vs `MSVD = 3.82`, `p = 1.26 × 10⁻²⁴`, **AUC tồn dư `0.674`**);
     - Độ mượt quỹ đạo `cos(u_t, u_{t+1})` (`VEO3 evaders = -0.211` vs `MSVD = -0.276`, `p = 1.74 × 10⁻²⁸`, **AUC tồn dư `0.688`**, vẫn giữ `0.640` ngay trên nhóm VEO3 lọt mạnh `≥ 0.240`);
     - Độ đều nhịp bước `CV(‖Δ_t‖)` trên Sora (`0.216` vs `0.252`, `p = 1.63 × 10⁻¹⁰`, **AUC tồn dư `0.599`**, tăng lên `0.615` ở nhóm Sora lọt mạnh `≥ 0.240`).
4. **Định lý Đối ngẫu Phổ (Thống nhất Nhánh 1 & Nhánh 2) và Tính bất ổn cửa sổ `1s` vs `2s`:**
   - Phân rã trị riêng ma trận `W_spat` chứng minh **`PC 769–1024` chỉ chiếm `3.13%` phương sai DINOv3 gốc trên VATEX nhưng bị khuếch đại tới `498.8×`** so với `PC 1–64` (`41.51%` phương sai gốc).
   - **Mô phỏng hộp trắng trên `3.400` clip Sora+VEO3:** Chỉ cần làm dịu **50% năng lượng đuôi `PC 769–1024`** (`α = 0.50`, **giữ độ tương đồng cosin đặc trưng gốc ở mức `0.9896`**), tỷ lệ lọt lưới FNR@0.0903 nhảy vọt từ **`23.1% → 77.4%`** và **ROC AUC sụp đổ về `0.5545`** (riêng Temporal AUC đảo ngược thành `0.441` dù chỉ tác động vào không gian con Spatial!). Triệt tiêu `PC 769–1024` (`α = 0.0`, `cos = 0.957`) đẩy **FNR lên `95.8%`** và **đảo ngược AUC thành `0.4006`**.
   - **Bất ổn định cửa sổ thời gian:** Hai nửa `1s` liên tiếp của *cùng một clip AI 2s* cho kết luận trái ngược nhau ở **`12.4%`** số clip; chỉ cần chọn nửa `1s` có điểm cao hơn đã nâng FNR Frontier từ **`23.1% → 31.4%`** (`Sora 33.6%`, `VEO3 29.1%`), đảo nhãn **`11.4%`** số clip AI từng bị bắt ở cửa sổ 2s.

---

## 2. Toàn cảnh Tỷ lệ Bỏ lọt (FNR) trên 12 Bộ sinh AI (`27.773` Video)

### 2.1. Bảng kết quả tổng hợp ComGenVid (Sora, VEO3) và VideoFeedback (10 mô hình)

Các ngưỡng cố định FPR được lấy hoàn toàn từ tập video thật tương ứng (`MSVD` `N=1.698` cho ComGenVid: `10% FPR → τ = 0.0380`, `5% FPR → τ = 0.0197`; `DiDeMo + Panda70M` `N=4.080` cho VideoFeedback: `10% FPR → τ = 0.0254`, `5% FPR → τ = 0.0152`):

| Bộ sinh AI (Nguồn) | `N` | `final` Trung vị (`S` / `T`) | FNR @ Youden `≥ 0.0903` `[95% CI]` | FNR @ `10%` Real FPR `[95% CI]` | FNR @ `5%` Real FPR `[95% CI]` | Vượt trung vị MSVD (`≥ 0.240`) | ROC AUC (Tổng / `S` / `T`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Sora`** *(ComGenVid)* | 1,700 | `0.036` (`0.018` / `0.042`) | **`25.8%`** `[23.7–27.9%]` | **`48.9%`** `[46.5–51.3%]` | **`65.4%`** `[63.1–67.6%]` | **`7.3%`** (`124`) | **`0.8402`** (`0.816` / `0.816`) |
| **`VEO3`** *(ComGenVid)* | 1,700 | `0.027` (`0.010` / `0.038`) | **`20.5%`** `[18.7–22.5%]` | **`41.6%`** `[39.3–43.9%]` | **`59.5%`** `[57.1–61.8%]` | **`5.5%`** (`94`) | **`0.8647`** (`0.863` / `0.825`) |
| **`Gộp Sora + VEO3`** *(CGV)* | **3,400** | `0.032` (`0.014` / `0.040`) | **`23.1%`** `[21.8–24.6%]` | **`45.2%`** `[43.6–46.9%]` | **`62.4%`** `[60.8–64.0%]` | **`6.4%`** (`218`) | **`0.8525`** (`0.840` / `0.820`) |
| `ZeroScope-576w` *(VF)* | 2,022 | `0.045` (`0.043` / `0.030`) | `25.4%` `[23.5–27.3%]` | **`67.7%`** `[65.6–69.7%]` | **`81.8%`** `[80.1–83.5%]` | `5.6%` (`114`) | `0.7872` (`0.679` / `0.839`) |
| `Pika` *(VF)* | 1,906 | `0.035` (`0.016` / `0.040`) | **`26.8%`** `[24.9–28.8%]` | **`58.7%`** `[56.5–60.9%]` | **`71.6%`** `[69.5–73.5%]` | `7.1%` (`136`) | `0.7977` (`0.786` / `0.769`) |
| `ModelScope` *(VF)* | 3,772 | `0.031` (`0.025` / `0.025`) | `20.8%` `[19.5–22.1%]` | `56.0%` `[54.5–57.6%]` | `72.0%` `[70.6–73.4%]` | `4.2%` (`158`) | `0.8219` (`0.740` / `0.844`) |
| `LaVie-base` *(VF)* | 2,789 | `0.030` (`0.021` / `0.026`) | `20.4%` `[18.9–21.9%]` | `54.6%` `[52.7–56.4%]` | `69.6%` `[67.9–71.3%]` | `5.1%` (`141`) | `0.8235` (`0.773` / `0.822`) |
| `AnimateDiff` *(VF)* | 992 | `0.024` (`0.012` / `0.029`) | `16.8%` `[14.6–19.3%]` | `48.6%` `[45.5–51.7%]` | `65.1%` `[62.1–68.0%]` | `3.2%` (`32`) | `0.8460` (`0.828` / `0.818`) |
| `SoRA-Clip` *(VF)* | 898 | `0.025` (`0.010` / `0.028`) | `20.6%` `[18.1–23.4%]` | `48.6%` `[45.3–51.8%]` | `60.6%` `[57.3–63.7%]` | `5.7%` (`51`) | `0.8313` (`0.805` / `0.818`) |
| `Text2Video-Zero` *(VF)* | 4,519 | `0.024` (`0.020` / `0.018`) | `18.9%` `[17.8–20.0%]` | `48.0%` `[46.5–49.4%]` | `62.6%` `[61.2–64.0%]` | `5.5%` (`249`) | `0.8363` (`0.755` / `0.860`) |
| `LVDM` *(VF)* | 2,973 | `0.023` (`0.013` / `0.026`) | `8.7%` `[7.7–9.7%]` | `46.6%` `[44.8–48.4%]` | `68.2%` `[66.5–69.8%]` | `0.8%` (`23`) | `0.8749` (`0.822` / `0.867`) |
| `Fast-SVD` *(VF)* | 959 | `0.017` (`0.006` / `0.021`) | `10.5%` `[8.7–12.6%]` | `34.3%` `[31.4–37.4%]` | `54.5%` `[51.4–57.7%]` | `2.8%` (`27`) | `0.8841` (`0.858` / `0.865`) |
| `VideoCrafter2` *(VF)* | 3,543 | `0.010` (`0.006` / `0.010`) | `3.6%` `[3.1–4.3%]` | `20.5%` `[19.2–21.9%]` | `34.7%` `[33.2–36.3%]` | `0.4%` (`14`) | `0.9373` (`0.882` / `0.934`) |
| **`Gộp VideoFeedback`** *(10 mô hình)* | **24,373** | `0.024` (`0.015` / `0.022`) | **`16.7%`** `[16.2–17.2%]` | **`47.8%`** `[47.2–48.4%]` | **`63.5%`** `[62.9–64.1%]` | `3.9%` (`945`) | **`0.8470`** (`0.786` / `0.853`) |

![Hình 1: Tỷ lệ AI lọt lưới trên 12 bộ sinh và đường cong đánh đổi FNR–FPR](reports/figures/branch2_fig1_fnr_and_12generators.png)

---

## 3. Giải phẫu 4 Kiểu Lọt lưới & Bẫy Pareto của Phép gộp Nhánh

Phân hoạch toàn bộ các video AI lọt lưới tại ngưỡng Youden (`final_score ≥ 0.0903`) thành 4 nhóm loại trừ lẫn nhau:
- **Loại A — Temporal che Spatial (`spat < 0.05` & `temp ≥ 0.05`):** Bị bắt rõ ràng trên khung hình đơn nhưng được nhánh Temporal kéo thoát qua `0.5 × (S + T)`.
- **Loại B — Spatial che Temporal (`temp < 0.05` & `spat ≥ 0.05`):** Bị bắt ở chuyển động nhưng được khung hình tĩnh kéo thoát.
- **Loại C2 — Lọt kép trung bình (`S, T ≥ 0.05`, `min(S,T) < 0.15`)** và **Loại C1 — Lọt kép mạnh (`S ≥ 0.15` & `T ≥ 0.15`)**: Đồng thời qua mặt cả hai nhánh.

| Tập AI (ngưỡng `≥ 0.0903`) | Tổng số lọt lưới (`k / N`) | **Loại A: Temporal che Spatial** (`S < 5%`) | Trong đó cực đoan (`S < 1%`) | **Loại B: Spatial che Temporal** (`T < 5%`) | **Loại C2: Lọt kép TB** | **Loại C1: Lọt kép mạnh** (`S,T ≥ 15%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`VEO3`** | `349 / 1.700` (`20.5%`) | **`47.6%`** (`166`) | **`10.3%`** (`36`) | **`0.9%`** (`3`) | `34.4%` (`120`) | `17.2%` (`60`) |
| **`Sora`** | `438 / 1.700` (`25.8%`) | **`31.7%`** (`139`) | `5.5%` (`24`) | `3.2%` (`14`) | `42.9%` (`188`) | `22.1%` (`97`) |
| **`Gộp Sora + VEO3`** | `787 / 3.400` (`23.1%`) | **`38.8%`** (`305`) | **`7.6%`** (`60`) | **`2.2%`** (`17`) | `39.1%` (`308`) | `19.9%` (`157`) |
| **`VideoFeedback (10 mô hình)`** | `4.070 / 24.373` (`16.7%`) | `23.9%` (`974`) | `4.7%` (`192`) | **`12.9%`** (`526`) | `44.5%` (`1.812`) | `18.6%` (`758`) |

![Hình 2: Giải phẫu 3.400 video Sora+VEO3 trên mặt phẳng (S, T) và cơ cấu 4 kiểu lọt lưới](reports/figures/branch2_fig2_evasion_archetypes_and_fusion.png)

### 3.1. Kiểm định đối chứng phép gộp nhánh (Counterfactual Fusion Ablation)
Nếu **Loại A** chiếm tới `47.6%` số ca lọt lưới trên VEO3 (`38.8%` gộp), liệu thay trung bình cộng `0.5(S+T)` bằng phép gộp chặt hơn kiểu AND (`√(S·T)`, trung bình điều hòa, `min(S,T)`, tổng log Fisher hay tổng Z-score log-likelihood gốc) có khắc phục được lỗi lọt lưới hay không? Kết quả đối chứng trên cả ComGenVid, VideoFeedback và tập Quang học Nhánh 1 cho câu trả lời rõ ràng là **KHÔNG** (Bảng dưới & Hình 1b):

| Quy tắc gộp nhánh (0 huấn luyện thêm) | AUC ComGenVid (`Sora` / `VEO3`) | FNR @ `5%` MSVD FPR (`Sora` / `VEO3`) | FNR @ `10%` MSVD FPR (`Sora` / `VEO3`) | FNR @ `20%` MSVD FPR (Gộp) | AUC VideoFeedback (28.4k) | AUC Nhánh 1 Quang học (`N=295`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`STALL Gốc: 0.5 × (S + T)`** | `0.8525` (`0.840` / `0.865`) | **`65.4%` / `59.5%`** | **`48.9%` / `41.6%`** | `25.6%` | **`0.8470`** | **`0.5322`** |
| `Fisher Log-Sum: log(S+ε)+log(T+ε)` | **`0.8531`** (`0.837` / **`0.869`**) | `76.9%` / `68.4%` | `52.9%` / `42.3%` | `22.4%` | `0.8372` | `0.4898` |
| `Trung bình nhân: √(S · T)` | `0.8527` (`0.837` / `0.868`) | `77.2%` / `68.6%` | `52.9%` / `42.3%` | `22.4%` | `0.8368` | `0.4888` |
| `Trung bình điều hòa: 2ST/(S+T)` | `0.8484` (`0.831` / `0.866`) | `83.9%` / `76.4%` | `55.2%` / `44.6%` | `22.2%` | `0.8250` | `0.4517` |
| `Min: min(S, T)` | `0.8448` (`0.827` / `0.863`) | `85.2%` / `77.2%` | `59.9%` / `48.7%` | `23.4%` | `0.8166` | `0.4425` |
| `Raw LL Z-Sum (Z_S + Z_T)` | `0.8519` (`0.835` / `0.868`) | `79.4%` / `70.5%` | `56.1%` / `44.2%` | **`21.5%`** | *N/A* | *N/A* |
| *Chỉ Spatial (`S`)* | `0.8397` (`0.816` / `0.863`) | `87.4%` / `78.7%` | `66.1%` / `51.1%` | `24.5%` | `0.7863` | `0.4237` |
| *Chỉ Temporal (`T`)* | `0.8202` (`0.816` / `0.825`) | `58.4%` / `58.0%` | `48.4%` / `45.5%` | `32.7%` | `0.8530` | `0.5567` |

> [!WARNING]
> **Giải thích Bẫy Pareto của STALL:** Các phép gộp kiểu AND (`√(ST)`, `Harmonic`, `min`) chỉ giảm nhẹ FNR ở vùng FPR quá cao (`20%` Real FPR: `25.6% → 22.2%`), nhưng **làm tệ đi nghiêm trọng ở vùng triển khai thực tế `5–10%` Real FPR** (Sora FNR@5%FPR nhảy từ `65.4% → 85.2%`). Nguyên nhân gốc là bản thân video thật MSVD cũng có `22.5%` clip tụt `spat_pct < 0.05` (và `82.8%` video Dưới nước ở Nhánh 1); phép gộp kiểu AND kéo tụt mạnh đuôi trái của phân phối thật, ép ngưỡng hạ sâu và làm số lượng AI lọt lưới *tăng thêm*.

---

## 4. Kiểm định Phản chứng Toán tử Gộp (`max`/`min`) & Lỗ hổng `zero_diff`

Để không rơi vào suy đoán định tính, hai giả thiết phụ về kiến trúc gộp khung hình trong [src/stall.py](src/stall.py) đã được kiểm chứng trực tiếp bằng tái hiệu chuẩn chính xác trên `33.976` video VATEX:

1. **Kiểm tra lỗ hổng `zero_diff → +inf` (`src/stall.py:285`):** Khi 2 khung hình liên tiếp trùng khớp (`‖x_{t+1} − x_t‖ = 0`), STALL gán `temp_ll = +inf` để loại khỏi phép `min` (nếu cả clip tĩnh sẽ cho `temp_pct = 1.0`). Kiểm tra thực tế ghi nhận **`0/1.700` Sora** và **`0/1.700` VEO3** có `zero_diff` (`2/1.698` MSVD) — **loại trừ** đây là nguyên nhân lọt lưới tự nhiên trên ComGenVid, dù nó vẫn là kẽ hở rõ ràng nếu kẻ tấn công cố tình chèn khung hình lặp.
2. **Kiểm định giả thiết "Spatial `max` nhặt 1 khung hình may mắn":** Dù **`37.0%`** clip VEO3 lọt lưới và **`27.6%`** clip Sora lọt lưới có `≥ 50%` khung hình dưới phân vị 5% VATEX, bảng tái hiệu chuẩn chính xác cho thấy **`S=max, T=min` gốc của STALL vẫn đạt AUC và FNR@10%FPR tốt nhất** so với mọi toán tử thay thế:

| Toán tử Spatial / Temporal (Tái hiệu chuẩn chính xác trên 33.976 VATEX) | Spatial AUC | Temporal AUC | Final AUC (`Sora` / `VEO3`) | FNR @ `10%` MSVD FPR (Arith / Geo) |
| :--- | :---: | :---: | :---: | :---: |
| **`max` / `min` *(STALL gốc)*** | **`0.8397`** | **`0.8202`** | **`0.8525`** (`0.840` / `0.865`) | **`45.2%`** / `47.6%` |
| `q75` / `min` | `0.8265` | `0.8202` | `0.8457` (`0.835` / `0.856`) | `47.2%` / `50.6%` |
| `mean` / `min` | `0.8184` | `0.8202` | `0.8404` (`0.830` / `0.851`) | `47.6%` / `51.3%` |
| `median` / `min` | `0.8163` | `0.8202` | `0.8399` (`0.830` / `0.850`) | `47.9%` / `53.1%` |
| `min` / `min` | `0.7884` | `0.8202` | `0.8267` (`0.817` / `0.836`) | `52.8%` / `56.8%` |
| `max` / `2nd-min` | `0.8397` | `0.8133` | `0.8456` (`0.833` / `0.858`) | `48.8%` / `49.8%` |
| `max` / `mean` | `0.8397` | `0.8009` | `0.8321` (`0.822` / `0.843`) | `54.6%` / `53.9%` |
| `mean` / `mean` | `0.8184` | `0.8009` | `0.8212` (`0.813` / `0.830`) | `57.4%` / `57.7%` |

*Lý giải:* Video thật MSVD có độ biến thiên chất lượng nội tại giữa 16 khung hình lớn hơn AI (`max − median` log-likelihood = `70.8` vs VEO3 `48.6–53.7`). Vì vậy, hạ từ `max` xuống `mean`/`median` làm tổn hại điểm số của video thật *nhiều hơn* video AI. Điều này chứng tỏ tỷ lệ FNR `45.2%` không phải lỗi cài đặt đơn giản mà xuất phát từ **chính không gian đặc trưng và thống kê Gaussian VATEX**.

---

## 5. Đặc trưng Quang phổ, Động học & Metadata của Video AI Lọt lưới

### 5.1. Sự bắt chước trọn phổ 6 dải PCA ở nhóm AI lọt mạnh (`≥ 0.240`)
Trái với trực giác rằng video AI lọt lưới là các cảnh tĩnh/đơn giản bị co về tâm VATEX, phân tích tương quan hạng trong nội bộ từng mô hình cho thấy kết quả ngược lại hoàn toàn:
- **Trong nội bộ Sora (`N = 1.700`):** `final_score` tương quan **dương mạnh** với `s_pc_1_64` (`ρ = +0.495`, `p = 8.98 × 10⁻¹⁰⁶`), `med_step_norm` (`ρ = +0.454`, `p = 5.08 × 10⁻⁸⁷`), `frame_spread` (`ρ = +0.377`, `p = 1.16 × 10⁻⁵⁸`), và **âm mạnh** với đuôi `s_pc_769_1024` (`ρ = -0.787`) và `t_pc_769_1023` (`ρ = -0.853`).
- **Trong nội bộ VEO3 (`N = 1.700`):** Quy luật giống hệt — `s_pc_1_64` (`ρ = +0.471`, `p = 1.46 × 10⁻⁹⁴`), `med_step_norm` (`ρ = +0.396`, `p = 7.48 × 10⁻⁶⁵`), `frame_spread` (`ρ = +0.354`, `p = 2.40 × 10⁻⁵¹`), `s_pc_769_1024` (`ρ = -0.674`), `t_pc_769_1023` (`ρ = -0.864`).
- Như thể hiện trên **Hình 3a**, nhóm AI lọt mạnh (`≥ 0.240`) khôi phục năng lượng ngữ nghĩa `PC 1–64` ngang hoặc vượt MSVD thật (`Sora = 0.876`, `VEO3 = 0.922` vs `MSVD = 0.833`; tương tự trên `945` clip lọt mạnh VideoFeedback: `0.793 > VF Real 0.742`, `p = 1.6 × 10⁻¹¹`) đồng thời kéo phẳng hoàn toàn đuôi `PC 769–1024` (`Sora = 1.233`, `VEO3 = 1.340` vs `MSVD = 1.408`; riêng `T_PC 769–1023` của VEO3 lọt mạnh đạt `1.192`, còn sát tâm VATEX hơn cả MSVD thật `1.440`, `p = 4.31 × 10⁻¹¹`).

| Nhóm phân tích | `N` | Spatial `PC 1–64` | Spatial `PC 769–1024` | Temporal `PC 1–64` | Temporal `PC 769–1023` | `frame_spread` | `med_step_norm` | `dir_coherence` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MSVD Thật`** *(Chuẩn)* | 1,698 | `0.833` | `1.408` | `0.640` | `1.440` | `4.11` | `3.82` | `-0.276` |
| `Sora bị bắt (< 0.0903)` | 1,262 | `0.512` | `3.011` | `0.424` | `2.483` | `2.93` | `2.54` | `-0.221` |
| `VEO3 bị bắt (< 0.0903)` | 1,351 | `0.517` | `3.396` | `0.421` | `2.423` | `2.37` | `1.99` | `-0.193` |
| `Loại A: Temporal che Spatial` | 305 | `0.585` | **`2.404`** | `0.593` | **`1.356`** | `3.30` | `3.11` | `-0.235` |
| **`Sora lọt mạnh (≥ 0.240)`** | 124 | **`0.876`** | **`1.233`** | `0.760` | **`1.240`** | `3.95` | `3.74` | `-0.272` |
| **`VEO3 lọt mạnh (≥ 0.240)`** | 94 | **`0.922`** | **`1.340`** | `0.777` | **`1.192`** | `3.72` | `3.35` | `-0.229` |
| **`Loại C1: Lọt kép mạnh`** | 157 | **`0.930`** | **`1.083`** | `0.740` | **`1.322`** | `4.02` | `3.73` | `-0.245` |

![Hình 3: Phổ 6 dải PCA của AI lọt mạnh và các tín hiệu động học bị STALL loại bỏ](reports/figures/branch2_fig3_spectral_and_kinematic_signatures.png)

### 5.2. Các tín hiệu động học bị STALL vứt bỏ vẫn tách được AI đã lọt lưới (Hình 3b)
Do STALL thực hiện `l2_normalize(x_{t+1} − x_t)` trước khi tính Temporal likelihood và chỉ đo sai phân bậc 1 độc lập từng cặp khung hình, mô hình **mù hoàn toàn trước độ lớn chuyển động (`med_step_norm`), độ biến thiên nhịp chuyển động (`step_norm_cv`), và độ mượt liên tiếp đa khung hình (`dir_coherence = E[cos(u_t, u_{t+1})]`)**. Kiểm định Mann–Whitney U cho thấy các tín hiệu bị loại bỏ này vẫn phát hiện có ý nghĩa thống kê rất cao nhóm video AI *mà STALL đã bó tay*:
- **Nhóm VEO3 đã lọt STALL (`≥ 0.0903`, `n = 349`) vs. MSVD Thật:**
  - `dir_coherence`: VEO3 mượt quỹ đạo hơn đáng kể (`-0.211` vs `-0.276`, `p = 1.74 × 10⁻²⁸`, `δ = -0.376`, **AUC tồn dư `0.688`** — vẫn đạt **`0.640`** (`p = 4.93 × 10⁻⁶`) ngay trên `94` clip VEO3 lọt mạnh `≥ 0.240`!).
  - `med_step_norm`: Biên độ chuyển động nhỏ hơn hẳn (`2.84` vs `3.82`, `p = 1.26 × 10⁻²⁴`, `δ = +0.348`, **AUC tồn dư `0.674`**; nhóm `≥ 0.240` vẫn đạt `0.587`, `p = 4.26 × 10⁻³`).
  - `frame_spread`: (`3.23` vs `4.11`, `p = 2.39 × 10⁻¹⁷`, **AUC tồn dư `0.644`**).
- **Nhóm Sora đã lọt STALL (`≥ 0.0903`, `n = 438`) vs. MSVD Thật:**
  - `step_norm_cv`: Nhịp biến thiên chuyển động của Sora đều bất thường (`0.216` vs `0.252`, `p = 1.63 × 10⁻¹⁰`, **AUC tồn dư `0.599`** — thậm chí tăng lên **`0.615`** (`p = 1.89 × 10⁻⁵`) trên `124` clip Sora lọt mạnh `≥ 0.240`!).

### 5.3. Loại trừ biến nhiễu Metadata (`resolution`, `aspect_ratio`, `duration`)
- Toàn bộ `1.700` video **VEO3** đồng nhất 100% ở `1280×720`, `8.0s`, `24.0 fps`.
- Trên **Sora (`1.700` clip)**, tỷ lệ lọt lưới FNR@0.0903 **không khác biệt có ý nghĩa thống kê theo tỷ lệ khung hình/hướng quay** (`landscape`: `25.1%`, `n=354`; `portrait`: `25.7%`, `n=1.254`; `square`: `29.3%`, `n=92`; **Kruskal–Wallis `H = 1.29, p = 0.524`**), xác nhận hiện tượng lọt lưới là hệ quả nội tại của chất lượng tạo sinh, không phải nhiễu cắt khung hình khi resize về `224×224`.

---

## 6. Bất ổn định Cửa sổ (`1s` vs `2s`) & Định lý Đối ngẫu Phổ Hộp trắng

### 6.1. Độ nhạy khi cắt cửa sổ `1s` (8 frame) so với `2s` (16 frame)
Tái hiệu chuẩn chính xác trên 2 nửa `1s` liên tiếp (`[0:8]` và `[8:16]`) của cùng `3.400` clip 2 giây ComGenVid cho thấy độ bất ổn định rõ rệt:

| Tập dữ liệu | FNR `2s` (`≥ 0.0903`) | FNR nửa `1s` đầu (`[0:8]`) | FNR nửa `1s` sau (`[8:16]`) | FNR nếu chọn nửa `1s` lợi nhất | % clip `2s` bị bắt bị đảo thành lọt | % bất đồng giữa 2 nửa `1s` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Sora`** (`N=1.700`) | `25.8%` | `26.2%` | `28.1%` | **`33.6%`** (`+7.9%`) | **`11.6%`** | `12.9%` |
| **`VEO3`** (`N=1.700`) | `20.5%` | `24.1%` | `22.3%` | **`29.1%`** (`+8.6%`) | **`11.3%`** | `11.8%` |
| **`Gộp Frontier`** (`N=3.400`) | `23.1%` | `25.2%` | `25.2%` | **`31.4%`** (`+8.2%`) | **`11.4%`** | **`12.4%`** |

### 6.2. Đối ngẫu phổ `3.13%` vs `498.8×` và Cận né tránh bằng Làm dịu đuôi (Spectral Tail-Damping)
Tính trực tiếp trị riêng `λ_k = 1 / ‖W[:, k]‖₂²` từ ma trận gốc `W_spat` và `W_temp` của STALL (kiểm tra trực giao `max_err = 3.58 × 10⁻⁶`) cho thấy sự mất cân xứng cực đoan (Hình 4a):
- **Nhánh Spatial (`W_spat`):** `PC 1–64` mang **`41.51%`** tổng phương sai DINOv3 gốc (`1.0×`), trong khi **`PC 769–1024` chỉ mang vỏn vẹn `3.13%` phương sai gốc nhưng bị khuếch đại trọng số lên tới `498.8×`**!
- **Nhánh Temporal (`W_temp`):** `PC 769–1023` chỉ chiếm **`6.63%`** phương sai sai phân chuẩn hóa nhưng bị khuếch đại **`17.5×`**.

Hệ quả trực tiếp là một cận né tránh cực kỳ mong manh trong không gian đặc trưng DINOv3 gốc: nếu làm dịu các thành phần đuôi `V_tail` của `W_spat` theo hệ số `α` về tâm VATEX (`x' = x − (1 − α)(x − μ_spat) V_tail V_tail^T`) trên toàn bộ **3.400 clip Sora + VEO3**:

| Không gian con đuôi tác động | Hệ số `α` | Sai lệch L2 tương đối (`%`) | **Cosine Similarity gốc** | Trung vị `final` (`S` / `T`) | **AI FNR @ `0.0903`** | **AI FNR @ `0.1638`** | Vượt trung vị MSVD (`≥ 0.240`) | **ROC AUC vs. MSVD (`S` / `T`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Gốc (Baseline)* | `1.00` | `0.00%` | `1.0000` | `0.032` (`0.014` / `0.040`) | `23.1%` | `12.1%` | `6.4%` | `0.8525` (`0.840` / `0.820`) |
| `PC 897–1024` *(128 chiều)* | `0.50` | `8.64%` | **`0.9961`** | `0.093` (`0.028` / `0.140`) | **`50.9%`** | `30.8%` | `18.8%` | **`0.7158`** (`0.777` / `0.636`) |
| **`PC 769–1024`** *(256 chiều)* | **`0.50`** | `14.28%` | **`0.9896`** | `0.200` (`0.057` / `0.317`) | **`77.4%`** | **`57.3%`** | **`41.5%`** | **`0.5545`** (`0.693` / **`0.441`**) |
| **`PC 769–1024`** *(256 chiều)* | `0.00` | `28.56%` | `0.9566` | `0.326` (`0.104` / `0.522`) | **`95.8%`** | **`82.4%`** | **`66.3%`** | **`0.4006`** (`0.600` / `0.268`) |
| `PC 513–1024` *(512 chiều)* | `0.50` | `24.63%` | `0.9711` | `0.471` (`0.230` / `0.700`) | **`98.2%`** | **`90.9%`** | **`82.7%`** | **`0.2752`** (`0.433` / `0.195`) |
| `PC 513–1024` *(512 chiều)* | `0.25` | `36.94%` | `0.9288` | `0.745` (`0.553` / `0.964`) | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`0.0664`** (`0.204` / `0.023`) |

> [!NOTE]
> **Hiệu ứng lan truyền chéo sang nhánh Temporal:** Dù phép làm dịu chỉ tác động lên không gian con đuôi của `W_spat`, **Temporal AUC sụp đổ thậm chí nhanh hơn Spatial AUC** (`0.820 → 0.441` ở `cos = 0.9896` và `0.268` ở `α = 0.0`). Lý do: sai phân `x_{t+1} − x_t` bị triệt tiêu dao động nhiễu cao tần nằm trong `PC 769–1024`, khiến vectơ chuyển động sau chuẩn hóa L2 trở nên cực kỳ sát tâm phân phối `W_temp` của VATEX.

![Hình 4: Đối ngẫu phổ 3.1% vs 498.8x và mô phỏng hộp trắng làm dịu đuôi phổ đánh sập STALL](reports/figures/branch2_fig4_spectral_duality_and_perturbation.png)

---

## 7. Tổng hợp Thống nhất Nhánh 1 & Nhánh 2 (Unified Failure Taxonomy)

Kết nối [B1_Report.md](B1_Report.md) và `B2_Report.md`, cả hai chiều thất bại trái ngược của STALL đều xuất phát từ **một căn nguyên toán học duy nhất**: cơ chế lọc ngoại lai tuyến tính dựa trên **phần đuôi `3.13%` phương sai gốc (`PC 769–1024`, khuếch đại `498.8×`)** của tập VATEX đóng băng, kết hợp phép gộp `0.5(S+T)` và việc chuẩn hóa L2 xóa biên độ chuyển động:

| Chiều thất bại | Biểu hiện định lượng cốt lõi | Cơ chế toán học hộp trắng | Hàm ý thiết kế cho bộ phát hiện thế hệ sau |
| :--- | :--- | :--- | :--- |
| **Nhánh 1 (`Real → AI` FP)** *(453 clip thật, 5 miền)* | Nội soi **`100.0%` FPR** (`AUC = 0.306`); Phản chiếu nước **`84.4%` FPR** (`AUC = 0.538`); Dưới nước **`47.7%` FPR** (`S_AUC = 0.436`), giữ vững cả khi cố định HD `≥ 720p` và đủ sáng `luma ≥ 90` (`F = 37.08, p < 10⁻¹⁶`). | Quang học phi-VATEX (tán xạ nước, gợn sóng, đèn nội soi) kích nổ phần đuôi `3.13%` phương sai (`PC 769–1024 = 2.39–2.92`, `ρ = -0.9744`). Mọi dải PCA đơn lẻ đều có `AUC ≤ 0.504` trên nhóm quang học. | Không thể giả định một Gaussian VATEX duy nhất đại diện cho "mọi video thật"; cần hiệu chuẩn đa miền (mixture-of-domains) hoặc chuẩn hóa điều tiết trị riêng (shrinkage/Ledoit–Wolf) để chặn hệ số `498.8×`. |
| **Nhánh 2 (`AI → Real` FN)** *(27.773 clip AI, 12 mô hình)* | Tại `10%` Real FPR: **`48.9%` Sora**, **`41.6%` VEO3**, **`47.8%` VideoFeedback** lọt lưới (`62.4%` Frontier lọt ở `5%` FPR). **`47.6%` VEO3 lọt lưới** là Loại A (`S < 5%` được Temporal che). | (1) `0.5(S+T)` tạo mặt nạ che lỗi Spatial, nhưng gộp AND rơi vào Bẫy Pareto; (2) AI lọt mạnh bắt chước trọn 6 dải VATEX; (3) Làm dịu 50% đuôi `PC 769–1024` (`cos = 0.990`) đẩy FNR lên **`77.4%`** (`AUC = 0.555`); (4) Chuẩn hóa L2 xóa bỏ `med_step_norm`, `dir_coherence`, `step_norm_cv`. | Bổ sung các đặc trưng động học không chuẩn hóa biên độ (`‖Δ_t‖`, độ mượt đa bước `cos(u_t, u_{t+1})`, độ đều nhịp `CV`) — vốn vẫn đạt **AUC tồn dư `0.60–0.69`** trên chính nhóm Sora/VEO3 đã lọt STALL — và tránh dựa đơn độc vào đuôi phương sai cực nhỏ dễ bị làm dịu. |

**Tài nguyên & Dữ liệu tái lập Nhánh 2:**
- **Toàn bộ số liệu kiểm định JSON:** [reports/data/branch2_full_statistics.json](reports/data/branch2_full_statistics.json)
- **Bảng chi tiết 5.098 clip ComGenVid CSV:** [reports/data/branch2_comgenvid_detailed.csv](reports/data/branch2_comgenvid_detailed.csv)
- **Báo cáo Nhánh 1 liên kết:** [B1_Report.md](B1_Report.md)
- **Trích dẫn gốc:** Ben-Hayun et al., *"Training-free Detection of Generated Videos via Spatial-Temporal Likelihoods"*, CVPR 2026 (`arXiv:2603.15026`).
