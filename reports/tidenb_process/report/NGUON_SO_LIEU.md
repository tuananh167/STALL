# Nguồn số liệu của báo cáo `main.tex`

Mỗi dòng ghi một mục của báo cáo, các số trong mục đó, và file sinh ra chúng. Bảng và hình được gọi theo nhãn LaTeX (`tab:...`, `fig:...`).
Script nằm trong `reports/tidenb_process/scripts/`, nhật ký trong `reports/tidenb_process/cache/`, dữ liệu hình và bảng trong `reports/tidenb_process/figdata/`.
Chạy lại theo thứ tự (dùng `python -X utf8`): `s01_features.py`, `s01b_motion.py`, `s12_inherit.py`, `s02_eval.py`, `s03_failures.py`, `s04_figdata.py`, `s05_deepaction_pairs.py`, `s06_plotdata.py`, `s07_demo_clips.py`, `s08_checks.py`, `s09_parity.py`, `s10_bank_geometry.py`, `s11_deepaction_pick.py`, `s13_deepaction_frames.py`, `s14_parity_k.py`, `s15_final_report.py`. Log của `s12_inherit.py` là `cache/s12_all.log`.

Hầu hết số trong báo cáo đọc từ `cache/s15.log`; "§n" dưới đây là mục thứ n của log đó.

## Tên phương pháp trong script

| Trong báo cáo | Khóa trong script và `figdata/macro.csv` |
|---|---|
| STALL, HardNB, TIDE-L24 | `STALL`, `HardNB`, `TIDE-L24` |
| TideNB | `TideNB-K` (cột `TideNBK` trong file `.dat`) |
| chỉ không gian (HardNB với hướng TIDE ở nhánh không gian) | `Idea2` |
| chỉ thời gian (HardNB với hướng TIDE ở nhánh thời gian) | `HardNB+TIDEfull_temp` |
| Đ1: 120 hướng ngẫu nhiên | `rand0_TideNB-K` đến `rand4_TideNB-K` |
| Đ2: bank $\delta^{S}$ | `TideNB-K_spatctrl` |
| Đ3: hướng TIDE cắt về dải | `Idea1` |
| quét $\alpha$ | `Kalpha0.00` đến `Kalpha1.00` |
| năng lượng một nhánh: $H$, $\frac12H+\frac12\tilde T$, $\tilde T$ | `HardNB_spat`, `K_spat`, `TIDEfull_spat_only` |
| năng lượng một nhánh: $H_t$, $\frac12H_t+\frac12\tilde T_t$, $\tilde T_t$ | `HardNB_temp`, `K_temp`, `TIDEfull_temp_only` |
| nhánh thời gian với hướng cắt về dải | `Q_temp` |

Khóa `TideNB` (không có `-K`) trong vài log và file cũ là một biến thể trung gian; báo cáo không dùng nó.

## Bước 1: chọn bài gốc và dựng lại STALL

| Mục | Số liệu | Nguồn |
|---|---|---|
| `tab:survey` | AEROBLADE, RIGID, ZED (có dấu *) | số bài STALL báo cáo; chúng tôi không chạy lại |
| `tab:survey` | D3: 0.539 / 0.713 / 0.735 | `reports/paper_hardnb/rev_d3.log`, `rev_d3_pergen.csv` |
| `tab:survey`, `tab:repro` | STALL theo bộ, 3 bộ STALL, 4 bộ mới, cả 35; R@1% 11.1 | §1; `figdata/macro.csv` |
| Chọn bài gốc | lý do chọn STALL | lời của tác giả (AI phát triển, watermark bị xóa thì cần cách khác để phân biệt) |
| `tab:data`, cách lấy clip | số video mỗi bộ, cửa sổ 1 giây, 2 000 clip MSR-VTT | bài HardNB (`reports/paper_hardnb/main.tex`) |
| Dữ liệu và cách đo | "bốn bộ mới không mù" | bài HardNB, câu về bản dải trơn cũ |
| `tab:backbones`, đoạn backbone | DINOv3 / ResNet-18 / MobileNetV3 theo bộ; 0.812 / 0.757 / 0.818 so với 0.81 / 0.79 / 0.82; sai khác cột DINOv3 1.1e-16; ResNet-18 trên CogVideoX-5B 0.586 và Veo 0.670 | §12; `kaggle_backbones/macro.csv`, `kaggle_backbones/per_generator.csv`, `kaggle_backbones/paper_table2_reference.csv` |
| Đoạn backbone | `IMAGENET1K_V1`, `mobilenetv3_large_100`, phép biến đổi 224, chia cho $\sqrt{\lambda+10^{-5}}$, 33 977 clip VATEX (375 bị loại) | `kaggle_backbones/stall_backbones_vatex.ipynb` và nhật ký của notebook |

## Bước 2: các trường hợp lỗi của STALL

| Mục | Số liệu | Nguồn |
|---|---|---|
| `tab:weak` | 12 generator khó nhất; STALL theo nhánh 0.733 / 0.769, bốn bộ mới 0.602 / 0.702 | §3 |
| `fig:ratio` | $\log r_k$ từng trục | `figdata/ratio_spatial.dat`, `figdata/ratio_temporal.dat` (từ `s03_failures.py`) |
| Tỉ lệ năng lượng trên từng trục | 0.88, 2.12, 1.40; 1.12, 1.45; 33/35; CogVideoX-5B và Veo 0.82 / 0.83, 0.83 / 0.90, 1.15 / 1.10 | §4 |
| `fig:tidedir` a, b | ba cách đo cho từng generator; 5.15 và 1.89; 35/35 và 34/35; CogVideoX-5B và Veo theo hướng TIDE 0.88 / 1.11 | §4; `figdata/final_ratio_slope_spatial.dat`, `figdata/final_ratio_slope_temporal.dat` |
| `fig:tidedir` c, d | 5.8% / 71.7% / 22.2% / 0.3%; 13.2% / 75.7% / 11.1% / 0.0%; 11.7% và 7.1% số trục; cos trung bình 0.059 / 0.055 | §5; `figdata/final_tide_profile.dat` |
| `fig:demo` | 11 clip mẫu, phân vị điểm của bốn phương pháp và phân vị chuyển động | §10; `figdata/demo_clips.csv`, `cache/s07.log`; khung hình trong `report/figs/demo/` |
| `fig:demo`, đoạn "Những clip có sẵn trên máy" | mô tả bằng mắt | xem trực tiếp các dải khung hình trong `report/figs/demo/` |
| `fig:deepaction`, đoạn "Các clip DeepAction đã tải về" | cách chọn tám clip; phân vị điểm STALL và TideNB của clip giả và clip thật; phân vị chuyển động 0.68 đến 1.00, 0.35 và 0.00 | §9; `figdata/final_deepaction_picks.csv`; `scripts/s11_deepaction_pick.py`, `cache/s11.log`; prompt lấy từ `captions.csv` của bộ `faridlab/deepaction_v1` trên Hugging Face |
| `fig:deepaction` | mô tả bằng mắt 15 clip DeepAction | xem trực tiếp các dải khung hình trong `report/figs/deepaction/` (từ `s13_deepaction_frames.py`, `cache/s13.log`) |
| `fig:motion` a, đoạn chuyển động | bước trung vị 3.85 / 2.66 / 3.91 và 2.60 / 2.28 / 3.05; độ trôi 7.38 / 5.02; độ giật khoảng 1.6; độ nhất quán −0.19 đến −0.31; 698 trong 57 765 lượt có bước đứng yên; AUROC chỉ dùng chuyển động 0.599, tương quan +0.24 | §6; `figdata/final_motion_groups_stall.dat` |
| `fig:motion` c | Spearman điểm–bước trong clip thật, STALL −0.28 (−0.39 đến −0.17) | §7; `figdata/final_motion_corr.dat` |
| `fig:motion` b, đoạn DeepAction | 75.5% và 45%; 61.2 / 39.7; 50.9 / 28.9; tương quan +0.26 đến +0.45 | §9; `figdata/final_deepaction_pairs.dat`; `cache/s05.log` |
| Video bị nén lại | STALL 0.607 / 0.598 / 0.586 / 0.551 | §13; `figdata/crf.dat` |
| Lệch giữa các nguồn video thật | 0.122; AEGIS-dvf 0.341 / 0.341 / 0.297 | §8 |

## Bước 3 và 4: HardNB

| Mục | Số liệu | Nguồn |
|---|---|---|
| Phương pháp | dải 901–1020 và 948–1020; 0.047 trong 0.060 | bài HardNB (`reports/paper_hardnb/main.tex`), `scripts/common.py` |
| Thí nghiệm | 0.834; +0.060 [0.056, 0.064]; 31/35; bốn bộ mới +0.057 [0.047, 0.068] | §1, §2, §14; `figdata/final_bootstrap.csv` |
| Thí nghiệm | khớp bài HardNB ở cả bảy bộ (0.911 … 0.635) | §1; bài HardNB |
| Thí nghiệm | R@1% 26.5; lệch nguồn thật 0.097; bốn generator dưới STALL | §1, §8, §2 (dòng `HardNB below STALL at`) |
| Những gì còn lại | $H_t$ so với $H$ ở MoonValley, Sora, WildScrape, kling; nén lại 0.705 → 0.612; ba nhóm chuyển động, tụt 0.029 | §2, §13 |

## Bước 3 và 4: TIDE-L24

| Mục | Số liệu | Nguồn |
|---|---|---|
| Phương pháp | 701 clip Ledoit-Wolf, ma trận chiếu $1024\times120$, $m = 0.514$, $\sigma = 0.377$, 176 clip | `tide_l24/README.md`, `tide_l24/tide_l24_params_meta.json` của nhánh `TideCoreDinoL24` (commit 2c3d2a3a) |
| Thí nghiệm | 0.818; +0.045 [0.037, 0.053], 24/35; bốn bộ mới +0.025 [0.005, 0.047]; −0.015 [0.007, 0.022] so với HardNB, 14/35 | §1, §2, §14 |
| Thí nghiệm | R@1% 36.0; Pika 10.0 / 32.0 / 46.3 | §1, §2 (dòng `Pika R@1%`) |
| Thí nghiệm | 11 generator dưới STALL (CGV Sora 0.753 so với 0.840); CogVideoX-5B 0.381; chênh với HardNB theo bộ; 9/10 generator GenVideo; ModelScope, Sora, WildScrape | §2 |
| Thí nghiệm | ba nhóm chuyển động 0.805 / 0.810 / 0.812; CogVideoX-5B 0.367 / 0.404; nén lại 0.683 → 0.618; Spearman −0.32; lệch 0.100 | §13, §9, §7, §8 |

## Bước 3 và 4: TideNB

| Mục | Số liệu | Nguồn |
|---|---|---|
| Hiệu TIDE | 120 clip Kinetics-400, VAE Wan2.1, DINOv3 tầng 24 | `tidenb/decoder_deltas_l24.npz` của nhánh `codex/tidenb` (commit 6b778cd5) |
| `tab:components`, công thức, `alg:tidenb` | thành phần của từng phương pháp, công thức TideNB | `scripts/methods.py`, `scripts/s12_inherit.py`, `tidenb_k/tide_nb_k.py` |
| Phương pháp | $\alpha = 0.5$ cố định từ trước | `tidenb/tide_nb.py` (giá trị mặc định của `score_batch`) |
| Phương pháp | bank $\tilde D$ trùng `D_temporal_full` (9.5e-16) | `cache/s14.log` (dòng đầu) |
| Kết quả chính, `tab:main`, `tab:r1` | AUROC và R@1% theo bộ và nhóm; Pika 80.0 | §1, §2 |
| Kết quả chính | gói `tidenb_k` khớp điểm báo cáo, 1.55e-8 trên 6 286 clip (toàn bộ ComGenVID và DeepAction, Crafter của GenVideo) | `scripts/s14_parity_k.py`, `cache/s14.log` |
| `tab:boot` | khoảng tin cậy và số trận thắng | §14 (`figdata/final_bootstrap.csv`), §2 |
| Khoảng tin cậy và từng generator | nhỏ nhất 0.009 (VideoCrafter2, HardNB 0.988), lớn nhất 0.112 (ltxvideo), hunyuanvideo 0.103, ModelScope 0.103, RunwayML 0.096; WildScrape 0.8194 so với 0.8185; SoRA-Clip 0.022, MoonValley 0.271 | §2; `figdata/final_pergen_auc.dat` |
| `fig:pergen` | AUROC từng generator | `figdata/final_pergen_auc.dat` (§11) |
| `tab:weak_after` | 12 generator khó nhất sau ba phương pháp | §3 |
| `tab:controls`, đối chứng | chỉ không gian 0.868, chỉ thời gian 0.874; hướng ngẫu nhiên 0.820–0.822; $\delta^{S}$ 0.880 (AEGIS 0.767); cắt về dải 0.880 | §1; `figdata/macro.csv` |
| Đối chứng | $\delta^{S}$ ở ba mức nén 0.743 / 0.702 / 0.634 | §13 |
| `tab:branches` | năng lượng một nhánh | §1 (các dòng một nhánh), §3 (STALL theo nhánh) |
| Từng nhánh | +0.054 [0.051, 0.057] và +0.075 [0.071, 0.080] | §14 (dòng `K_spat`, `K_temp`) |
| P4 | Spearman +0.42, 0.092 so với 0.070; −0.12, 0.037 so với 0.042; MoonValley và Sora | §2 (các dòng `gap H - H_t`) |
| `fig:alpha` a, b | quét $\alpha$: AUROC và R@1% | §13; `figdata/alpha.dat` |
| `fig:alpha` c, đoạn nén lại | bốn phương pháp ở bốn mức nén; nhánh thời gian 0.749 → 0.591 và 0.718 → 0.607; bản cắt về dải 0.638 ở CRF 35 | §13; `figdata/crf.dat` |
| `fig:motion_after` a | ba nhóm chuyển động | §13; `figdata/motion_tercile.dat` |
| `fig:motion_after` b, đoạn DeepAction | 0.450 → 0.495; 0.410 → 0.510; 0.612 / 0.457; 0.600 / 0.400; sáu clip bị sót ≤ 0.09 | §9; `figdata/final_deepaction_pairs.dat`, `figdata/final_deepaction_picks.csv` |
| `fig:motion_after` c | lệch giữa nguồn thật 0.1215 / 0.0973 / 0.1001 / 0.0985; AEGIS-dvf so với MSVD 0.287 | §8 |
| Chuyển động | Spearman −0.32 cho HardNB, TIDE-L24, TideNB | §7 |
| `tab:verdict` | tổng hợp từ các dòng trên | §1, §2, §13, §14 |

## Phụ lục

| Mục | Nguồn |
|---|---|
| `tab:pergen` (35 generator, bốn phương pháp) | `report/tex/tab_pergen.tex` (sinh bởi §11 của `s15_final_report.py`, đọc vào `main.tex` bằng `\inputrows`) |
| `tab:bbpergen` (35 generator, ba backbone) | `report/tex/tab_backbones.tex` (sinh bởi §12 của `s15_final_report.py`) |
| Chi tiết cài đặt | `scripts/common.py` (EPS = 1e-8, DIFF_FLOOR = 1e-6), `scripts/methods.py` (seed 20261231), `scripts/s01b_motion.py` (đặc trưng chuyển động), `tide_l24/tide_l24_params_meta.json` (SHA-256 `e8f886a0…`), `kaggle_backbones/stall_backbones_vatex.ipynb` |
| Mã nguồn | `tidenb_k/` (hàm chấm TideNB, khóa `TideNB-K`), `scripts/` (các script trên), `kaggle_backbones/` |
