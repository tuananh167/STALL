# Nguồn số liệu của báo cáo `main.tex`

Mỗi dòng ghi một mục của báo cáo, các số trong mục đó, và file sinh ra chúng.
Script nằm trong `reports/tidenb_process/scripts/`, nhật ký trong `reports/tidenb_process/cache/`, dữ liệu hình và bảng trong `reports/tidenb_process/figdata/`.
Chạy lại theo thứ tự (dùng `python -X utf8`): `s01_features.py`, `s01b_motion.py`, `s12_inherit.py`, `s02_eval.py`, `s03_failures.py`, `s04_figdata.py`, `s05_deepaction_pairs.py`, `s06_plotdata.py`, `s07_demo_clips.py`, `s08_checks.py`, `s09_parity.py`, `s10_bank_geometry.py`, `s11_deepaction_pick.py`, `s13_deepaction_frames.py`, `s14_parity_k.py`. Log của `s12_inherit.py` là `cache/s12_all.log`.

## Bước 1: chọn bài gốc và dựng lại

| Mục | Số liệu | Nguồn |
|---|---|---|
| 1.1, Bảng 1 | AEROBLADE, RIGID, ZED (có dấu *) | số bài STALL báo cáo; chúng tôi không chạy lại |
| 1.1, Bảng 1 | D3: 0.539 / 0.713 / 0.735 | `reports/paper_hardnb/rev_d3.log`, `rev_d3_pergen.csv` |
| 1.1, Bảng 1; 1.6, Bảng 3 | STALL, HardNB, TideNB, TIDE-L24 theo bộ | `figdata/macro.csv`, `cache/s12_all.log`, `cache/s04.log` |
| 1.2 | lý do chọn STALL | lời của tác giả (AI phát triển, watermark bị xóa thì cần cách khác để phân biệt) |
| 1.2 | nhánh `codex/tidenb` commit 6b778cd5; nhánh `TideCoreDinoL24` commit 2c3d2a3a | `git log` của hai nhánh |
| 1.4 | 0.047 trong 0.060 nhờ chọn dải | bài HardNB (`reports/paper_hardnb/main.tex`) |
| 1.4 | 73.54 và 69.68 | README của nhánh `codex/tidenb` (`tidenb/README.md`) |
| 1.4 | TIDE-L24: 701 clip Ledoit-Wolf, $m = 0.514$, $\sigma = 0.377$, 176 clip | `tide_l24/README.md`, `tide_l24/tide_l24_params_meta.json` của nhánh `TideCoreDinoL24` |
| 1.5, Bảng 2 | số video mỗi bộ, cách lấy clip | bài HardNB (`reports/paper_hardnb/main.tex`) |
| 1.5 | "bốn bộ mới không mù" | bài HardNB, câu về bản dải trơn cũ (0.733 và 0.734) |
| 1.6 | sai khác bank 4.4e-16 | `cache/s06.log` |
| 1.6 | sai khác với code TideNB 2.9e-8 trên 6 286 clip (cả HardNB khi α = 0) | `scripts/s09_parity.py`, `cache/s09.log` |
| 1.6 | TideNB − HardNB +0.030 [0.028, 0.032]; 35/35, nhỏ nhất 0.003 (SoRA-Clip), lớn nhất 0.067 | `figdata/bootstrap.csv`, `cache/s08.log` |
| 1.6 | TIDE-L24 0.818; thấp hơn HardNB ở 6/7 bộ; cao hơn TideNB ở 4 generator | `cache/s12_all.log` (cột `wins/TideNB`), `figdata/per_generator.csv` |
| 1.6, Bảng 3 | R@1% 11.1 / 26.5 / 48.2 / 36.0 | `figdata/macro.csv`, `cache/s04.log` |

## Bước 2: trường hợp lỗi

| Mục | Số liệu | Nguồn |
|---|---|---|
| 2.1, Bảng 4 | AUROC từng generator và từng năng lượng $H, T, H_t, T_t$ | `figdata/per_generator.csv`, `figdata/failure_per_generator.csv`, `cache/s08.log` (danh sách generator yếu nhất) |
| 2.1 | một nhánh: 0.801 / 0.849 / 0.862 / 0.789 / 0.861 | `figdata/macro.csv` (dòng `HardNB_spat`, `TideNB_spat`, `TIDE_spat_only`, `HardNB_temp`, `TIDE_temp_only`) |
| 2.2, Hình 4 | $\log r_k$ từng trục | `figdata/ratio_spatial.dat`, `figdata/ratio_temporal.dat` (từ `s03_failures.py`) |
| 2.2 | 0.82 / 0.83; trung bình nhân 2.12 và 1.45; 1.15 / 1.10; T: 0.85 / 1.06 | `figdata/failure_per_generator.csv`, `cache/s03.log` |
| 2.3, Hình 5a,b | tỉ lệ $T$ so với $H$, $T_t$ so với $H_t$ (35/35; 5.72 và 2.12; 2.14 và 1.45) | `figdata/ratio_scatter.dat`, `cache/s03.log` |
| 2.3, Hình 5c,d | 16 trong 120, 12 trong 73; 2.79 và 1.46; 1.95 và 1.30; Spearman 0.194 / 0.284 (dương ở 35/35 và 34/35) | `figdata/bankdir_spatial.dat`, `figdata/bankdir_temporal.dat`, `cache/s03.log` |
| 2.3 | trị riêng lớn nhất 0.133 / 0.129; 22.2% và 11.7%; 11.1% và 7.1% (nên khoảng 78% và 89% nằm ngoài dải); cos 0.127 / 0.138 | `scripts/s10_bank_geometry.py`, `cache/s10.log` |
| 2.3 | bank $\tilde d_i$ trùng `D_temporal_full` (9.5e-16) | `cache/s14.log` (dòng đầu) |
| 2.3 | một nhánh với bank trên cả không gian: 0.871 so với 0.862; 0.886 so với 0.861 | `figdata/macro.csv` (dòng `TIDEfull_spat_only`, `TIDE_spat_only`, `TIDEfull_temp_only`, `TIDE_temp_only`) |
| 2.4, Hình 6 | 11 clip mẫu, phân vị điểm và phân vị chuyển động | `figdata/demo_clips.csv`, `cache/s07.log`; khung hình trong `report/figs/demo/` |
| 2.4 | mô tả bằng mắt các clip mẫu | xem trực tiếp 11 dải khung hình trong `report/figs/demo/` |
| 2.4, Hình 7, đoạn "Các clip DeepAction đã tải về" | cách chọn tám clip; ít nhất 91% clip thật; phân vị chuyển động 0.68 đến 1.00, 0.35 và 0.00; clip thật 0.21, 0.52, 0.68, 0.95 | `scripts/s11_deepaction_pick.py`, `cache/s11.log`, `figdata/deepaction_picks.csv`; prompt lấy từ `captions.csv` của bộ `faridlab/deepaction_v1` trên Hugging Face |
| 2.4, Hình 7 | mô tả bằng mắt 15 clip DeepAction | xem trực tiếp các dải khung hình trong `report/figs/deepaction/` (từ `s13_deepaction_frames.py`, `cache/s13.log`) |
| 2.4, Hình 8a | bước trung vị 3.85 / 2.64 / 4.01; 2.60 / 2.29 / 3.08; độ trôi 7.38 / 5.05 | `figdata/motion_groups_tidenb.dat`, `cache/s08.log` |
| 2.4 | độ giật khoảng 1.6, độ nhất quán −0.19 đến −0.29, không có khung đứng yên | `cache/s03.log` |
| 2.4 | AUROC chỉ dùng chuyển động 0.599; tương quan +0.31 | `cache/s08.log` |
| 2.4, Hình 8c | Spearman điểm–bước trong clip thật: −0.32 (HardNB, từ −0.23 đến −0.42), −0.28 (STALL), −0.31 (TideNB) | `cache/s04.log`, `figdata/motion_corr.csv`, `figdata/motion_corr.dat` |
| 2.4, Hình 8b | cặp DeepAction: 75.5% và 45%; 57.1 / 37.7; 58.2 / 26.7; tương quan +0.18 đến +0.41 | `figdata/deepaction_pairs.csv`, `figdata/deepaction_pairs2.dat`, `cache/s05.log` |
| 2.5 | AEGIS nén lại (CRF 23, 28, 35) | `figdata/crf.dat`, `cache/s04.log` |
| 2.6 | độ lệch giữa nguồn thật 0.122 / 0.097 / 0.095; cặp AEGIS-dvf | `figdata/real_shift.csv`, `cache/s02.log` |

## Bước 3: giả thuyết

| Mục | Số liệu | Nguồn |
|---|---|---|
| 3.1, Bảng 6 | thành phần của từng phương pháp | `scripts/methods.py`, `scripts/s12_inherit.py` (hàm `scores`), README của `tide_l24` |
| 3.1 | $\alpha = 0.5$ cố định | `tidenb/tide_nb.py` (giá trị mặc định của `score_batch`) |
| 3.2, 3.3, 3.4, Thuật toán 1 | công thức ý tưởng 1, ý tưởng 2, TideNB-K | `scripts/s12_inherit.py` (hàm `scores`), `scripts/methods.py` (hàm `k_family`), `tidenb_k/tide_nb_k.py` |
| 3.5 | seed bank ngẫu nhiên 20261231 | `scripts/methods.py`, hàm `random_banks` và `random_banks_full` |

## Bước 4: thí nghiệm

| Mục | Số liệu | Nguồn |
|---|---|---|
| 4.1 | điểm tính lại khớp bước 2 (3.2e-8) | `cache/s12_all.log` (dòng `largest difference with step 2 scores`) |
| 4.1 | gói `tidenb_k` khớp điểm TideNB-K của báo cáo (1.55e-8 trên 6 286 clip) | `scripts/s14_parity_k.py`, `cache/s14.log` |
| 4.2, Bảng 7 và 8 | AUROC và R@1% theo bộ | `figdata/macro.csv`, `figdata/tables.tex`, `cache/s12_all.log` |
| 4.2 | Pika: R@1% 32.0 / 66.4 / 80.0 | `figdata/per_generator.csv` (VF, Pika, cột `r1`) |
| 4.3, Bảng 9 | khoảng tin cậy bootstrap | `figdata/bootstrap.csv`, `cache/s02.log` |
| 4.3 | số generator thắng, nhỏ nhất, lớn nhất | `cache/s08.log` (các dòng `wins`) |
| 4.3 | TideNB-K so với HardNB: ltxvideo 0.112, hunyuanvideo 0.103, ModelScope 0.103, RunwayML 0.096 | `figdata/per_generator.csv` |
| 4.3 | TideNB-K so với TIDE-L24: +0.073, thắng 34/35, WildScrape 0.8194 so với 0.8185 | `figdata/macro.csv`, `figdata/per_generator.csv` |
| 4.3, Hình 10 | AUROC từng generator | `figdata/pergen_auc.dat` |
| 4.4, Bảng 10 | bank ngẫu nhiên, bank đối chứng, biến thể toàn không gian | `figdata/macro.csv` (dòng `rand*_TideNB`, `rand*_TideNB-K`, `TideNB_spatctrl`, `TideNB-K_spatctrl`, `TideNB_fullspace`) |
| 4.4 | bank $\delta^S$ − bank TIDE: −0.011, thắng 3/35 | `figdata/bootstrap.csv` (dòng `TideNB-K_spatctrl`), `figdata/per_generator.csv` |
| 4.4 | AEGIS và ba mức nén: 0.767 / 0.763; 0.743 / 0.737; 0.702 / 0.692; 0.634 / 0.632 | `figdata/macro.csv` (nhóm `AEGIS`, `AEGIScrf23/28/35`) |
| 4.4, Bảng 11 | từng nhánh riêng | `figdata/macro.csv` (dòng `HardNB_spat`, `TideNB_spat`, `K_spat`, `TIDE_spat_only`, `TIDEfull_spat_only`, `HardNB_temp`, `Q_temp`, `K_temp`, `TIDE_temp_only`, `TIDEfull_temp_only`) |
| 4.4 | +0.005 [0.003, 0.008] và [−0.001, 0.011]; +0.075 [0.071, 0.079]; 0.808; 0.874 | `figdata/bootstrap.csv` (dòng `K_spat`, `K_temp`), `figdata/macro.csv` (dòng `K_temp`, `HardNB+TIDEfull_temp`) |
| 4.5, Hình 11a,b | quét α, R@1% | `figdata/alpha.dat`, `figdata/macro.csv` (dòng `Kalpha*`) |
| 4.5, Hình 11c | nén lại | `figdata/crf.dat`, `cache/s04.log` |
| 4.5 | nhánh thời gian trên AEGIS: 0.749 → 0.591 (TideNB-K), 0.718 → 0.607 (ý tưởng 1) | `figdata/macro.csv` (dòng `K_temp`, `Q_temp`) |
| 4.6, Hình 12a | AUROC trong ba nhóm chuyển động | `cache/s04.log`, `figdata/motion_tercile.dat`, `figdata/motion_strata.csv` |
| 4.6 | Spearman −0.322 / −0.322 / −0.313 | `cache/s04.log` (dòng `mean`) |
| 4.6, Hình 12c | độ lệch giữa nguồn thật 0.0985 / 0.0947 / 0.0973 | `cache/s02.log`, `figdata/real_shift.csv` |
| 4.6, Hình 12b | cặp DeepAction: 0.450 → 0.495; 0.480 → 0.510; 0.612 / 0.457; 0.600 / 0.400 | `figdata/deepaction_pairs2.dat`, `cache/s05.log` |
| 4.6 | CogVideoX-5B 0.455, Veo 0.492 | `cache/s08.log` (danh sách generator yếu nhất), `figdata/per_generator.csv` |
| 4.7, Bảng 12 | P1: Spearman −0.32; 0.014 và 0.017; mức tăng từng generator | `cache/s08.log` |
| 4.7 | P3: 0.027 so với 0.016 + 0.004 | `figdata/bootstrap.csv`, `cache/s12_all.log` |

## Phụ lục

| Mục | Nguồn |
|---|---|
| Bảng 13 (35 generator) | `report/tex/tab_pergen.tex` (sinh bởi `s04_figdata.py`, đọc vào `main.tex` bằng `\inputrows`) |
| Chi tiết cài đặt | `scripts/common.py` (EPS = 1e-8, DIFF_FLOOR = 1e-6), `scripts/methods.py` (seed 20261231), `tide_l24/tide_l24_params_meta.json` (SHA-256 `e8f886a0…`) |
| Mã nguồn | `tidenb_k/` (gói TideNB-K), `scripts/` (các script trên) |
