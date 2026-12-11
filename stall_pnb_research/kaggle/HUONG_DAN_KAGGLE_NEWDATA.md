# Hướng dẫn chạy 4 notebook Kaggle cho các dataset mới

Bốn notebook trích xuất DINOv3 bằng **đúng pipeline STALL chính thức**, rồi chấm B0, $w^{\mathcal N}$, `HardNB`, `SPE`, `SPErel` bằng cùng code đã cho kết quả local ([BaoCao_NormalBundle_DonGian.md](../../BaoCao_NormalBundle_DonGian.md), Mục 7).

| Thứ tự | Notebook | Nhóm | Dữ liệu (tự tải) | Ước lượng *(chưa đo)* |
|:---:|:---|:---|:---|:---|
| 1 | [NB_K1_GenVideo_SimpleNB.ipynb](NB_K1_GenVideo_SimpleNB.ipynb) | K1 — Tier 2 | GenVideo-Val (ModelScope, 13 GB) + MSR-VTT (Kaggle input) | 2–3 giờ |
| 2 | [NB_K2K3_RealOnly_Gates.ipynb](NB_K2K3_RealOnly_Gates.ipynb) | K2 + K3 — chỉ real | KoNViD-1k (HF mirror) + Kinetics-400 val, nén lại CRF 23/30/38 | ~1 giờ |
| 3 | [NB_K4_AIGVDBench_ContentControlled.ipynb](NB_K4_AIGVDBench_ContentControlled.ipynb) | K4 — kiểm soát nội dung | AIGVDBench: 1000 real + 31 generator × 300 (chỉ tải video được chọn) | 2–3 giờ |
| 4 | [NB_K5_Tier3_Locked_GenBuster_DF26.ipynb](NB_K5_Tier3_Locked_GenBuster_DF26.ipynb) | K5 — **Tier 3, chạy 1 lần, sau cùng** | GenBuster-Bench (2.2 GB) + DF26 (3.6 GB, gated) | ~1 giờ |

| 5 | [NB_K6_Rerun_AEGIS_GenBuster_DeepAction.ipynb](NB_K6_Rerun_AEGIS_GenBuster_DeepAction.ipynb) | Chạy lại notebook tuần (`akitt123/notebookafc1e341cd`) đúng giao thức STALL | AEGIS + nén CRF 23/28/35, GenBuster++, GenBuster-200K-mini, DeepAction — **cùng video** (seed 42) | 5–7 giờ, nên tách 2 phiên bằng công tắc `RUN` ở Cell 3 |

Chạy 1–3 và 5 theo thứ tự bất kỳ. Chỉ chạy 4 **sau khi** đã chốt quy tắc R1/R2 bằng kết quả 1–3.

---

## 1. Chuẩn bị một lần

1. **Checkpoint DINOv3.** Dùng lại Kaggle dataset chứa `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth` mà bạn đã dùng cho các notebook Pillar 1. Notebook tự tìm file này trong `/kaggle/input` và kiểm SHA-256 phải bắt đầu bằng `8aa4cbdd`.
2. **Mốc real tham chiếu.** Upload [`stall_pnb_research/kaggle_upload/ref_reals_2s.npz`](../kaggle_upload/ref_reals_2s.npz) (167 MB) thành một Kaggle Dataset (Datasets → New Dataset). Không bắt buộc, nhưng thiếu file này thì Gate 2 chỉ so được giữa các nguồn real trong cùng notebook.
3. **Token HuggingFace** (bắt buộc cho notebook 4, khuyên dùng cho 2–3 để không bị giới hạn tốc độ tải):
   - Tạo token *read* tại huggingface.co → Settings → Access Tokens.
   - Với DF26: mở trang `huggingface.co/datasets/DF26/DF26`, đăng nhập và bấm chấp nhận điều khoản. Dataset được duyệt tự động.
   - Trong notebook Kaggle: **Add-ons → Secrets → Add** tên `HF_TOKEN`, rồi bật secret đó cho notebook.
4. **Notebook 1:** Add Input dataset MSR-VTT `khoahunhtngng/msrvtt` (giống [docs/download_genvideo.md](../../docs/download_genvideo.md)).

## 2. Mỗi lần chạy

1. Kaggle → **New Notebook → File → Import Notebook**, chọn file `.ipynb`.
2. Settings: **Accelerator = GPU T4 ×1** (hoặc P100), **Internet = On**. Add các Input ở mục 1.
3. **Run All.** Cell 1 ghi 3 file mã nguồn và in SHA-256 kèm `OK` cho từng file. Cell 2 clone STALL chính thức + dinov3 ở SHA đã kiểm định, rồi kiểm tra checkpoint và params (`beede546ca438524`).
4. Nếu phiên bị ngắt: chạy lại **Run All**. Video đã tải và embedding đã trích xuất được bỏ qua, nên notebook chạy tiếp từ chỗ dừng (trong cùng phiên; phiên mới sẽ tải lại).
5. Khi xong: Output panel → tải file `simple_nb_<TÊN>.zip`.

## 3. Gửi lại gì

Chỉ cần file zip ở bước 5. Trong đó có:
- `per_generator.csv`, `macro.csv`, `bootstrap.csv`, `real_shift.csv`, `run_info.json`;
- embedding đã đóng gói `*_emb_2s.npz` / `*_emb_1s.npz` (float16). Có các file này thì sau này có thể thử phương pháp mới ở local mà không phải trích xuất lại.

Riêng notebook 4 có thêm `TIER3_LOCK.json` (thời điểm chạy + hash mã nguồn). Notebook 3 có thêm `aigvd_sampling_plan.json` (danh sách ID đã lấy mẫu).

## 4. Nguồn dữ liệu (đã kiểm tra ngày 2026-12-05)

| Dataset | Nguồn | Đã kiểm tra | Ghi chú |
|:---|:---|:---|:---|
| GenVideo | ModelScope `cccnju/Gen-Video` + Kaggle `khoahunhtngng/msrvtt` | theo `docs/download_genvideo.md` | md5 zip `812e14ee…` được kiểm trong notebook |
| KoNViD-1k | HF `shuoxing/KoNViD_1k_videos` | 1200 mp4, 2.4 GB | bản mirror cộng đồng, không phải trang gốc Konstanz |
| Kinetics-400 val | HF `kiyoonkim/kinetics-400-targz` (`val/part_0`, `part_1`) | 20 phần × ~1.5 GB | notebook Pillar 1 từng dùng nguồn này |
| AIGVDBench | HF `AIGVDBench/AIGVDBench` (378 GB, zip theo generator) | đã thử tải từng video qua HTTP range: OK | zip mã nguồn mở: 20,000 video, tên trùng ID real; zip thương mại: 2,000 video đánh số |
| GenBuster-Bench | HF `l8cv/GenBuster-Bench` (2.2 GB zip) | 3150 video: `id/` (real 1000 + 4 gen), `ood/` (8 gen), `wild/` | |
| DF26 | HF `DF26/DF26` (gated, tự duyệt) | 271 real + 2420 fake, thư mục `fake/<chủ đề>/<generator>/` | real lấy từ OpenVid |

**Không dùng được (tại thời điểm kiểm tra):**
- **MVAD:** HF `mengxuebobo/MVAD` chỉ có video demo.
- **LIVE-VQC:** repo HF rỗng; bản gốc phải gửi form xin quyền.
- **YouTube-UGC:** không có bản tải gọn.
- **GenVidBench:** chỉ có `.rar` rất lớn (real Vript 49 GB) nên không tải chọn lọc được → thay bằng AIGVDBench, cũng có cặp cùng nội dung.

## 5. Lưu ý kỹ thuật

- **Cửa sổ 1 s và 2 s.** Nhiều video mã nguồn mở của AIGVDBench chỉ dài ~1.4–2 s (đã kiểm tra mẫu: HunyuanVideo 1.38 s và 2.04 s, 24 fps). Cửa sổ 2 s sẽ loại hết các video này. Vì vậy notebook 3 và 4 trích xuất **cả 2 s và 1 s**. Notebook 4 đã khai báo trước: kết quả chính là 2 s cho generator có ≥ 50 clip ở 2 s; bảng 1 s phủ mọi generator.
- **Video bị loại.** Pipeline STALL loại video có fps < 8 hoặc ngắn hơn 1 s. Số video bị loại được in ra ở bước đánh chỉ mục, và số clip thực dùng nằm trong `run_info.json`.
- **Ổ đĩa.** Dữ liệu tạm nằm ở `/kaggle/temp`, nếu không ghi được thì `/tmp`. Notebook in dung lượng còn trống sau mỗi bước tải. Notebook 1 cần ~26 GB tạm (zip 13 GB + giải nén).
- **Độ chính xác số.** Trích xuất ở fp32 như STALL gốc; không dùng autocast, để embedding so được trực tiếp với embedding local.
- **Dựng lại notebook** sau khi sửa code: `python stall_pnb_research/kaggle/build_nb_newdata.py`. Builder nhúng byte-exact 3 file nguồn kèm SHA-256 mới. Notebook 4 sẽ **dừng** nếu hash khác bản đã khóa, nên chỉ dựng lại trước khi chạy Tier 3, không phải sau.
