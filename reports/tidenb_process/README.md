# Báo cáo quá trình: từ STALL đến TideNB

- `report/main.pdf`: báo cáo (LaTeX, định dạng CVPR, tiếng Việt). `report/main.tex` là bản nguồn, các hình và bảng nằm trong `report/tex/`, ảnh trong `report/figs/`.
- `report/NGUON_SO_LIEU.md`: mỗi số trong báo cáo lấy từ file nào, và tên mỗi phương pháp trong script (TideNB có khóa `TideNB-K`).
- `scripts/`: các script tính mọi số và dữ liệu hình. `cache/*.log` là nhật ký chạy, `figdata/` là dữ liệu hình và bảng. `s15_final_report.py` in mọi số theo bố cục của báo cáo vào `cache/s15.log`.
- `kaggle_backbones/`: notebook Kaggle chạy STALL với DINOv3, ResNet-18 và MobileNetV3 (bản dựng lại cho hai backbone sau), và các file kết quả của nó.
- Hàm chấm TideNB đóng gói riêng ở `tidenb_k/` (gốc repo), kèm test.

## Dựng lại PDF

Trong `report/`:

    pdflatex main
    bibtex main
    pdflatex main
    pdflatex main
    pdflatex main

Lượt `pdflatex` cuối điền số trang sau mỗi tài liệu tham khảo.

Cần MiKTeX hoặc TeX Live có các gói `vietnam`, `tikz`, `pgfplots`, `algorithmicx`. Hình và bảng đọc dữ liệu trong `../figdata/`.

## Chạy lại các script

Cần Python 3 với NumPy và Pillow; `s07` và `s13` cần thêm `ffmpeg` và `ffprobe`. Chạy từ thư mục này với `python -X utf8 scripts/<tên>.py`, theo thứ tự ghi trong `report/NGUON_SO_LIEU.md` (`s15` chạy cuối).

- Embedding không có trong git. Đặt biến `STALL_DATA_ROOT` tới bản làm việc có `embeddings_2s/`, `embeddings_1s/`, `stall_pnb_research/kaggle_results/` và `stall_pnb_research/cache_local/cgv_2s.npz` (mặc định là gốc repo).
- Tham số cố định của hiệu TIDE nằm sẵn trong `tidenb/` (hoặc đặt biến `TIDENB_DIR`). TIDE-L24 (cho `s12`) ở nhánh `TideCoreDinoL24`; lấy về gốc repo bằng `git archive 2c3d2a3a tide_l24 | tar -x`, hoặc đặt biến `TIDEL24_DIR`.
- Các file `.npz` lớn không đưa lên git: bộ đệm đặc trưng `cache/feat/`, `cache/motion.npz`, `cache/s12_energies.npz`, `figdata/scores.npz`, `figdata/inherit_scores.npz`. Chạy lại `s01`, `s01b`, `s12`, `s02` để sinh lại.
- 15 video DeepAction đã xem không đưa lên git. Chúng lấy từ bộ `faridlab/deepaction_v1` trên Hugging Face (video giả theo giấy phép CC BY 4.0, video thật theo giấy phép của Pexels); `s13` nhận thư mục chứa chúng làm tham số đầu tiên.
- Notebook trong `kaggle_backbones/` chạy trên Kaggle với GPU; các file `macro.csv`, `per_generator.csv` và `paper_table2_reference.csv` là kết quả của nó, `s15` đọc chúng.
