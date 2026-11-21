# Báo cáo thông số hiệu suất GPU

- **Thời điểm kiểm tra:** 2026-11-21 12:00 (+07:00)

## 1. GPU rời — NVIDIA GeForce RTX 4060 Laptop GPU

| Nhóm thông số | Chỉ số | Giá trị đo được |
| :--- | :--- | :--- |
| **Driver & Compute** | Driver / KMD Version | `610.78` (`32.0.16.1078`, ngày `12/07/2026`) |
| | CUDA Version | `13.3` |
| | vBIOS | `95.07.16.80.75` |
| **Bộ nhớ (VRAM)** | Tổng VRAM | `8188 MiB` (~8 GB) |
| | Đang dùng / Trống / Hệ thống giữ | `2677 MiB` / `5280 MiB` / `232 MiB` |
| | BAR1 (Resizable BAR) | `8192 MiB` (Resizable BAR đang bật đầy đủ) |
| **Công suất (TGP)** | Default Power Limit | `80.00 W` |
| | Current Power Limit | `85.00 W` |
| | Max Power Limit (với Dynamic Boost) | `105.00 W` |
| | Tiêu thụ hiện tại | `7.36–7.84 W` (tải nhẹ) |
| **Xung nhịp (Clocks)** | Graphics / SM Clock (hiện tại / tối đa) | `435–495 MHz` / `3105 MHz` |
| | Memory Clock (hiện tại / tối đa) | `810 MHz` / `8001 MHz` (`16 Gbps` hiệu dụng) |
| | Video Clock (hiện tại / tối đa) | `765 MHz` / `2415 MHz` |
| **Giao tiếp PCIe** | Hiện tại / Tối đa | `PCIe Gen 2 x8` (tiết kiệm điện) / `PCIe Gen 4 x8` |
| **Nhiệt độ & Ngưỡng nhiệt** | Nhiệt độ hiện tại | `53 °C` (còn dư `22 °C` tới ngưỡng trần) |
| | Ngưỡng mục tiêu (Target / Max Operating) | `75 °C` |
| | Ngưỡng giảm xung nhiệt (`Slowdown`) / Ngắt (`Shutdown`) | `77 °C` (`-2 °C` T.Limit) / `80 °C` (`-5 °C` T.Limit) |
| **Tải & Giới hạn xung** | Performance State | `P5` (tải nhẹ / nhàn rỗi) |
| | Mức sử dụng GPU / Memory / Enc-Dec | `20–25%` (TB `22%`, đỉnh `53%`) / `13%` / `0%` |
| | Bóp xung (Throttle hiện tại) | Không (`Idle` active; Thermal/Power Cap: `Not Active`) |
| | Bộ đếm tích lũy Thermal / SW Power Cap | Thermal: `0 µs` / SW Power Cap: `0.60 s` (`603,451 µs`) |

---

## 2. GPU tích hợp (iGPU) — Intel(R) UHD Graphics

| Chỉ số | Giá trị đo được |
| :--- | :--- |
| Driver Version | `32.0.101.5768` (ngày `24/07/2024`) |
| Tần số quét xuất hình | `144 Hz` |
| Trạng thái | `OK` |

---

## 3. Nhận xét các điểm ảnh hưởng trực tiếp tới hiệu suất

- **TGP 80W–105W (tối ưu cho RTX 4060 Laptop):** Kiến trúc Ada Lovelace trên RTX 4060 Laptop gần như đạt hiệu năng đỉnh quanh `100–105 W`, không bị giới hạn công suất thấp như các bản `45–65 W`.
- **Resizable BAR & PCIe:** BAR1 đạt đủ `8192 MiB` và giao tiếp tối đa `PCIe Gen 4 x8`, không bị nghẽn băng thông.
- **Ngưỡng nhiệt mục tiêu `75 °C` khá thấp:** `GPU Target Temperature` được thiết lập ở `75 °C` (bắt đầu thermal slowdown quanh `77 °C`, sớm hơn ngưỡng `87 °C` mặc định của NVIDIA). Khi tải nặng, nếu nhiệt chạm `75 °C`, GPU sẽ giảm xung boost sớm để giữ nhiệt độ.
- **Driver iGPU Intel cũ (`07/2024`):** Do màn hình `144 Hz` xuất hình qua iGPU (Optimus), cập nhật driver Intel UHD mới hơn có thể cải thiện độ ổn định và frame pacing khi chuyển tải giữa iGPU và RTX 4060.
