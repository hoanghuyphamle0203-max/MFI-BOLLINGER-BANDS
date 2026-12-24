# 📈 Tối ưu hóa Danh mục Đầu tư: Bollinger Bands + MFI → Top 5 → Minimum Variance

Ứng dụng web tương tác xây dựng bằng **Streamlit**, triển khai trọn vẹn quy trình nghiên cứu định lượng từ notebook `MFI_BB_Top5_MinimumVariance_HOSE_2020_2023.ipynb` trên bộ dữ liệu cổ phiếu sàn **HOSE (2020–2023)** hoặc bất kỳ file CSV dữ liệu giá cổ phiếu nào cùng định dạng.

---

## 🎯 Luồng chiến lược định lượng

1. **Chuẩn hóa & kiểm định dữ liệu:** Hỗ trợ giá điều chỉnh (`adj_open`, `adj_close`) hoặc giá gốc (`open`, `close`), kiểm tra trùng lặp `(date, ticker)`, giá hợp lệ và khối lượng giao dịch (`volume`).
2. **Tính chỉ báo kỹ thuật (không rò rỉ dữ liệu tương lai):**
   - **MFI (Money Flow Index):** Đo lường dòng tiền tích lũy kết hợp biến động giá và khối lượng.
   - **Bollinger Bands (`%B`):** Xác định vị trí tương đối của giá đóng cửa so với dải trên và dải dưới.
3. **Sàng lọc & chấm điểm (cuối mỗi tháng, ngày `T`):**
   - Lọc các mã có `MFI` nằm trong vùng an toàn (mặc định `20 – 80`), `%B > 0.2`, và đủ lịch sử `lookback` phiên để ước lượng hiệp phương sai.
   - Chấm điểm theo xếp hạng phân vị tương đối (*percentile rank*):
     $$\text{Score} = w_{\text{MFI}} \times \text{Rank}_{\text{MFI}} + (1 - w_{\text{MFI}}) \times \text{Rank}_{\%B}$$
   - Chọn tối đa **Top 5** mã có điểm cao nhất (có thể tùy chỉnh Top N).
4. **Tối ưu tỷ trọng Minimum Variance có giới hạn trần:**
   - Ước lượng ma trận hiệp phương sai bằng **Ledoit–Wolf Shrinkage**.
   - Tối thiểu hóa phương sai danh mục $w^\top \Sigma w$ bằng thuật toán **SLSQP**, cấm bán khống ($w_i \ge 0$), không vượt trần tỷ trọng mỗi mã (`max_weight`, mặc định `30%`), tổng đầu tư cố định $\min(1, N \times \text{max\_weight})$ và phần dư giữ tiền mặt.
5. **Backtest tái cân bằng hàng tháng (`T+1`):**
   - Khớp lệnh theo giá `Open` phiên kế tiếp (`T+1`), tính chính xác vốn ròng sau phí giao dịch mỗi chiều bằng phương pháp tìm nghiệm `brentq`.
   - **Quy tắc bảo thủ cho thanh khoản bằng 0:** Không khớp lệnh tại phiên có `volume = 0`; nếu mã đang nắm giữ có `volume = 0` vào ngày tái cân bằng, hoãn toàn bộ kỳ tái cân bằng sang tháng sau.
6. **Grid Search trên Training & Đánh giá Ngoài mẫu (Out-of-Sample Test):**
   - Tối ưu tham số theo **Sharpe Ratio sau phí** trên tập Training, khóa tham số trước khi kiểm định trên tập Test và đối chứng với chiến lược **Equal Weight** trên cùng danh sách Top N.

---

## ✨ Tính năng chính của Web App

- **3 chế độ dữ liệu linh hoạt:** Tự động nhận diện `HOSE_2020_2023.csv` trong repository, tải file CSV trực tiếp từ trình duyệt, hoặc chạy **Chế độ Demo** với dữ liệu giả lập.
- **Tùy chỉnh toàn diện trên Sidebar:** Chu kỳ MFI/BB, vùng lọc, trọng số điểm, Top N, trần tỷ trọng, cửa sổ hiệp phương sai, phí giao dịch, tỷ lệ Train/Test và lưới **Grid Search**.
- **6 tab phân tích trực quan (Plotly):**
  1. **Tổng quan & Hiệu năng:** KPI nổi bật, biểu đồ Equity Base 100 & Drawdown (Min Variance vs Equal Weight), bảng chỉ số chuẩn & nâng cao (Sharpe, Sortino, Calmar, Avg Drawdown, Max Drawdown Duration).
  2. **Danh mục Tối ưu:** Xem tỷ trọng tối ưu tại kỳ tái cân bằng cuối cùng hoặc bất kỳ kỳ lịch sử nào, tính giá trị phân bổ theo vốn, kèm ma trận tương quan lợi suất.
  3. **Grid Search (Training):** Biểu đồ không gian Risk–Return và bảng xếp hạng toàn bộ cấu hình thử nghiệm.
  4. **Tái cân bằng & Giao dịch:** Diễn biến tỷ trọng theo thời gian và nhật ký lệnh mua/bán chi tiết.
  5. **Khám phá Dữ liệu & Kiểm định:** Biểu đồ Bollinger Bands & MFI từng cổ phiếu + bảng kiểm định tự động (không look-ahead, không vượt trần, không khớp lệnh ngày `volume = 0`).
  6. **Xuất Báo cáo Excel:** Tải xuống file `BB_MFI_Portfolio_Results.xlsx` đầy đủ nhiều sheet hoặc từng bảng CSV riêng lẻ.

---

## 📁 Cấu trúc thư mục Repository

```text
.
├── app.py                  # Mã nguồn chính của ứng dụng Streamlit
├── requirements.txt        # Danh sách thư viện Python cần thiết
├── README.md               # Tài liệu hướng dẫn sử dụng & deploy
└── HOSE_2020_2023.csv      # (Tùy chọn) Dữ liệu mặc định đặt cùng thư mục
```

> **Lưu ý:** File `HOSE_2020_2023.csv` là **tùy chọn**. Nếu bạn đẩy kèm file này vào thư mục gốc của repository, ứng dụng sẽ tự động tải sẵn khi mở web. Nếu không đẩy lên GitHub, người dùng vẫn có thể tải file CSV trực tiếp ngay trên giao diện web app.

---

## 📋 Định dạng file CSV đầu vào

File CSV cần có các cột tối thiểu sau (không phân biệt chữ hoa/thường):

| Cột | Bắt buộc | Mô tả |
| --- | :---: | --- |
| `date` | Có | Ngày giao dịch (mặc định `%m/%d/%Y`, ví dụ `1/2/2020`; hỗ trợ chọn định dạng khác hoặc Auto) |
| `ticker` | Có | Mã cổ phiếu (ví dụ `AAA`, `FPT`, `VCB`) |
| `adj_open`, `adj_close` | Có (nếu bật giá điều chỉnh) | Giá mở cửa & đóng cửa điều chỉnh |
| `open`, `close` | Có (nếu tắt giá điều chỉnh) | Giá mở cửa & đóng cửa chưa điều chỉnh |
| `volume` | Khuyến nghị | Khối lượng giao dịch (dùng tính MFI và chặn khớp lệnh ngày `volume = 0`) |

---

## 💻 Hướng dẫn chạy trên máy cục bộ (Local)

```bash
# 1. Cài đặt thư viện
pip install -r requirements.txt

# 2. Chạy ứng dụng Streamlit
streamlit run app.py
```

Sau khi chạy, mở trình duyệt tại địa chỉ `http://localhost:8501`.

---

## 🚀 Hướng dẫn tải lên GitHub & Deploy lên Streamlit Community Cloud

### Bước 1: Tạo Repository trên GitHub
1. Đăng nhập [GitHub](https://github.com/) và nhấn **New repository** (ví dụ đặt tên `hose-bb-mfi-portfolio`).
2. Tải lên 3 file: `app.py`, `requirements.txt`, `README.md` (có thể tải thêm `HOSE_2020_2023.csv` nếu muốn app mở lên có sẵn dữ liệu).
3. Nhấn **Commit changes**.

### Bước 2: Deploy miễn phí trên Streamlit Community Cloud
1. Truy cập [share.streamlit.io](https://share.streamlit.io/) và đăng nhập bằng tài khoản GitHub.
2. Nhấn **Create app** → chọn **Deploy a public app from GitHub** (hoặc private repo nếu có quyền).
3. Điền thông tin:
   - **Repository:** `<tên-tài-khoản>/hose-bb-mfi-portfolio`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Nhấn **Deploy!** và chờ khoảng 1–2 phút để hệ thống cài đặt các gói trong `requirements.txt` và khởi chạy ứng dụng.

---

## ⚠️ Giới hạn & Miễn trừ trách nhiệm

- Mô hình mô phỏng khớp lệnh theo số lượng phân số và giá điều chỉnh; chưa mô phỏng đầy đủ lô chẵn (100 cổ phiếu), độ sâu sổ lệnh, biên độ trần/sàn, thuế chuyển nhượng/cổ tức riêng và chu kỳ thanh toán T+2.5.
- Nếu không cung cấp file lịch sử thành viên Universe (`date, ticker`), tập cổ phiếu lấy trực tiếp từ CSV có thể tồn tại sai lệch sống sót (*survivorship bias*).
- Toàn bộ kết quả backtest và phân bổ danh mục chỉ phục vụ mục đích **nghiên cứu và học thuật**, **không phải khuyến nghị đầu tư**.
