# GoldTrend — Đồ án Học máy

## Chạy demo nhanh (Windows / macOS / Linux)

1. Giải nén `GoldTrend_Project.zip`, mở terminal tại thư mục `GoldTrend`.
2. Khuyến nghị Python 3.11–3.13 (bản thực nghiệm: Python 3.13). Cài dependencies:
   `python -m pip install -r requirements.txt`
3. Chạy `python server.py` rồi mở `http://127.0.0.1:8501` trong trình duyệt. Dữ liệu, mô hình và kết quả đã được đóng gói. Không cần Internet cho demo.
4. Nếu muốn chạy lại thực nghiệm: `python model.py`. Dừng server trước khi chạy lệnh này. Kết quả được ghi trong `artifacts/`. Notebook `BTL_GoldTrend.ipynb` đọc kết quả thật đã lưu, hoặc đặt `RUN_TRAINING=True` để chạy lại.
5. Kiểm thử: `python tests.py` (trên dữ liệu gốc đã đóng gói). Không tự sửa dataset dùng cho bài kiểm thử.

## Chức năng cập nhật

- `Nhập ZIP dữ liệu`: ZIP phải có đủ `gold.csv`, `dxy.csv`, `oil.csv`, `fed_rate.csv` (có thể nằm trong thư mục con). Định dạng đúng như `data/raw/`; lịch sử không được mất ngày. Nếu không đổi dữ liệu, bỏ qua retrain.
- `Tải dữ liệu mới`: cài thêm `python -m pip install yfinance`, cần kết nối Internet và nhà cung cấp hoạt động. Lấy GC=F, DX-Y.NYB, Brent từ DataHub và DFF từ FRED. Tính năng tải trực tuyến chưa được chạy thành công trong môi trường kiểm thử vì thiếu yfinance; đường dẫn nguồn Brent đã được đối chiếu. Có thể dùng ZIP thay thế. Không tự động chạy nền hoặc truy cập Internet nếu chưa bấm nút.
- Tự huấn luyện lại khi ngày vàng mới nhất cách ngày dữ liệu của mô hình >= 7 ngày lịch. Nếu có dữ liệu thay đổi nhưng chưa đủ 7 ngày, mô hình cũ vẫn dự đoán trên cửa sổ mới; có thể bấm `Huấn luyện lại`. Nếu không có dữ liệu thay đổi, bỏ qua retrain. Tuổi snapshot >= 7 ngày được cảnh báo, không tự sinh dữ liệu mới.
- Cập nhật theo phiên bản trong `versions/`, ghi `state.json` sau khi kiểm tra/huấn luyện thành công. Nếu lỗi, dữ liệu và mô hình cũ còn nguyên. Chỉ chạy local, không dành để triển khai Internet công cộng. Xóa `state.json` để trở về bộ gốc (không xóa dữ liệu phiên bản).

## Kết quả và phương pháp

- Gold Futures GC=F, USD/troy oz, đến 2026-12-11 theo file cung cấp. Nhãn 1 = tăng; 0 = giảm hoặc bằng. Chỉ dự đoán sau đóng cửa phiên t, cho phiên có dữ liệu kế tiếp.
- 30 x 14 = 420 giá trị đầu vào. Hai biểu diễn: tuyệt đối và tương đối. 5 thuật toán LR, RF, SVM, XGB, MLP (scikit-learn). 5 fold theo thời gian, gap=1; test giữ riêng, baseline đa số và persistence. Chọn theo CV balanced accuracy trước khi nhìn test. Không có bằng chứng dự đoán đáng tin cậy: mô hình chọn có test BA 49.72%, AUC 0.5011.
- Độ trễ vĩ mô là giả định thận trọng (DXY 1, DFF 2, Brent 7 ngày lịch), không đảm bảo đúng thời điểm công bố thực tế; không có vintage dữ liệu. Giá vàng và nguồn dữ liệu do nhóm cung cấp, chưa xác minh độc lập mọi giá trị.
- `artifacts/report.json`: kết quả chi tiết bao gồm từng fold; `metrics.csv`: bảng tổng hợp; `processed.csv`: dữ liệu sau xử lý; `test_predictions.csv`: nhãn và dự đoán từng mẫu; `model.joblib`: mô hình đã refit toàn bộ nhãn; các PNG: đồ thị và ảnh giao diện.
- API kiểm thử trực tiếp qua HTTP: đọc trạng thái, retrain không đổi dữ liệu, upload ZIP gốc, từ chối ZIP lỗi, xử lý thiếu yfinance. Giao diện được render từ JSON thật trên Chromium với Playwright (local navigation bị môi trường chặn); kiểm thử bảng chọn và mobile. Nhánh cập nhật/retrain 7 ngày và rollback được test bằng mock train; thực nghiệm huấn luyện ban đầu chạy thật.

**Lưu ý:** dự đoán chỉ phục vụ mục tiêu học tập, không phải tín hiệu giao dịch. Không tải file joblib không đáng tin cậy.
