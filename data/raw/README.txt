DU LIEU GOC CHO PRJ DU DOAN XU HUONG GIA VANG
Khoang bat dau: 2008-01-01; ngay ket thuc: ngay tai du lieu.

gold.csv:
- Yahoo Finance, ma GC=F (Gold Futures).
- GoldClose la gia dong cua hop dong tuong lai vang; khong phai gia vang giao ngay.
- Cac cot OHLC va Volume duoc giu neu nguon cung cap.

dxy.csv:
- Yahoo Finance, ma DX-Y.NYB (US Dollar Index).
- DXYClose la gia dong cua.

oil.csv:
- Europe Brent Spot Price FOB, du lieu goc tu EIA, tai qua ban CSV cong khai DataHub.
- OilPrice: USD/thung.

fed_rate.csv:
- FRED, series DFF (Effective Federal Funds Rate).
- FedRate: don vi phan tram (%).

Luu y quan trong:
- Day la du lieu raw, chua ghep, chua dien du lieu thieu, chua tinh SMA/EMA/Bollinger,
  chua tao Target va chua tao cua so 30 ngay.
- Khong tu dong dien gia vang/DXY/dau cho ngay nghi.
- Khi ghep, can can nhac thoi diem cong bo cua bien kinh te de tranh rò ri du lieu tuong lai.
- Ghi ro nguon va ngay tai du lieu trong bao cao.
