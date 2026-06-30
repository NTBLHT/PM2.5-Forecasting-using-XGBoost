# Báo cáo thực nghiệm Prophet–LSTM tăng cường residual cho PM2.5 Bắc Kinh

## Phạm vi và dữ liệu

- Dữ liệu: 12 trạm PRSA tại Bắc Kinh, gộp theo trung bình mỗi giờ.
- Số giờ sau khi gộp: 34,983.
- Số giờ không có PM2.5 sau khi gộp: 81.
- Bài toán: dự báo PM2.5 trung bình thành phố trước 1 giờ.
- Train: 2013-03-01 00:00 đến 2016-05-12 08:00 (27,986 giờ).
- Test khóa hoàn toàn: 2016-05-12 09:00 đến 2017-02-28 23:00 (6,997 giờ).

## Thiết kế chống rò rỉ dữ liệu

Prophet tạo `residual_1` bằng 4 fold expanding-window. LSTM cơ sở học trực tiếp residual này để tạo mô hình Prophet–LSTM có thể so sánh với bài báo tham chiếu. Nhánh mở rộng dùng XGBoost học residual từ các độ trễ PM2.5, khí tượng trễ, lịch và dự báo Prophet; sau đó LSTM học `residual_2`. Mọi residual dùng để huấn luyện đều là dự báo ngoài mẫu theo thời gian.

Nhánh Prophet tối ưu trên thang `log1p(PM2.5)`; nhánh tìm kiếm trực tiếp tối ưu mức hoặc sai phân trên thang µg/m³. Mọi mô hình đều được chấm bằng PM2.5 gốc.

## Tìm kiếm mô hình dự báo trực tiếp

```text
             id target_type validation_MAE validation_RMSE best_iteration
         <char>      <char>          <num>           <num>          <int>
1: delta_depth2       delta         5.3393          10.977            500
2: delta_depth4       delta         5.1831          10.811            500
3: delta_depth6       delta         5.1595          10.827            500
4: level_depth3       level         6.0280          14.124            500
5: level_depth5       level         6.0130          14.835            500
```

Mô hình được chọn trên validation: **delta_depth6**; MAE persistence trên cùng validation là **6.913**. Nhánh `delta` học mức thay đổi so với PM2.5 của giờ trước, còn nhánh `level` học trực tiếp nồng độ.

## Chọn LSTM trên validation trong tập train

### Prophet + LSTM residual

```text
   lookback validation_rmse zero_correction_rmse epochs_ran
      <int>           <num>                <num>      <int>
1:       24         0.16124               1.2350         45
2:       72         0.16106               1.2316         45
```

Cửa sổ được chọn: **72 giờ**.

Trọng số hiệu chỉnh theo validation: **1** (0 nghĩa là LSTM không tốt hơn dự báo residual bằng 0 và bị vô hiệu hóa).

### Prophet + XGBoost + LSTM residual

```text
   lookback validation_rmse zero_correction_rmse epochs_ran
      <int>           <num>                <num>      <int>
1:       24         0.17055              0.23797         21
2:       72         0.17174              0.23526         43
```

Cửa sổ được chọn: **24 giờ**.

Trọng số hiệu chỉnh theo validation: **1**.

## Kết quả trên test chưa từng dùng để chọn mô hình

```text
                               model     MAE   RMSE         R2 sMAPE_percent
                              <char>   <num>  <num>      <num>         <num>
1: XGBoost được chọn bằng validation  4.7352  8.730  0.9875175        8.9377
2:             Hybrid Prophet + LSTM  5.3718  9.805  0.9842541        9.7032
3:   Hybrid Prophet + XGBoost + LSTM  5.7079 10.455  0.9820959        9.5804
4:                 Persistence (t-1)  6.3075 11.560  0.9781133       11.0522
5:                 Prophet + XGBoost  6.3874 13.475  0.9702589        9.7892
6:                           Prophet 51.4974 78.489 -0.0089982       73.4930
```

## Mô hình đề cử

**XGBoost được chọn bằng validation** đạt MAE **4.735 µg/m³**, RMSE **8.73 µg/m³** và cải thiện **24.93%** so với persistence. Cổng chất lượng `MAE < 5,04` và `RMSE < 8,81`: **ĐẠT**. Tệp mô hình: `models/xgboost_direct_best.json`.

Khoảng dự báo 90% xấp xỉ theo conformal residual có bán kính **23.8 µg/m³**.

## Diễn giải và khuyến nghị

- So sánh chính với bài báo là `Prophet` và `Hybrid Prophet + LSTM`; nhánh XGBoost là thí nghiệm mở rộng, không thay thế kết quả đối chiếu chính.
- Mô hình chỉ được đề cử nếu thắng `Persistence (t-1)` trên test; đây là baseline bắt buộc cho dự báo trước một giờ.
- Nếu RMSE/MAE của mô hình lai không thấp hơn tầng ngay trước nó, cần báo cáo ablation trung thực thay vì chỉ giữ kiến trúc phức tạp hơn.
- Không nên dùng dữ liệu khí tượng cùng thời điểm nếu mục tiêu là dự báo thực sự trong tương lai trừ khi chúng đến từ mô hình dự báo thời tiết. Mã này chỉ dùng khí tượng trễ, an toàn cho one-step-ahead.
- Với bài báo, nên lặp lại outer test theo rolling-origin nhiều mốc, báo cáo trung bình và độ lệch chuẩn; một split cuối chuỗi chỉ là checkpoint tái lập ban đầu.
- Nếu mục tiêu là từng trạm thay vì trung bình thành phố, chạy cùng pipeline theo từng `station` hoặc thêm station embedding/biến phân loại, và không trộn các trạm trước khi đánh giá.

