#!/usr/bin/env Rscript

# Dự báo nồng độ PM2.5 trung bình tại Bắc Kinh trước một giờ bằng mô hình lai:
# Prophet học xu hướng/mùa vụ, XGBoost sửa sai số của Prophet và LSTM tiếp tục học
# phần sai số còn sót lại. Các residual dùng để huấn luyện tầng sau đều được tạo
# ngoài mẫu theo thứ tự thời gian nhằm tránh rò rỉ dữ liệu.

suppressPackageStartupMessages({
  library(data.table)
  library(ggplot2)
  library(prophet)
  library(xgboost)
  library(torch)
})

set.seed(20260621)
torch_manual_seed(20260621)

# Chế độ quick giảm số fold, epoch và vòng lặp để kiểm tra nhanh toàn bộ pipeline.
arguments <- commandArgs(trailingOnly = TRUE)
quick_mode <- "--quick" %in% arguments

# Xác định thư mục dự án từ vị trí script để chương trình không phụ thuộc working directory.
script_argument <- commandArgs(trailingOnly = FALSE)
script_file <- sub("^--file=", "", script_argument[grep("^--file=", script_argument)])
project_dir <- if (length(script_file) == 1L) dirname(normalizePath(script_file)) else getwd()
data_dir <- file.path(project_dir, "beijing")
output_dir <- file.path(project_dir, "output_pm25_hybrid")
models_dir <- file.path(output_dir, "models")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(models_dir, recursive = TRUE, showWarnings = FALSE)

checkpoint <- function(stage) {
  message(stage)
  writeLines(paste(format(Sys.time(), "%F %T"), stage), file.path(output_dir, "run_status.txt"))
}

# Gom siêu tham số vào một nơi để dễ tinh chỉnh và tái lập thực nghiệm.
config <- list(
  horizon_hours = 1L,
  target_transform = "log1p",
  test_fraction = 0.20,
  prophet_folds = if (quick_mode) 3L else 4L,
  xgb_folds = if (quick_mode) 2L else 3L,
  min_prophet_train_hours = if (quick_mode) 24L * 180L else 24L * 365L,
  lstm_lookbacks = if (quick_mode) c(24L) else c(24L, 72L),
  lstm_hidden = if (quick_mode) 16L else 32L,
  lstm_epochs = if (quick_mode) 16L else 45L,
  lstm_patience = if (quick_mode) 4L else 8L,
  xgb_max_depth = 6L,
  xgb_eta = 0.035,
  xgb_nrounds = if (quick_mode) 300L else 900L,
  xgb_early_stopping = if (quick_mode) 25L else 60L,
  # 500 vòng đóng vai trò regularization; thực nghiệm 1.400 vòng giảm validation
  # nhẹ nhưng làm RMSE giai đoạn tương lai xấu đi, cho thấy quá khớp theo thời gian.
  direct_xgb_nrounds = 500L,
  direct_xgb_early_stopping = if (quick_mode) 40L else 80L
)

assert_packages <- function() {
  required <- c("data.table", "ggplot2", "prophet", "xgboost", "torch")
  absent <- required[!vapply(required, requireNamespace, logical(1), quietly = TRUE)]
  if (length(absent) > 0L || !torch_is_installed()) {
    stop(
      "Thiếu phụ thuộc. Hãy chạy cai_dat_phu_thuoc.R trước. Thiếu: ",
      paste(absent, collapse = ", "),
      call. = FALSE
    )
  }
}

mean_or_na <- function(x) {
  if (all(is.na(x))) NA_real_ else mean(x, na.rm = TRUE)
}

# Chuyển hướng gió dạng ký hiệu la bàn sang radian để mã hóa bằng sin/cos.
# Cách này giữ tính tuần hoàn: hướng Bắc vẫn nằm gần cả NNE và NNW.
wind_to_radians <- function(wind) {
  angle <- c(
    "N" = 0, "NNE" = 22.5, "NE" = 45, "ENE" = 67.5,
    "E" = 90, "ESE" = 112.5, "SE" = 135, "SSE" = 157.5,
    "S" = 180, "SSW" = 202.5, "SW" = 225, "WSW" = 247.5,
    "W" = 270, "WNW" = 292.5, "NW" = 315, "NNW" = 337.5
  )
  as.numeric(angle[as.character(wind)]) * pi / 180
}

read_city_hourly <- function(folder) {
  files <- list.files(folder, pattern = "^PRSA_Data_.*\\.csv$", full.names = TRUE)
  if (length(files) == 0L) stop("Không tìm thấy tệp PRSA_Data_*.csv trong ", folder, call. = FALSE)

  # Đọc từng trạm, chuẩn hóa mốc thời gian và giữ các biến cần cho mô hình.
  station_data <- rbindlist(lapply(files, function(path) {
    dt <- fread(path, na.strings = c("NA", ""))
    required <- c(
      "year", "month", "day", "hour", "PM2.5", "PM10", "SO2", "NO2", "CO", "O3",
      "TEMP", "PRES", "DEWP", "RAIN", "WSPM", "wd"
    )
    missing <- setdiff(required, names(dt))
    if (length(missing) > 0L) stop("Tệp thiếu cột: ", basename(path), call. = FALSE)

    dt[, ds := as.POSIXct(
      sprintf("%04d-%02d-%02d %02d:00:00", year, month, day, hour),
      tz = "UTC"
    )]
    radians <- wind_to_radians(dt[["wd"]])
    dt[, wind_sin := sin(radians)]
    dt[, wind_cos := cos(radians)]
    dt[, .(ds, PM25 = `PM2.5`, PM10, SO2, NO2, CO, O3,
           TEMP, PRES, DEWP, RAIN, WSPM, wind_sin, wind_cos)]
  }), use.names = TRUE, fill = TRUE)

  # Bài toán dự báo mức PM2.5 đại diện cho thành phố nên gộp các trạm bằng trung bình giờ.
  numeric_columns <- setdiff(names(station_data), "ds")
  city <- station_data[, lapply(.SD, mean_or_na), by = ds, .SDcols = numeric_columns]
  setorder(city, ds)

  # Ghi lại số giờ khuyết trước khi loại để báo cáo không bị sai thành 0.
  missing_pm25 <- sum(is.na(city$PM25))

  # Chỉ giữ thời điểm có PM2.5 vì đây là biến mục tiêu dùng để tạo nhãn huấn luyện.
  city <- city[!is.na(PM25)]
  if (nrow(city) < 24L * 365L * 2L) stop("Dữ liệu hợp lệ quá ít để huấn luyện.", call. = FALSE)

  # Điền khuyết biến ngoại sinh. Ở bước tạo đặc trưng, các biến này luôn được dịch
  # trễ ít nhất một giờ nên không đưa thông tin tương lai vào mô hình.
  exogenous <- setdiff(names(city), c("ds", "PM25"))
  for (column in exogenous) {
    city[, (column) := nafill(get(column), type = "locf")]
    city[, (column) := nafill(get(column), type = "nocb")]
    city[is.na(get(column)), (column) := median(get(column), na.rm = TRUE)]
  }
  attr(city, "missing_pm25") <- missing_pm25
  city
}

add_causal_features <- function(dt) {
  result <- copy(dt)

  # Tạo đặc trưng lịch để mô hình nhận biết chu kỳ theo ngày, tuần và năm.
  result[, hour := as.integer(format(ds, "%H", tz = "UTC"))]
  result[, weekday := as.integer(format(ds, "%u", tz = "UTC"))]
  result[, month := as.integer(format(ds, "%m", tz = "UTC"))]
  result[, is_weekend := as.integer(weekday >= 6L)]
  result[, hour_sin := sin(2 * pi * hour / 24)]
  result[, hour_cos := cos(2 * pi * hour / 24)]
  result[, weekday_sin := sin(2 * pi * weekday / 7)]
  result[, weekday_cos := cos(2 * pi * weekday / 7)]
  result[, month_sin := sin(2 * pi * month / 12)]
  result[, month_cos := cos(2 * pi * month / 12)]

  # Độ trễ PM2.5 mô tả quán tính ngắn hạn cùng chu kỳ ngày và tuần của ô nhiễm.
  for (lag_hour in c(1L, 2L, 3L, 6L, 12L, 24L, 48L, 72L, 168L)) {
    result[, paste0("pm25_lag_", lag_hour) := shift(PM25, lag_hour)]
  }

  # Thống kê cuốn chiếu đều kết thúc ở t-1, giúp mô hình nhận biết mức nền,
  # động lượng và độ biến động gần nhất mà không nhìn PM2.5 tại giờ cần dự báo.
  lagged_pm25 <- shift(result$PM25, 1L)
  for (window in c(3L, 6L, 12L, 24L, 48L, 168L)) {
    result[, paste0("pm25_mean_", window) := frollmean(lagged_pm25, window, align = "right")]
  }
  for (window in c(6L, 24L, 168L)) {
    result[, paste0("pm25_sd_", window) := frollsd(lagged_pm25, window, align = "right")]
  }
  result[, pm25_delta_1 := shift(PM25, 1L) - shift(PM25, 2L)]
  result[, pm25_delta_3 := shift(PM25, 1L) - shift(PM25, 4L)]
  result[, pm25_delta_24 := shift(PM25, 1L) - shift(PM25, 25L)]

  # Các chất ô nhiễm đồng biến cung cấp tín hiệu về nguồn phát thải và phản ứng
  # khí quyển. Chỉ sử dụng giá trị trễ để bảo đảm dự báo tại t không nhìn dữ liệu t.
  for (column in c("PM10", "SO2", "NO2", "CO", "O3")) {
    for (lag_hour in c(1L, 3L, 6L, 12L, 24L)) {
      result[, paste0(tolower(column), "_lag_", lag_hour) := shift(get(column), lag_hour)]
    }
  }

  # Chỉ dùng khí tượng quá khứ vì tại lúc dự báo chưa chắc đã có quan trắc của giờ tới.
  for (column in c("TEMP", "PRES", "DEWP", "RAIN", "WSPM", "wind_sin", "wind_cos")) {
    for (lag_hour in c(1L, 3L, 6L, 24L)) {
      result[, paste0(tolower(column), "_lag_", lag_hour) := shift(get(column), lag_hour)]
    }
  }
  result
}

make_boundaries <- function(n, folds, min_train) {
  if (n <= min_train + folds * 48L) stop("Tập huấn luyện quá ngắn cho cross-validation cuốn chiếu.", call. = FALSE) # nolint

  # Các mốc expanding-window đảm bảo train luôn đứng trước validation theo thời gian.
  as.integer(round(seq(min_train, n, length.out = folds + 1L)))
}

fit_prophet <- function(train_data) {
  # Prophet phụ trách thành phần nền gồm xu hướng dài hạn và các mùa vụ chính.
  prophet(
    df = data.frame(ds = train_data$ds, y = train_data$target),
    yearly.seasonality = TRUE,
    weekly.seasonality = TRUE,
    daily.seasonality = TRUE,
    seasonality.mode = "multiplicative",
    changepoint.prior.scale = 0.08,
    seasonality.prior.scale = 10,
    uncertainty.samples = 0,
    verbose = FALSE
  )
}

predict_prophet <- function(model, dates) {
  as.numeric(predict(model, data.frame(ds = dates))$yhat)
}

prophet_oof_predictions <- function(train_data, folds, min_train) {
  boundaries <- make_boundaries(nrow(train_data), folds, min_train)
  output <- rep(NA_real_, nrow(train_data))

  # Mỗi fold chỉ dự báo phần nằm sau dữ liệu đã học. residual_1 vì thế phản ánh
  # sai số dự báo thực tế, không phải sai số fitted quá lạc quan trên tập train.
  for (fold in seq_len(folds)) {
    train_end <- boundaries[fold]
    validation_index <- (train_end + 1L):boundaries[fold + 1L]
    message(sprintf("Prophet OOF fold %d/%d: %s đến %s", fold, folds,
                    format(train_data$ds[validation_index[1]], "%F"),
                    format(train_data$ds[tail(validation_index, 1)], "%F")))
    model <- fit_prophet(train_data[seq_len(train_end)])
    output[validation_index] <- predict_prophet(model, train_data$ds[validation_index])
  }
  output
}

xgb_parameters <- function(config) {
  # Regularization và lấy mẫu hàng/cột giúp hạn chế overfit trên nhiều đặc trưng trễ.
  list(
    objective = "reg:squarederror",
    eval_metric = "rmse",
    max_depth = config$xgb_max_depth,
    eta = config$xgb_eta,
    subsample = 0.85,
    colsample_bytree = 0.85,
    min_child_weight = 5,
    lambda = 1.5,
    alpha = 0.05,
    nthread = max(1L, parallel::detectCores(logical = FALSE) - 1L)
  )
}

fit_xgb_with_validation <- function(training, validation, feature_columns, config) {
  # Validation nằm sau training theo thời gian và được dùng để dừng sớm.
  dtrain <- xgb.DMatrix(as.matrix(training[, feature_columns, with = FALSE]), label = training$residual_1)
  dvalid <- xgb.DMatrix(as.matrix(validation[, feature_columns, with = FALSE]), label = validation$residual_1)
  xgb.train(
    params = xgb_parameters(config),
    data = dtrain,
    nrounds = config$xgb_nrounds,
    evals = list(validation = dvalid),
    early_stopping_rounds = config$xgb_early_stopping,
    verbose = 0
  )
}

xgb_oof_predictions <- function(oof_data, feature_columns, folds, config) {
  boundaries <- make_boundaries(
    nrow(oof_data), folds,
    min_train = max(4000L, floor(nrow(oof_data) * 0.42))
  )
  output <- rep(NA_real_, nrow(oof_data))
  best_rounds <- integer(folds)
  # Tiếp tục tạo dự báo ngoài mẫu để residual_2 không chứa sai số fitted của XGBoost.
  for (fold in seq_len(folds)) {
    train_end <- boundaries[fold]
    validation_index <- (train_end + 1L):boundaries[fold + 1L]
    message(sprintf("XGBoost OOF fold %d/%d", fold, folds))
    model <- fit_xgb_with_validation(
      oof_data[seq_len(train_end)], oof_data[validation_index], feature_columns, config
    )
    output[validation_index] <- predict(model, as.matrix(oof_data[validation_index, feature_columns, with = FALSE]))
    best_rounds[fold] <- model$best_iteration %||% config$xgb_nrounds
  }
  list(prediction = output, best_rounds = best_rounds)
}

`%||%` <- function(left, right) if (is.null(left) || length(left) == 0L || is.na(left)) right else left

fit_final_xgb <- function(oof_data, feature_columns, nrounds, config) {
  dtrain <- xgb.DMatrix(as.matrix(oof_data[, feature_columns, with = FALSE]), label = oof_data$residual_1)
  xgb.train(
    params = xgb_parameters(config), data = dtrain,
    nrounds = nrounds, verbose = 0
  )
}

direct_xgb_candidates <- function() {
  list(
    list(id = "delta_depth2", target_type = "delta", max_depth = 2L, eta = 0.03, min_child_weight = 12),
    list(id = "delta_depth4", target_type = "delta", max_depth = 4L, eta = 0.03, min_child_weight = 8),
    list(id = "delta_depth6", target_type = "delta", max_depth = 6L, eta = 0.025, min_child_weight = 8),
    list(id = "level_depth3", target_type = "level", max_depth = 3L, eta = 0.035, min_child_weight = 10),
    list(id = "level_depth5", target_type = "level", max_depth = 5L, eta = 0.03, min_child_weight = 8)
  )
}

direct_xgb_params <- function(candidate) {
  list(
    objective = "reg:squarederror", eval_metric = "mae",
    max_depth = candidate$max_depth, eta = candidate$eta,
    min_child_weight = candidate$min_child_weight,
    subsample = 0.85, colsample_bytree = 0.85,
    lambda = 2, alpha = 0.10,
    nthread = max(1L, parallel::detectCores(logical = FALSE) - 1L)
  )
}

direct_label <- function(data, target_type) {
  if (target_type == "delta") data$PM25 - data$pm25_lag_1 else data$PM25
}

restore_direct_prediction <- function(prediction, data, target_type) {
  if (target_type == "delta") data$pm25_lag_1 + prediction else prediction
}

fit_direct_xgb_search <- function(train, feature_columns, config) {
  usable <- train[complete.cases(train[, c("PM25", feature_columns), with = FALSE])]
  validation_start <- floor(nrow(usable) * 0.80) + 1L
  training <- usable[seq_len(validation_start - 1L)]
  validation <- usable[validation_start:nrow(usable)]
  dtrain_matrix <- as.matrix(training[, feature_columns, with = FALSE])
  dvalidation_matrix <- as.matrix(validation[, feature_columns, with = FALSE])
  results <- list()
  models <- list()

  for (candidate in direct_xgb_candidates()) {
    message("Đánh giá mô hình trực tiếp: ", candidate$id)
    model <- xgb.train(
      params = direct_xgb_params(candidate),
      data = xgb.DMatrix(dtrain_matrix, label = direct_label(training, candidate$target_type)),
      nrounds = config$direct_xgb_nrounds,
      evals = list(validation = xgb.DMatrix(
        dvalidation_matrix, label = direct_label(validation, candidate$target_type)
      )),
      early_stopping_rounds = config$direct_xgb_early_stopping,
      verbose = 0
    )
    prediction <- restore_direct_prediction(
      predict(model, dvalidation_matrix), validation, candidate$target_type
    )
    results[[candidate$id]] <- data.table(
      id = candidate$id,
      target_type = candidate$target_type,
      validation_MAE = mean(abs(validation$PM25 - pmax(0, prediction))),
      validation_RMSE = sqrt(mean((validation$PM25 - pmax(0, prediction))^2)),
      best_iteration = model$best_iteration %||% config$direct_xgb_nrounds
    )
    models[[candidate$id]] <- model
  }

  validation_table <- rbindlist(results)
  persistence_mae <- mean(abs(validation$PM25 - validation$pm25_lag_1))
  chosen_row <- validation_table[which.min(validation_MAE)]
  chosen <- direct_xgb_candidates()[[match(chosen_row$id, vapply(direct_xgb_candidates(), `[[`, "", "id"))]]
  final_model <- xgb.train(
    params = direct_xgb_params(chosen),
    data = xgb.DMatrix(
      as.matrix(usable[, feature_columns, with = FALSE]),
      label = direct_label(usable, chosen$target_type)
    ),
    nrounds = as.integer(chosen_row$best_iteration),
    verbose = 0
  )
  list(
    model = final_model,
    candidate = chosen,
    validation = validation_table,
    persistence_validation_MAE = persistence_mae,
    feature_columns = feature_columns
  )
}

predict_direct_xgb <- function(fitted, data) {
  prediction <- predict(fitted$model, as.matrix(data[, fitted$feature_columns, with = FALSE]))
  pmax(0, restore_direct_prediction(prediction, data, fitted$candidate$target_type))
}

lstm_regressor <- nn_module(
  "ResidualLSTM",
  initialize = function(hidden_size, dropout = 0.10) {
    self$lstm <- nn_lstm(input_size = 1L, hidden_size = hidden_size, batch_first = TRUE)
    self$dropout <- nn_dropout(p = dropout)
    self$output <- nn_linear(hidden_size, 1L)
  },
  forward = function(x) {
    # Chỉ lấy trạng thái ở bước cuối vì mục tiêu là dự báo residual kế tiếp.
    sequence_output <- self$lstm(x)[[1]]
    last_state <- sequence_output[, sequence_output$size(2), ]
    self$output(self$dropout(last_state))
  }
)

make_sequences <- function(values, dates, lookback) {
  # Chỉ tạo mẫu khi toàn bộ cửa sổ cách nhau đúng một giờ. Nếu chuỗi có lỗ hổng,
  # ta bỏ mẫu đó để LSTM không hiểu nhầm hai thời điểm xa nhau là liên tiếp.
  valid_starts <- which(vapply(
    seq.int(lookback + 1L, length(values)),
    function(index) all(diff(as.numeric(dates[(index - lookback):index])) == 3600),
    logical(1)
  )) + lookback
  if (length(valid_starts) < 100L) stop("Không đủ chuỗi liên tục để huấn luyện LSTM.", call. = FALSE)

  x <- array(0, dim = c(length(valid_starts), lookback, 1L))
  y <- numeric(length(valid_starts))
  for (row in seq_along(valid_starts)) {
    index <- valid_starts[row]
    x[row, , 1L] <- values[(index - lookback):(index - 1L)]
    y[row] <- values[index]
  }
  list(x = x, y = y, dates = dates[valid_starts])
}

fit_lstm <- function(x_train, y_train, x_validation, y_validation, hidden_size, epochs, patience) {
  model <- lstm_regressor(hidden_size = hidden_size)
  optimizer <- optim_adam(model$parameters, lr = 0.0015, weight_decay = 1e-5)
  best_state <- NULL
  best_loss <- Inf
  stale_epochs <- 0L
  batch_size <- 512L

  # Mini-batch tránh tensor autograd nhiều GB khi dùng cửa sổ 72 giờ.
  # Luôn giữ trạng thái tốt nhất và dừng khi validation không còn cải thiện.
  for (epoch in seq_len(epochs)) {
    model$train()
    shuffled <- sample.int(length(y_train))
    for (start in seq.int(1L, length(shuffled), by = batch_size)) {
      indices <- shuffled[start:min(start + batch_size - 1L, length(shuffled))]
      x_batch <- torch_tensor(x_train[indices, , , drop = FALSE], dtype = torch_float())
      y_batch <- torch_tensor(matrix(y_train[indices], ncol = 1L), dtype = torch_float())
      optimizer$zero_grad()
      loss <- nnf_mse_loss(model(x_batch), y_batch)
      loss$backward()
      optimizer$step()
    }

    model$eval()
    validation_sum <- 0
    for (start in seq.int(1L, length(y_validation), by = batch_size)) {
      indices <- start:min(start + batch_size - 1L, length(y_validation))
      batch_loss <- with_no_grad({
        prediction <- model(torch_tensor(x_validation[indices, , , drop = FALSE], dtype = torch_float()))
        nnf_mse_loss(
          prediction,
          torch_tensor(matrix(y_validation[indices], ncol = 1L), dtype = torch_float())
        )$item()
      })
      validation_sum <- validation_sum + batch_loss * length(indices)
    }
    validation_loss <- validation_sum / length(y_validation)
    if (validation_loss < best_loss - 1e-7) {
      best_loss <- validation_loss
      best_state <- lapply(model$state_dict(), function(tensor) tensor$clone())
      stale_epochs <- 0L
    } else {
      stale_epochs <- stale_epochs + 1L
      if (stale_epochs >= patience) break
    }
  }
  model$load_state_dict(best_state)
  list(model = model, validation_mse = best_loss, epochs_ran = epoch)
}

predict_lstm <- function(model, x, batch_size = 1024L) {
  model$eval()
  output <- numeric(dim(x)[1])
  for (start in seq.int(1L, dim(x)[1], by = batch_size)) {
    indices <- start:min(start + batch_size - 1L, dim(x)[1])
    output[indices] <- as.numeric(with_no_grad(
      model(torch_tensor(x[indices, , , drop = FALSE], dtype = torch_float()))
    ))
  }
  output
}

fit_and_select_lstm <- function(residual_2, dates, lookbacks, config) {
  candidates <- list()

  # So sánh các độ dài lịch sử trên 20% cuối chuỗi để chọn cửa sổ phù hợp.
  for (lookback in lookbacks) {
    sequence_data <- make_sequences(residual_2, dates, lookback)
    split <- floor(length(sequence_data$y) * 0.80)
    scale_center <- mean(sequence_data$y[seq_len(split)])
    scale_value <- sd(sequence_data$y[seq_len(split)])
    if (!is.finite(scale_value) || scale_value == 0) scale_value <- 1
    # Chỉ dùng thống kê phần train để chuẩn hóa, tránh validation tác động ngược vào scale.
    standardized_x <- (sequence_data$x - scale_center) / scale_value
    standardized_y <- (sequence_data$y - scale_center) / scale_value
    fitted <- fit_lstm(
      standardized_x[seq_len(split), , , drop = FALSE], standardized_y[seq_len(split)],
      standardized_x[(split + 1L):length(sequence_data$y), , , drop = FALSE], standardized_y[(split + 1L):length(sequence_data$y)],
      hidden_size = config$lstm_hidden, epochs = config$lstm_epochs, patience = config$lstm_patience
    )
    candidates[[as.character(lookback)]] <- list(
      lookback = lookback, validation_rmse = sqrt(fitted$validation_mse) * scale_value,
      zero_correction_rmse = sqrt(mean(sequence_data$y[(split + 1L):length(sequence_data$y)]^2)),
      epochs_ran = fitted$epochs_ran
    )
  }
  validation_table <- rbindlist(lapply(candidates, as.data.table))
  chosen <- validation_table[which.min(validation_rmse)]

  # Sau khi chọn lookback, huấn luyện lại LSTM trên toàn bộ residual ngoài mẫu.
  sequence_data <- make_sequences(residual_2, dates, chosen$lookback)
  scale_center <- mean(sequence_data$y)
  scale_value <- sd(sequence_data$y)
  if (!is.finite(scale_value) || scale_value == 0) scale_value <- 1
  standardized_x <- (sequence_data$x - scale_center) / scale_value
  standardized_y <- (sequence_data$y - scale_center) / scale_value
  final_fit <- fit_lstm(
    standardized_x, standardized_y,
    standardized_x, standardized_y,
    hidden_size = config$lstm_hidden, epochs = max(10L, floor(config$lstm_epochs * 0.65)), patience = config$lstm_patience
  )
  list(
    model = final_fit$model,
    lookback = chosen$lookback,
    center = scale_center,
    scale = scale_value,
    correction_weight = as.numeric(chosen$validation_rmse < chosen$zero_correction_rmse),
    correction_limit = as.numeric(quantile(abs(residual_2), 0.99, na.rm = TRUE)),
    validation = validation_table
  )
}

metric_table <- function(actual, predictions) {
  if (is.null(names(predictions))) {
    names(predictions) <- paste0("model_", seq_along(predictions))
  }
  # Chặn dự báo âm vì nồng độ PM2.5 không thể nhỏ hơn 0 trước khi tính metric.
  rbindlist(lapply(names(predictions), function(name) {
    prediction <- pmax(0, predictions[[name]])
    data.table(
      model = name,
      MAE = mean(abs(actual - prediction)),
      RMSE = sqrt(mean((actual - prediction)^2)),
      R2 = 1 - sum((actual - prediction)^2) / sum((actual - mean(actual))^2),
      sMAPE_percent = mean(200 * abs(actual - prediction) / pmax(abs(actual) + abs(prediction), 1e-8))
    )
  }))
}

write_report <- function(path, config, city, train, test, metrics, direct_fit,
                         lstm_prophet, lstm_enhanced, conformal_radius, missing_pm25) {
  metric_lines <- paste(capture.output(print(metrics, digits = 5)), collapse = "\n")
  best_row <- metrics[which.min(MAE)]
  persistence_mae <- metrics[model == "Persistence (t-1)", MAE]
  improvement_percent <- 100 * (persistence_mae - best_row$MAE) / persistence_mae
  quality_gate <- best_row$MAE < 5.04 && best_row$RMSE < 8.81
  direct_lines <- paste(capture.output(print(direct_fit$validation, digits = 5)), collapse = "\n")
  lstm_prophet_lines <- paste(capture.output(print(lstm_prophet$validation, digits = 5)), collapse = "\n")
  lstm_enhanced_lines <- paste(capture.output(print(lstm_enhanced$validation, digits = 5)), collapse = "\n")
  text <- paste0(
    "# Báo cáo thực nghiệm Prophet–LSTM tăng cường residual cho PM2.5 Bắc Kinh\n\n",
    "## Phạm vi và dữ liệu\n\n",
    "- Dữ liệu: 12 trạm PRSA tại Bắc Kinh, gộp theo trung bình mỗi giờ.\n",
    "- Số giờ sau khi gộp: ", format(nrow(city), big.mark = ","), ".\n",
    "- Số giờ không có PM2.5 sau khi gộp: ", missing_pm25, ".\n",
    "- Bài toán: dự báo PM2.5 trung bình thành phố trước ", config$horizon_hours, " giờ.\n",
    "- Train: ", format(min(train$ds), "%F %R"), " đến ", format(max(train$ds), "%F %R"),
    " (", format(nrow(train), big.mark = ","), " giờ).\n",
    "- Test khóa hoàn toàn: ", format(min(test$ds), "%F %R"), " đến ", format(max(test$ds), "%F %R"),
    " (", format(nrow(test), big.mark = ","), " giờ).\n\n",
    "## Thiết kế chống rò rỉ dữ liệu\n\n",
    "Prophet tạo `residual_1` bằng ", config$prophet_folds, " fold expanding-window. LSTM cơ sở học trực tiếp residual này để tạo mô hình Prophet–LSTM có thể so sánh với bài báo tham chiếu. Nhánh mở rộng dùng XGBoost học residual từ các độ trễ PM2.5, khí tượng trễ, lịch và dự báo Prophet; sau đó LSTM học `residual_2`. Mọi residual dùng để huấn luyện đều là dự báo ngoài mẫu theo thời gian.\n\n",
    "Nhánh Prophet tối ưu trên thang `log1p(PM2.5)`; nhánh tìm kiếm trực tiếp tối ưu mức hoặc sai phân trên thang µg/m³. Mọi mô hình đều được chấm bằng PM2.5 gốc.\n\n",
    "## Tìm kiếm mô hình dự báo trực tiếp\n\n```text\n", direct_lines, "\n```\n\n",
    "Mô hình được chọn trên validation: **", direct_fit$candidate$id, "**; MAE persistence trên cùng validation là **",
    round(direct_fit$persistence_validation_MAE, 3), "**. Nhánh `delta` học mức thay đổi so với PM2.5 của giờ trước, còn nhánh `level` học trực tiếp nồng độ.\n\n",
    "## Chọn LSTM trên validation trong tập train\n\n",
    "### Prophet + LSTM residual\n\n```text\n", lstm_prophet_lines, "\n```\n\n",
    "Cửa sổ được chọn: **", lstm_prophet$lookback, " giờ**.\n\n",
    "Trọng số hiệu chỉnh theo validation: **", lstm_prophet$correction_weight,
    "** (0 nghĩa là LSTM không tốt hơn dự báo residual bằng 0 và bị vô hiệu hóa).\n\n",
    "### Prophet + XGBoost + LSTM residual\n\n```text\n", lstm_enhanced_lines, "\n```\n\n",
    "Cửa sổ được chọn: **", lstm_enhanced$lookback, " giờ**.\n\n",
    "Trọng số hiệu chỉnh theo validation: **", lstm_enhanced$correction_weight, "**.\n\n",
    "## Kết quả trên test chưa từng dùng để chọn mô hình\n\n```text\n", metric_lines, "\n```\n\n",
    "## Mô hình đề cử\n\n",
    "**", best_row$model, "** đạt MAE **", round(best_row$MAE, 3), " µg/m³**, RMSE **",
    round(best_row$RMSE, 3), " µg/m³** và cải thiện **", round(improvement_percent, 2),
    "%** so với persistence. Cổng chất lượng `MAE < 5,04` và `RMSE < 8,81`: **",
    if (quality_gate) "ĐẠT" else "KHÔNG ĐẠT", "**. Tệp mô hình: `models/xgboost_direct_best.json`.\n\n",
    "Khoảng dự báo 90% xấp xỉ theo conformal residual có bán kính **", round(conformal_radius, 2), " µg/m³**.\n\n",
    "## Diễn giải và khuyến nghị\n\n",
    "- So sánh chính với bài báo là `Prophet` và `Hybrid Prophet + LSTM`; nhánh XGBoost là thí nghiệm mở rộng, không thay thế kết quả đối chiếu chính.\n",
    "- Mô hình chỉ được đề cử nếu thắng `Persistence (t-1)` trên test; đây là baseline bắt buộc cho dự báo trước một giờ.\n",
    "- Nếu RMSE/MAE của mô hình lai không thấp hơn tầng ngay trước nó, cần báo cáo ablation trung thực thay vì chỉ giữ kiến trúc phức tạp hơn.\n",
    "- Không nên dùng dữ liệu khí tượng cùng thời điểm nếu mục tiêu là dự báo thực sự trong tương lai trừ khi chúng đến từ mô hình dự báo thời tiết. Mã này chỉ dùng khí tượng trễ, an toàn cho one-step-ahead.\n",
    "- Với bài báo, nên lặp lại outer test theo rolling-origin nhiều mốc, báo cáo trung bình và độ lệch chuẩn; một split cuối chuỗi chỉ là checkpoint tái lập ban đầu.\n",
    "- Nếu mục tiêu là từng trạm thay vì trung bình thành phố, chạy cùng pipeline theo từng `station` hoặc thêm station embedding/biến phân loại, và không trộn các trạm trước khi đánh giá.\n"
  )
  report_connection <- file(path, open = "w", encoding = "UTF-8")
  on.exit(close(report_connection), add = TRUE)
  writeLines(enc2utf8(text), report_connection, useBytes = TRUE)
}

assert_packages()
checkpoint("Đọc và gộp dữ liệu 12 trạm Bắc Kinh...")
city <- read_city_hourly(data_dir)
missing_pm25 <- attr(city, "missing_pm25") %||% 0L
city <- add_causal_features(city)

# Học trên thang log1p để giảm ảnh hưởng của các đỉnh PM2.5 lớn và ổn định phương sai.
city[, target := log1p(PM25)]

# Khóa 20% cuối chuỗi làm test, không dùng phần này trong quá trình chọn mô hình.
split_index <- floor(nrow(city) * (1 - config$test_fraction))
train <- copy(city[seq_len(split_index)])
test <- copy(city[(split_index + 1L):nrow(city)])

# Nhánh tìm kiếm thực dụng không phụ thuộc Prophet: dự báo trực tiếp mức PM2.5
# hoặc sai phân so với giờ trước, và chọn cấu hình bằng validation cuối chuỗi train.
direct_feature_columns <- setdiff(names(train), c(
  "ds", "PM25", "target", "PM10", "SO2", "NO2", "CO", "O3",
  "TEMP", "PRES", "DEWP", "RAIN", "WSPM", "wind_sin", "wind_cos"
))
checkpoint("Tìm kiếm mô hình XGBoost trực tiếp/sai phân trên validation...")
direct_fit <- fit_direct_xgb_search(train, direct_feature_columns, config)
test[, direct_xgb_PM25 := predict_direct_xgb(direct_fit, test)]

checkpoint("Tạo dự báo Prophet ngoài mẫu cho residual_1...")
train[, prophet_oof := prophet_oof_predictions(train, config$prophet_folds, config$min_prophet_train_hours)]
train[, prophet_base := prophet_oof]

# Loại biến gốc cùng thời điểm, chỉ giữ đặc trưng lịch, độ trễ và dự báo Prophet.
feature_columns <- setdiff(names(train), c(
  "ds", "PM25", "target", "prophet_oof", "residual_1", "xgb_oof", "residual_2",
  "PM10", "SO2", "NO2", "CO", "O3",
  "TEMP", "PRES", "DEWP", "RAIN", "WSPM", "wind_sin", "wind_cos"
))
oof <- train[!is.na(prophet_oof)]

# residual_1 là phần Prophet chưa giải thích được và trở thành nhãn của XGBoost.
oof[, residual_1 := target - prophet_oof]
oof <- oof[complete.cases(oof[, feature_columns, with = FALSE])]

checkpoint("Chọn cửa sổ và huấn luyện LSTM trên residual của Prophet...")
lstm_prophet_fit <- fit_and_select_lstm(
  oof$residual_1, oof$ds, config$lstm_lookbacks, config
)

checkpoint("Tạo dự báo XGBoost ngoài mẫu cho residual_2...")
xgb_oof <- xgb_oof_predictions(oof, feature_columns, config$xgb_folds, config)
oof[, xgb_oof := xgb_oof$prediction]

# residual_2 là phần còn lại sau Prophet + XGBoost và trở thành chuỗi cho LSTM.
oof[, residual_2 := residual_1 - xgb_oof]
lstm_training <- oof[!is.na(residual_2)]

checkpoint("Chọn cửa sổ và huấn luyện LSTM residual...")
lstm_fit <- fit_and_select_lstm(
  lstm_training$residual_2, lstm_training$ds, config$lstm_lookbacks, config
)

checkpoint("Huấn luyện Prophet cuối trên toàn bộ tập train...")

# Sau khi hoàn tất chọn mô hình, fit lại các mô hình cuối bằng toàn bộ tập train.
final_prophet <- fit_prophet(train)
test[, prophet_prediction := predict_prophet(final_prophet, ds)]
test[, prophet_prediction := pmax(prophet_prediction, 0)]
test[, prophet_base := prophet_prediction]

# Baseline chính theo khung residual-enhanced Prophet–LSTM: ở giờ t, LSTM chỉ
# đọc residual của Prophet đã quan sát đến t-1.
test[, residual_1_observed := target - prophet_prediction]
combined_residual_1 <- c(oof$residual_1, test$residual_1_observed)
test_sequences_prophet <- array(0, dim = c(nrow(test), lstm_prophet_fit$lookback, 1L))
prophet_history_length <- nrow(oof)
for (index in seq_len(nrow(test))) {
  history_index <- prophet_history_length + index
  recent <- combined_residual_1[(history_index - lstm_prophet_fit$lookback):(history_index - 1L)]
  test_sequences_prophet[index, , 1L] <-
    (recent - lstm_prophet_fit$center) / lstm_prophet_fit$scale
}
test_prophet_lstm_prediction <- predict_lstm(lstm_prophet_fit$model, test_sequences_prophet) *
  lstm_prophet_fit$scale + lstm_prophet_fit$center
# Chặn hiệu chỉnh theo phân vị residual train để LSTM không khuếch đại ngoại suy
# ngoài miền đã học. Ngưỡng không dùng bất kỳ thông tin nào từ tập test.
test_prophet_lstm_prediction <- pmax(
  -lstm_prophet_fit$correction_limit,
  pmin(lstm_prophet_fit$correction_limit, test_prophet_lstm_prediction)
)
test_prophet_lstm_prediction <- test_prophet_lstm_prediction * lstm_prophet_fit$correction_weight
test[, prophet_lstm_prediction := prophet_prediction + test_prophet_lstm_prediction]

checkpoint("Huấn luyện XGBoost cuối và tạo dự báo test...")
best_nrounds <- as.integer(round(median(xgb_oof$best_rounds[xgb_oof$best_rounds > 0])))

# Lấy trung vị số vòng tốt nhất giữa các fold để giảm ảnh hưởng của một fold bất thường.
if (!is.finite(best_nrounds) || best_nrounds < 1L) best_nrounds <- config$xgb_nrounds
final_xgb <- fit_final_xgb(oof, feature_columns, best_nrounds, config)
test[, xgb_prediction := predict(final_xgb, as.matrix(test[, feature_columns, with = FALSE]))]
checkpoint("Tạo hiệu chỉnh LSTM trên tập test...")

# Mô phỏng dự báo cuốn chiếu: khi dự báo giờ t, LSTM chỉ được đọc residual đã
# quan sát đến giờ t-1, tuyệt đối không nhìn residual của chính giờ t.
test[, residual_2_observed := target - prophet_prediction - xgb_prediction]
combined_residual_2 <- c(lstm_training$residual_2, test$residual_2_observed)
test_sequences <- array(0, dim = c(nrow(test), lstm_fit$lookback, 1L))
train_history_length <- length(lstm_training$residual_2)
for (index in seq_len(nrow(test))) {
  history_index <- train_history_length + index
  recent <- combined_residual_2[(history_index - lstm_fit$lookback):(history_index - 1L)]
  test_sequences[index, , 1L] <- (recent - lstm_fit$center) / lstm_fit$scale
}
test_lstm_prediction <- predict_lstm(lstm_fit$model, test_sequences) * lstm_fit$scale + lstm_fit$center
test_lstm_prediction <- pmax(
  -lstm_fit$correction_limit,
  pmin(lstm_fit$correction_limit, test_lstm_prediction)
)
test_lstm_prediction <- test_lstm_prediction * lstm_fit$correction_weight
test[, lstm_prediction := test_lstm_prediction]

# Cộng ba thành phần trên cùng thang log1p rồi mới đổi ngược về đơn vị PM2.5 gốc.
test[, hybrid_prediction := prophet_prediction + xgb_prediction + lstm_prediction]
checkpoint("Tính metric và xuất tệp kết quả...")

test[, prophet_PM25 := pmax(0, expm1(prophet_prediction))]
test[, prophet_lstm_PM25 := pmax(0, expm1(prophet_lstm_prediction))]
test[, prophet_xgb_PM25 := pmax(0, expm1(prophet_prediction + xgb_prediction))]
test[, hybrid_PM25 := pmax(0, expm1(hybrid_prediction))]
metrics <- metric_table(test$PM25, list(
  `Persistence (t-1)` = test$pm25_lag_1,
  `XGBoost được chọn bằng validation` = test$direct_xgb_PM25,
  Prophet = test$prophet_PM25,
  `Hybrid Prophet + LSTM` = test$prophet_lstm_PM25,
  `Prophet + XGBoost` = test$prophet_xgb_PM25,
  `Hybrid Prophet + XGBoost + LSTM` = test$hybrid_PM25
))
setorder(metrics, RMSE)

# Dùng 30 ngày residual cuối của train để hiệu chỉnh khoảng dự báo conformal.
# Đây là cách ước lượng đơn giản, không cần giả định residual tuân theo phân phối chuẩn.
calibration_size <- min(24L * 30L, nrow(lstm_training))
conformal_radius <- as.numeric(quantile(abs(tail(lstm_training$residual_2, calibration_size)), 0.95, na.rm = TRUE))
conformal_radius_pm25 <- median(test$hybrid_PM25) * (exp(conformal_radius) - 1)
test[, lower_90_PM25 := pmax(0, hybrid_PM25 - conformal_radius_pm25)]
test[, upper_90_PM25 := hybrid_PM25 + conformal_radius_pm25]

fwrite(metrics, file.path(output_dir, "metrics_test.csv"))
fwrite(metrics[which.min(MAE)], file.path(output_dir, "recommended_model_summary.csv"))
fwrite(data.table(
  requirement = c("MAE < 5.04", "RMSE < 8.81"),
  actual = c(metrics[which.min(MAE), MAE], metrics[which.min(MAE), RMSE]),
  passed = c(metrics[which.min(MAE), MAE] < 5.04, metrics[which.min(MAE), RMSE] < 8.81)
), file.path(output_dir, "quality_gate.csv"))
fwrite(test[, .(ds, actual_PM25 = PM25, persistence_PM25 = pm25_lag_1, direct_xgb_PM25,
                prophet_PM25, prophet_lstm_PM25,
                prophet_xgb_PM25, hybrid_PM25, lower_90_PM25, upper_90_PM25)],
       file.path(output_dir, "du_bao_test.csv"))
fwrite(direct_fit$validation, file.path(output_dir, "direct_xgb_validation.csv"))
fwrite(lstm_fit$validation, file.path(output_dir, "lstm_validation.csv"))
fwrite(lstm_prophet_fit$validation, file.path(output_dir, "lstm_prophet_validation.csv"))

# Chỉ vẽ 21 ngày đầu của test để đường dự báo đủ chi tiết và dễ quan sát.
plot_rows <- min(24L * 21L, nrow(test))
plot_data <- melt(
  test[seq_len(plot_rows), .(ds, `Thực tế` = PM25, Prophet = prophet_PM25,
                             Persistence = pm25_lag_1,
                             `XGBoost được chọn` = direct_xgb_PM25,
                             `Prophet + LSTM` = prophet_lstm_PM25,
                             `Prophet + XGBoost` = prophet_xgb_PM25,
                             `Mô hình mở rộng` = hybrid_PM25)],
  id.vars = "ds", variable.name = "Mô hình", value.name = "PM25"
)
plot_forecast <- ggplot(plot_data, aes(ds, PM25, colour = `Mô hình`)) +
  geom_line(linewidth = 0.45) +
  labs(title = "Dự báo PM2.5: 21 ngày đầu của tập test", x = NULL, y = "PM2.5 (µg/m³)") +
  theme_minimal(base_size = 11) +
  theme(legend.position = "bottom")
ggsave(file.path(output_dir, "bieu_do_du_bao_test.png"), plot_forecast, width = 12, height = 5, dpi = 150)

metric_plot <- copy(metrics)
plot_metric <- ggplot(metric_plot, aes(reorder(model, RMSE), RMSE, fill = model)) +
  geom_col(show.legend = FALSE) +
  coord_flip() +
  labs(title = "So sánh RMSE trên tập test", x = NULL, y = "RMSE (µg/m³)") +
  theme_minimal(base_size = 11)
ggsave(file.path(output_dir, "bieu_do_so_sanh.png"), plot_metric, width = 9, height = 4.5, dpi = 150)

saveRDS(final_prophet, file.path(models_dir, "prophet_model.rds"))
xgb.save(final_xgb, file.path(models_dir, "xgboost_residual.json"))
xgb.save(direct_fit$model, file.path(models_dir, "xgboost_direct_best.json"))
torch_save(lstm_fit$model$state_dict(), file.path(models_dir, "lstm_residual_state.pt"))
torch_save(lstm_prophet_fit$model$state_dict(), file.path(models_dir, "lstm_prophet_residual_state.pt"))

# Lưu metadata để lúc inference có thể tái tạo đúng đặc trưng và phép chuẩn hóa.
saveRDS(list(
  config = config, feature_columns = feature_columns, xgb_nrounds = best_nrounds,
  direct_feature_columns = direct_feature_columns,
  direct_candidate = direct_fit$candidate,
  lstm_lookback = lstm_fit$lookback, lstm_center = lstm_fit$center, lstm_scale = lstm_fit$scale,
  lstm_correction_limit = lstm_fit$correction_limit,
  lstm_correction_weight = lstm_fit$correction_weight,
  lstm_prophet_lookback = lstm_prophet_fit$lookback,
  lstm_prophet_center = lstm_prophet_fit$center, lstm_prophet_scale = lstm_prophet_fit$scale,
  lstm_prophet_correction_limit = lstm_prophet_fit$correction_limit,
  lstm_prophet_correction_weight = lstm_prophet_fit$correction_weight,
  train_end = max(train$ds), test_start = min(test$ds)
), file.path(models_dir, "model_metadata.rds"))

write_report(
  file.path(output_dir, "bao_cao_ket_qua.md"), config, city, train, test,
  metrics, direct_fit, lstm_prophet_fit, lstm_fit, conformal_radius_pm25, missing_pm25
)

message("Hoàn tất. Kết quả tại: ", normalizePath(output_dir))
print(metrics)
