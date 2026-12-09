# ==============================================================================
# 00_common.R - FUNGSI BERSAMA REVISI MAYOR (Dry Bean Dataset)
# ------------------------------------------------------------------------------
# Urutan eksekusi:
#   00_preprocess.R -> 10_tuning.R -> 11_repeated_cv.R -> 12_holdout_test.R
#   -> 13_stat_tests.R -> 14_normalization_study.R -> 15_feature_analysis.R
#   -> 16_rekap.R
#
# Mode uji cepat (untuk verifikasi alur kode ~1-2 menit):
#   Sys.setenv(DRYBEAN_QUICK = "1")
# Untuk run resmi artikel, pastikan mode cepat mati:
#   Sys.unsetenv("DRYBEAN_QUICK")
# ==============================================================================

SEED_SPLIT <- 42
SEED_TUNE  <- 123
CV_K       <- 5
CV_REPEATS <- 5
SPLIT_FILE <- "data_split.rds"
FOLDS_FILE <- "cv_folds.rds"
QUICK_MODE <- identical(Sys.getenv("DRYBEAN_QUICK"), "1")
# Mode QUICK menulis ke folder terpisah agar tidak menimpa hasil resmi
OUT_ROOT   <- Sys.getenv("DRYBEAN_OUT",
                         unset = if (QUICK_MODE) "output_revisi_quick" else "output_revisi")

MODEL_ORDER <- c("Naive Bayes", "Decision Tree", "KNN",
                 "Random Forest", "Bagging", "XGBoost", "SVM")

pkg_needed <- function(pkgs) {
  baru <- pkgs[!pkgs %in% rownames(installed.packages())]
  if (length(baru) > 0) install.packages(baru, dependencies = TRUE)
  invisible(lapply(pkgs, function(p) {
    suppressPackageStartupMessages(library(p, character.only = TRUE))
  }))
}

find_csv <- function() {
  if (file.exists("Dry_Bean.csv")) return("Dry_Bean.csv")
  if (file.exists("Dry_Bean_2.csv")) return("Dry_Bean_2.csv")
  stop("Berkas Dry_Bean.csv (atau Dry_Bean_2.csv) tidak ditemukan di: ", getwd())
}

set_workdir <- function() {
  if (!file.exists("Dry_Bean.csv") && !file.exists("Dry_Bean_2.csv")) {
    lokasi <- tryCatch(dirname(rstudioapi::getSourceEditorContext()$path),
                       error = function(e) "")
    if (nzchar(lokasi) &&
        (file.exists(file.path(lokasi, "Dry_Bean.csv")) ||
         file.exists(file.path(lokasi, "Dry_Bean_2.csv")))) {
      setwd(lokasi)
    }
  }
  find_csv()
  invisible(getwd())
}

save_session_info <- function(tag = "run") {
  dir.create(OUT_ROOT, recursive = TRUE, showWarnings = FALSE)
  fn <- file.path(OUT_ROOT, "session_info.txt")
  cat(sprintf("=== %s | Waktu: %s | QUICK_MODE: %s ===\n",
              tag, format(Sys.time(), "%Y-%m-%d %H:%M:%S"), QUICK_MODE),
      file = fn, append = file.exists(fn))
  capture.output(sessionInfo(), file = fn, append = TRUE)
  cat("\n", file = fn, append = TRUE)
}

# ------------------------------------------------------------------------------
# 1. SPLIT HOLD-OUT TUNGGAL (80:20 STRATIFIED)
# ------------------------------------------------------------------------------
make_split <- function(csv = find_csv(), seed = SEED_SPLIT, p = 0.80) {
  pkg_needed("caret")
  df <- read.csv(csv, stringsAsFactors = FALSE)
  df$Class <- factor(df$Class)
  fitur <- setdiff(names(df), "Class")
  df[fitur] <- lapply(df[fitur], as.numeric)
  stopifnot(!anyNA(df))

  n_awal <- nrow(df)
  n_dup  <- sum(duplicated(df))
  df <- df[!duplicated(df), ]
  rownames(df) <- NULL

  set.seed(seed)
  idx <- caret::createDataPartition(df$Class, p = p, list = FALSE)[, 1]
  train <- df[idx, ]
  test  <- df[-idx, ]

  sp <- list(
    train = train, test = test, fitur = fitur, kelas = levels(df$Class),
    n_awal = n_awal, n_dup = n_dup, n_bersih = nrow(df), seed = seed,
    csv_name = csv,
    md5_csv = unname(tools::md5sum(csv)),
    fingerprint = sprintf("tr%d-te%d-id%.0f", nrow(train), nrow(test),
                          sum(as.numeric(rownames(test))))
  )
  saveRDS(sp, SPLIT_FILE)
  sp
}

load_split <- function(csv = find_csv()) {
  if (!file.exists(SPLIT_FILE)) {
    cat("data_split.rds belum ada -> membuat split baru...\n")
    return(make_split(csv))
  }
  sp <- readRDS(SPLIT_FILE)
  if (!identical(sp$md5_csv, unname(tools::md5sum(csv))) || sp$seed != SEED_SPLIT) {
    stop("data_split.rds tidak cocok dengan dataset/seed saat ini. Jalankan ulang 00_preprocess.R.")
  }
  sp
}

cek_split <- function(sp) {
  cat(sprintf("Dataset: %s | Awal: %d | Duplikat dibuang: %d | Bersih: %d\n",
              sp$csv_name, sp$n_awal, sp$n_dup, sp$n_bersih))
  cat(sprintf("Train: %d | Test: %d | Fingerprint split: %s\n",
              nrow(sp$train), nrow(sp$test), sp$fingerprint))
}

# ------------------------------------------------------------------------------
# 2. LIPATAN REPEATED STRATIFIED 5-FOLD (5x5 = 25 LIPATAN)
# ------------------------------------------------------------------------------
make_folds <- function(sp, k = CV_K, times = CV_REPEATS, seed = SEED_TUNE) {
  pkg_needed("caret")
  set.seed(seed)
  tr_list <- caret::createMultiFolds(sp$train$Class, k = k, times = times)
  all_idx <- seq_len(nrow(sp$train))
  val_list <- lapply(tr_list, function(tr_i) setdiff(all_idx, tr_i))

  fold_names <- names(tr_list)
  rep_id  <- as.integer(sub("^Fold[0-9]+\\.Rep", "", fold_names))
  fold_id <- as.integer(sub("^Fold([0-9]+)\\..*$", "\\1", fold_names))

  fp_folds <- sprintf("k%d-r%d-s%d-tr%.0f", k, times, seed,
                      sum(vapply(tr_list, sum, numeric(1))))

  folds_obj <- list(
    train_idx = tr_list,
    val_idx   = val_list,
    fold_names = fold_names,
    rep_id = rep_id,
    fold_id = fold_id,
    k = k,
    times = times,
    seed = seed,
    split_fingerprint = sp$fingerprint,
    fold_fingerprint  = fp_folds
  )
  saveRDS(folds_obj, FOLDS_FILE)
  folds_obj
}

load_folds <- function(sp) {
  if (!file.exists(FOLDS_FILE)) {
    cat("cv_folds.rds belum ada -> membuat lipatan 5x5 baru...\n")
    return(make_folds(sp))
  }
  fo <- readRDS(FOLDS_FILE)
  if (!identical(fo$split_fingerprint, sp$fingerprint) || fo$seed != SEED_TUNE) {
    stop("cv_folds.rds tidak cocok dengan data_split.rds saat ini. Jalankan ulang 00_preprocess.R.")
  }
  fo
}

get_active_fold_ids <- function(folds_obj, quick = QUICK_MODE) {
  if (quick) {
    return(which(folds_obj$rep_id == 1L))
  }
  seq_along(folds_obj$fold_names)
}

# ------------------------------------------------------------------------------
# 3. SCALER DI DALAM LIPATAN ("none", "minmax", "zscore")
# ------------------------------------------------------------------------------
fit_scaler <- function(train_x, method = c("none", "minmax", "zscore")) {
  method <- match.arg(method)
  if (method == "none") return(list(method = "none"))
  if (method == "minmax") {
    mins   <- vapply(train_x, min, numeric(1))
    ranges <- vapply(train_x, max, numeric(1)) - mins
    ranges[ranges == 0] <- 1
    return(list(method = "minmax", mins = mins, ranges = ranges))
  }
  if (method == "zscore") {
    means <- vapply(train_x, mean, numeric(1))
    sds   <- vapply(train_x, sd, numeric(1))
    sds[sds == 0] <- 1
    return(list(method = "zscore", means = means, sds = sds))
  }
}

apply_scaler <- function(x, scaler) {
  if (scaler$method == "none") return(as.data.frame(x))
  mat <- as.matrix(x)
  if (scaler$method == "minmax") {
    res <- sweep(mat, 2, scaler$mins, "-")
    res <- sweep(res, 2, scaler$ranges, "/")
  } else if (scaler$method == "zscore") {
    res <- sweep(mat, 2, scaler$means, "-")
    res <- sweep(res, 2, scaler$sds, "/")
  }
  colnames(res) <- names(x)
  as.data.frame(res)
}

# Estimasi skala gamma adaptif (median jarak kuadrat) agar SVM adil pada data mentah
estimate_rbf_gamma <- function(x, seed = SEED_TUNE, max_n = 1000L) {
  set.seed(seed)
  n <- nrow(x)
  idx <- if (n > max_n) sample.int(n, max_n) else seq_len(n)
  m <- as.matrix(x[idx, , drop = FALSE])
  d2 <- as.numeric(dist(m, method = "euclidean"))^2
  med_d2 <- median(d2[d2 > 0])
  if (is.na(med_d2) || med_d2 <= 0) return(1 / ncol(x))
  1 / med_d2
}

# ------------------------------------------------------------------------------
# 3b. TRANSFORMASI FITUR DI DALAM LIPATAN (dipakai 15_feature_analysis.R)
#     Diletakkan di sini agar ikut ter-source oleh worker paralel di Windows.
#     SEMUA langkah (termasuk peringkat importance Top-8) dihitung hanya dari
#     x_tr/y_tr yang diberikan -> tidak ada kebocoran dari lipatan validasi/uji.
# ------------------------------------------------------------------------------
prep_feature_view <- function(mode_red, x_tr, y_tr, x_ev, sc_type, seed = SEED_TUNE) {
  if (mode_red == "1_Semua_Fitur_16") {
    sc <- fit_scaler(x_tr, sc_type)
    return(list(tr = apply_scaler(x_tr, sc), ev = apply_scaler(x_ev, sc), n_feat = ncol(x_tr)))
  }
  if (mode_red == "2_Filter_Korelasi_095") {
    drop_idx <- caret::findCorrelation(cor(x_tr), cutoff = 0.95)
    keep <- if (length(drop_idx) > 0) names(x_tr)[-drop_idx] else names(x_tr)
    sc <- fit_scaler(x_tr[, keep, drop = FALSE], sc_type)
    return(list(tr = apply_scaler(x_tr[, keep, drop = FALSE], sc),
                ev = apply_scaler(x_ev[, keep, drop = FALSE], sc),
                n_feat = length(keep)))
  }
  if (mode_red == "3_PCA_95_Varians") {
    pca <- prcomp(x_tr, center = TRUE, scale. = TRUE)
    cum_var <- cumsum(pca$sdev^2) / sum(pca$sdev^2)
    n_pc <- which(cum_var >= 0.95)[1]
    tr_pc <- as.data.frame(pca$x[, seq_len(n_pc), drop = FALSE])
    ev_pc <- as.data.frame(predict(pca, newdata = x_ev)[, seq_len(n_pc), drop = FALSE])
    sc <- fit_scaler(tr_pc, sc_type)
    return(list(tr = apply_scaler(tr_pc, sc), ev = apply_scaler(ev_pc, sc), n_feat = n_pc))
  }
  if (mode_red == "4_Top8_Permutation_Imp") {
    # Peringkat dihitung ULANG pada data latih lipatan ini (bukan seluruh data latih)
    set.seed(seed)
    rf <- randomForest::randomForest(x = x_tr, y = y_tr, ntree = 100L, mtry = 4L, importance = TRUE)
    imp <- randomForest::importance(rf)[, "MeanDecreaseAccuracy"]
    top8 <- names(sort(imp, decreasing = TRUE))[1:8]
    sc <- fit_scaler(x_tr[, top8, drop = FALSE], sc_type)
    return(list(tr = apply_scaler(x_tr[, top8, drop = FALSE], sc),
                ev = apply_scaler(x_ev[, top8, drop = FALSE], sc),
                n_feat = 8L, cols = top8))
  }
  stop("Mode reduksi tidak dikenal: ", mode_red)
}

# Menjaga gamma SVM tetap "setara" antar skenario fitur: gamma hasil tuning (pada 16
# fitur) dikalikan rasio skala jarak antara data tampilan fitur ini dan data 16 fitur.
# Untuk 16 fitur rasionya = 1 (gamma tidak berubah).
adapt_svm_params <- function(p, view_tr, x_tr_full_raw, sc_type) {
  if (is.null(p$gamma) || is.na(p$gamma)) return(p)
  ref <- apply_scaler(x_tr_full_raw, fit_scaler(x_tr_full_raw, sc_type))
  p$gamma <- p$gamma * estimate_rbf_gamma(view_tr) / estimate_rbf_gamma(ref)
  p
}

# ------------------------------------------------------------------------------
# 4. HELPER KNN & EVALUASI METRIK
# ------------------------------------------------------------------------------
knn_neighbors <- function(test_x, train_x, method, kmax = 15L, chunk = 400L) {
  te <- as.matrix(test_x); tr <- as.matrix(train_x)
  nn <- matrix(0L, nrow(te), kmax)
  for (s in seq(1L, nrow(te), by = chunk)) {
    rows <- s:min(s + chunk - 1L, nrow(te))
    d <- matrix(0, length(rows), nrow(tr))
    for (j in seq_len(ncol(te))) {
      diff <- abs(outer(te[rows, j], tr[, j], "-"))
      d <- switch(method,
                  Euclidean = d + diff^2,
                  Manhattan = d + diff,
                  Minkowski = d + diff^3,
                  Chebyshev = pmax(d, diff))
    }
    nn[rows, ] <- t(apply(d, 1, function(r) order(r)[seq_len(kmax)]))
  }
  nn
}

knn_vote <- function(nn, train_y, k) {
  lv <- levels(train_y); yi <- as.integer(train_y)
  hasil <- vapply(seq_len(nrow(nn)), function(i) {
    lab  <- yi[nn[i, seq_len(k)]]
    tab  <- tabulate(lab, nbins = length(lv))
    cand <- which(tab == max(tab))
    if (length(cand) == 1L) cand else lab[lab %in% cand][1]
  }, integer(1))
  factor(lv[hasil], levels = lv)
}

eval_metrics <- function(pred, ref, kelas) {
  pred <- factor(pred, levels = kelas)
  ref  <- factor(ref,  levels = kelas)
  stopifnot(length(pred) == length(ref))
  cm <- caret::confusionMatrix(pred, ref, mode = "everything")
  by <- as.data.frame(cm$byClass)
  nz <- function(v) { v[is.na(v)] <- 0; v }
  per_kelas <- data.frame(
    Kelas     = gsub("Class: ", "", rownames(by)),
    Support   = as.numeric(table(ref)),
    Precision = nz(by$Precision) * 100,
    Recall    = nz(by$Recall) * 100,
    F1        = nz(by$F1) * 100,
    row.names = NULL
  )
  list(
    cm = cm, per_kelas = per_kelas,
    akurasi         = as.numeric(cm$overall["Accuracy"]) * 100,
    kappa           = as.numeric(cm$overall["Kappa"]),
    benar           = sum(pred == ref),
    macro_precision = mean(per_kelas$Precision),
    macro_recall    = mean(per_kelas$Recall),
    macro_f1        = mean(per_kelas$F1)
  )
}

# ------------------------------------------------------------------------------
# 5. ANTARMUKA SERAGAM PELATIHAN & PREDIKSI UNTUK KETUJUH MODEL
# ------------------------------------------------------------------------------
fit_predict_model <- function(model_name, params, train_x, train_y, test_x, kelas,
                              seed = SEED_SPLIT) {
  set.seed(seed)
  K_cls <- length(kelas)
  p_col <- ncol(train_x)

  if (model_name == "Decision Tree") {
    tr_df <- cbind(train_x, Class = train_y)
    minsp <- if (!is.null(params$minsplit) && !is.na(params$minsplit)) params$minsplit else 20L
    maxd  <- if (!is.null(params$maxdepth) && !is.na(params$maxdepth)) params$maxdepth else 30L
    t0 <- proc.time()[3]
    fit <- rpart::rpart(
      Class ~ ., data = tr_df, method = "class",
      parms = list(split = "gini"),
      control = rpart::rpart.control(cp = params$cp, minsplit = minsp,
                                     maxdepth = maxd, xval = 0)
    )
    t_train <- proc.time()[3] - t0
    t1 <- proc.time()[3]
    pred <- predict(fit, newdata = test_x, type = "class")
    t_pred <- proc.time()[3] - t1

  } else if (model_name == "Naive Bayes") {
    lap <- if (!is.null(params$laplace) && !is.na(params$laplace)) params$laplace else 0
    uk  <- if (!is.null(params$usekernel) && !is.na(params$usekernel)) as.logical(params$usekernel) else FALSE
    adj <- if (!is.null(params$adjust) && !is.na(params$adjust)) params$adjust else 1
    t0 <- proc.time()[3]
    fit <- naivebayes::naive_bayes(x = train_x, y = train_y,
                                   laplace = lap, usekernel = uk, adjust = adj)
    t_train <- proc.time()[3] - t0
    t1 <- proc.time()[3]
    pred <- predict(fit, newdata = test_x)
    t_pred <- proc.time()[3] - t1

  } else if (model_name == "KNN") {
    # KNN lazy learner: pemrosesan utama saat pencarian tetangga di fase prediksi
    fit <- NULL
    t_train <- 0
    t1 <- proc.time()[3]
    nn <- knn_neighbors(test_x, train_x, method = params$metric, kmax = as.integer(params$k))
    pred <- knn_vote(nn, train_y, k = as.integer(params$k))
    t_pred <- proc.time()[3] - t1

  } else if (model_name == "SVM") {
    deg <- if (!is.null(params$degree) && !is.na(params$degree)) as.integer(params$degree) else 3L
    c0  <- if (!is.null(params$coef0)  && !is.na(params$coef0))  params$coef0 else 0
    gam <- if (!is.null(params$gamma)  && !is.na(params$gamma))  params$gamma else (1 / p_col)
    t0 <- proc.time()[3]
    fit <- e1071::svm(
      x = train_x, y = train_y,
      kernel = tolower(params$kernel),
      cost = params$cost, gamma = gam, degree = deg, coef0 = c0,
      scale = FALSE
    )
    t_train <- proc.time()[3] - t0
    t1 <- proc.time()[3]
    pred <- predict(fit, newdata = test_x)
    t_pred <- proc.time()[3] - t1

  } else if (model_name == "Random Forest") {
    mtry_val <- min(as.integer(params$mtry), p_col)
    nsize    <- if (!is.null(params$nodesize) && !is.na(params$nodesize)) as.integer(params$nodesize) else 1L
    imp_flag <- isTRUE(params$importance)
    t0 <- proc.time()[3]
    fit <- randomForest::randomForest(
      x = train_x, y = train_y,
      ntree = as.integer(params$ntree), mtry = mtry_val,
      nodesize = nsize, importance = imp_flag
    )
    t_train <- proc.time()[3] - t0
    t1 <- proc.time()[3]
    pred <- predict(fit, newdata = test_x)
    t_pred <- proc.time()[3] - t1

  } else if (model_name == "Bagging") {
    nsize <- if (!is.null(params$nodesize) && !is.na(params$nodesize)) as.integer(params$nodesize) else 1L
    t0 <- proc.time()[3]
    fit <- randomForest::randomForest(
      x = train_x, y = train_y,
      ntree = as.integer(params$ntree), mtry = p_col,
      nodesize = nsize, importance = FALSE
    )
    t_train <- proc.time()[3] - t0
    t1 <- proc.time()[3]
    pred <- predict(fit, newdata = test_x)
    t_pred <- proc.time()[3] - t1

  } else if (model_name == "XGBoost") {
    sub_v <- if (!is.null(params$subsample) && !is.na(params$subsample)) params$subsample else 0.8
    col_v <- if (!is.null(params$colsample_bytree) && !is.na(params$colsample_bytree)) params$colsample_bytree else 0.8
    mcw_v <- if (!is.null(params$min_child_weight) && !is.na(params$min_child_weight)) params$min_child_weight else 1
    t0 <- proc.time()[3]
    dtrain <- xgboost::xgb.DMatrix(data = as.matrix(train_x), label = as.integer(train_y) - 1L)
    xgb_p <- list(
      objective = "multi:softmax", num_class = K_cls,
      eta = params$eta, max_depth = as.integer(params$max_depth),
      subsample = sub_v, colsample_bytree = col_v,
      min_child_weight = mcw_v, eval_metric = "merror",
      seed = seed, nthread = 1L
    )
    fit <- xgboost::xgb.train(params = xgb_p, data = dtrain,
                              nrounds = as.integer(params$nrounds), verbose = 0)
    t_train <- proc.time()[3] - t0
    t1 <- proc.time()[3]
    dtest <- xgboost::xgb.DMatrix(data = as.matrix(test_x))
    pr <- predict(fit, dtest)
    if (!is.null(dim(pr))) pr <- max.col(pr) - 1L
    if (is.factor(pr)) pr <- as.integer(pr) - 1L
    pred <- factor(kelas[pr + 1L], levels = kelas)
    t_pred <- proc.time()[3] - t1

  } else {
    stop("Model tidak dikenal: ", model_name)
  }

  list(pred = factor(pred, levels = kelas),
       train_time = as.numeric(t_train),
       pred_time  = as.numeric(t_pred),
       fit = fit)
}

# ------------------------------------------------------------------------------
# 6. PARALELISASI LINTAS OS (parLapply di Windows, mclapply di Linux/macOS)
# ------------------------------------------------------------------------------
get_n_cores <- function() {
  if (QUICK_MODE) return(1L)
  avail <- parallel::detectCores(logical = FALSE)
  if (is.na(avail)) avail <- parallel::detectCores(logical = TRUE)
  if (is.na(avail) || avail <= 1L) return(1L)
  max(1L, min(6L, avail - 1L))
}

run_parallel <- function(X, FUN, export_vars = character(0)) {
  n_core <- get_n_cores()
  if (n_core <= 1L || length(X) <= 1L) {
    return(lapply(X, FUN))
  }
  if (.Platform$OS.type == "windows") {
    cl <- parallel::makeCluster(n_core)
    on.exit(parallel::stopCluster(cl), add = TRUE)
    parallel::clusterEvalQ(cl, {
      source("00_common.R")
      pkg_needed(c("caret", "rpart", "naivebayes", "e1071", "randomForest", "xgboost"))
      NULL
    })
    if (length(export_vars) > 0) {
      parallel::clusterExport(cl, varlist = export_vars, envir = parent.frame())
    }
    parallel::parLapply(cl, X, FUN)
  } else {
    parallel::mclapply(X, FUN, mc.cores = n_core)
  }
}

# ------------------------------------------------------------------------------
# 7. STATISTIK CI 95% (STANDAR & KOREKSI RESAMPLED-T NADEAU-BENGIO)
# ------------------------------------------------------------------------------
calc_ci95 <- function(x, k_folds = CV_K) {
  n <- length(x)
  m <- mean(x)
  s <- sd(x)
  med <- median(x)
  iqr_v <- IQR(x)
  t_crit <- qt(0.975, df = max(1L, n - 1L))

  # CI standar (cenderung sempit pada CV berulang karena overlap)
  se_naive <- s / sqrt(n)

  # Koreksi resampled-t Nadeau & Bengio (2003): Var = (1/n + n_val/n_tr) * s^2
  ratio_val_tr <- 1 / (k_folds - 1)
  se_nb <- s * sqrt((1 / n) + ratio_val_tr)

  data.frame(
    Mean = m, SD = s, Median = med, IQR = iqr_v,
    CI95_NB_Lower = m - t_crit * se_nb,
    CI95_NB_Upper = m + t_crit * se_nb,
    CI95_Naive_Lower = m - t_crit * se_naive,
    CI95_Naive_Upper = m + t_crit * se_naive
  )
}

# ------------------------------------------------------------------------------
# 8. GRAFIK & FOLDER KELUARAN
# ------------------------------------------------------------------------------
simpan_plot <- function(p, path, w = 8, h = 5.5) {
  tryCatch({
    suppressMessages(ggplot2::ggsave(path, p, width = w, height = h, dpi = 300, bg = "white"))
  }, error = function(e) cat("   [GAGAL grafik", basename(path), "]:", conditionMessage(e), "\n"))
  invisible(NULL)
}

plot_cm <- function(cm, judul, warna = "#2878B5") {
  d <- as.data.frame(cm$table)
  names(d) <- c("Prediksi", "Aktual", "Jumlah")
  d$Aktual <- factor(d$Aktual, levels = rev(levels(d$Aktual)))
  ggplot2::ggplot(d, ggplot2::aes(x = Prediksi, y = Aktual, fill = Jumlah)) +
    ggplot2::geom_tile(color = "white") +
    ggplot2::geom_text(ggplot2::aes(label = Jumlah), size = 3) +
    ggplot2::scale_fill_gradient(low = "white", high = warna) +
    ggplot2::theme_minimal() +
    ggplot2::labs(title = judul, x = "Kelas Prediksi", y = "Kelas Aktual", fill = "Jumlah") +
    ggplot2::theme(axis.text.x = ggplot2::element_text(angle = 45, hjust = 1),
                   plot.title = ggplot2::element_text(face = "bold", hjust = 0.5))
}

siapkan_output <- function(sub) {
  d <- file.path(OUT_ROOT, sub)
  dir.create(d, recursive = TRUE, showWarnings = FALSE)
  d
}