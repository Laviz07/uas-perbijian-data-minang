# ==============================================================================
# 10_tuning.R - Tuning Hiperparameter Ketujuh Model pada Data Latih Saja
# - Memakai lipatan identik (cv_folds.rds)
# - Scaler dipasang ulang di dalam setiap lipatan latih (tanpa data leakage)
# - Kriteria pemilihan terbaik: Macro-F1 tertinggi (Akurasi sebagai tie-break)
# - Mendukung cache bersidik jari & mode uji cepat (DRYBEAN_QUICK=1)
# ==============================================================================
source("00_common.R")
pkg_needed(c("caret", "rpart", "naivebayes", "e1071", "randomForest", "xgboost"))
set_workdir()
save_session_info("10_tuning.R")

sp  <- load_split(); cek_split(sp)
fo  <- load_folds(sp)
out <- siapkan_output("tuning")
active_folds <- get_active_fold_ids(fo)

cat(sprintf("Menjalankan tuning pada %d lipatan (QUICK_MODE = %s, Cores = %d)\n",
            length(active_folds), QUICK_MODE, get_n_cores()))

# Skala per model: KNN & SVM sensitif skala (Min-Max); model pohon & NB Gaussian
# invarian terhadap penskalaan linear (sesuai panduan teknis Bagian 6).
model_scaler <- c(
  "Decision Tree" = "none",
  "Naive Bayes"   = "none",
  "KNN"           = "minmax",
  "SVM"           = "minmax",
  "Random Forest" = "none",
  "Bagging"       = "none",
  "XGBoost"       = "none"
)

# Definisi grid hiperparameter setara untuk ke-7 model
get_grids <- function(quick = QUICK_MODE) {
  if (quick) {
    return(list(
      "Decision Tree" = expand.grid(cp = c(0.00044, 0.002), minsplit = 20L, maxdepth = 15L, stringsAsFactors = FALSE),
      "Naive Bayes"   = expand.grid(usekernel = c(FALSE, TRUE), laplace = 0, adjust = 1, stringsAsFactors = FALSE),
      "KNN"           = expand.grid(metric = c("Euclidean", "Minkowski"), k = c(7L, 11L), stringsAsFactors = FALSE),
      "SVM"           = rbind(
        data.frame(kernel = "Linear", cost = 10, gamma = NA, degree = NA, coef0 = NA, stringsAsFactors = FALSE),
        data.frame(kernel = "Radial", cost = 10, gamma = 1,  degree = NA, coef0 = NA, stringsAsFactors = FALSE)
      ),
      "Random Forest" = expand.grid(ntree = 100L, mtry = c(4L, 6L), nodesize = 1L, stringsAsFactors = FALSE),
      "Bagging"       = expand.grid(ntree = c(100L, 150L), nodesize = 1L, stringsAsFactors = FALSE),
      "XGBoost"       = expand.grid(eta = 0.1, max_depth = c(4L, 6L), subsample = 0.8,
                                    colsample_bytree = 0.8, nrounds = 100L, stringsAsFactors = FALSE)
    ))
  }
  list(
    "Decision Tree" = expand.grid(
      cp = c(0.0001, 0.0003, 0.00044, 0.001, 0.005, 0.01),
      minsplit = c(10L, 20L),
      maxdepth = c(10L, 20L),
      stringsAsFactors = FALSE
    ),
    "Naive Bayes" = rbind(
      data.frame(usekernel = FALSE, laplace = 0, adjust = 1, stringsAsFactors = FALSE),
      expand.grid(usekernel = TRUE, laplace = 0, adjust = c(0.75, 1, 1.5), stringsAsFactors = FALSE)
    ),
    "KNN" = expand.grid(
      metric = c("Euclidean", "Manhattan", "Minkowski", "Chebyshev"),
      k = c(3L, 5L, 7L, 9L, 11L, 13L, 15L),
      stringsAsFactors = FALSE
    ),
    "SVM" = rbind(
      expand.grid(kernel = "Linear", cost = c(0.1, 1, 10, 100),
                  gamma = NA, degree = NA, coef0 = NA, stringsAsFactors = FALSE),
      expand.grid(kernel = "Radial", cost = c(1, 10, 100),
                  gamma = c(0.01, 0.0625, 0.1, 0.5, 1), degree = NA, coef0 = NA, stringsAsFactors = FALSE),
      expand.grid(kernel = "Polynomial", cost = c(1, 10),
                  gamma = c(0.1, 1), degree = c(2L, 3L), coef0 = 1, stringsAsFactors = FALSE),
      expand.grid(kernel = "Sigmoid", cost = c(1, 10),
                  gamma = c(0.01, 0.1, 1), coef0 = c(-1, 0, 1), degree = NA, stringsAsFactors = FALSE)
    ),
    "Random Forest" = expand.grid(
      ntree = c(100L, 200L),
      mtry = c(2L, 4L, 6L, 8L),
      nodesize = c(1L, 5L),
      stringsAsFactors = FALSE
    ),
    "Bagging" = expand.grid(
      ntree = c(100L, 200L),
      nodesize = c(1L, 5L),
      stringsAsFactors = FALSE
    ),
    "XGBoost" = expand.grid(
      eta = c(0.05, 0.1),
      max_depth = c(4L, 6L, 8L),
      subsample = 0.8,
      colsample_bytree = c(0.8, 1.0),
      nrounds = 100L,
      stringsAsFactors = FALSE
    )
  )
}

grids <- get_grids()

format_param_str <- function(row_df) {
  keep <- names(row_df)[!vapply(row_df, function(v) is.na(v), logical(1))]
  paste(sprintf("%s=%s", keep, as.character(row_df[1, keep])), collapse = ", ")
}

# Jalur cepat khusus KNN: matriks jarak dihitung 1x per (fold, metric) untuk semua K
tune_knn_fast <- function(grid_df, scaler_type) {
  metrics <- unique(grid_df$metric)
  k_vals  <- sort(unique(as.integer(grid_df$k)))
  kmax    <- max(k_vals)

  fold_res <- run_parallel(active_folds, function(fid) {
    tr_i <- fo$train_idx[[fid]]; va_i <- fo$val_idx[[fid]]
    sc <- fit_scaler(sp$train[tr_i, sp$fitur], scaler_type)
    x_tr <- apply_scaler(sp$train[tr_i, sp$fitur], sc)
    x_va <- apply_scaler(sp$train[va_i, sp$fitur], sc)
    y_tr <- sp$train$Class[tr_i]; y_va <- sp$train$Class[va_i]

    out_rows <- list()
    for (mt in metrics) {
      t0 <- proc.time()[3]
      nn <- knn_neighbors(x_va, x_tr, method = mt, kmax = kmax)
      t_dist <- proc.time()[3] - t0
      for (kv in k_vals) {
        t1 <- proc.time()[3]
        pr <- knn_vote(nn, y_tr, k = kv)
        t_v <- proc.time()[3] - t1
        ev <- eval_metrics(pr, y_va, sp$kelas)
        out_rows[[length(out_rows) + 1L]] <- data.frame(
          metric = mt, k = kv, fold_id = fid,
          Akurasi = ev$akurasi, Macro_F1 = ev$macro_f1,
          Waktu_dtk = as.numeric(t_dist + t_v), stringsAsFactors = FALSE
        )
      }
    }
    do.call(rbind, out_rows)
  }, export_vars = c("sp", "fo", "active_folds", "metrics", "k_vals", "kmax", "scaler_type"))

  raw_df <- do.call(rbind, fold_res)
  summary_list <- lapply(seq_len(nrow(grid_df)), function(gi) {
    g <- grid_df[gi, , drop = FALSE]
    sub <- raw_df[raw_df$metric == g$metric & raw_df$k == g$k, ]
    data.frame(
      Model = "KNN", Grid_ID = gi,
      Konfigurasi = format_param_str(g),
      Scaler = scaler_type,
      Mean_Macro_F1 = mean(sub$Macro_F1),
      SD_Macro_F1   = sd(sub$Macro_F1),
      Mean_Akurasi  = mean(sub$Akurasi),
      SD_Akurasi    = sd(sub$Akurasi),
      Mean_Waktu_dtk = mean(sub$Waktu_dtk),
      stringsAsFactors = FALSE
    )
  })
  do.call(rbind, summary_list)
}

tune_generic_model <- function(model_name, grid_df, scaler_type) {
  tasks <- expand.grid(gi = seq_len(nrow(grid_df)), fid = active_folds, KEEP.OUT.ATTRS = FALSE)
  task_list <- split(tasks, seq_len(nrow(tasks)))

  res_list <- run_parallel(task_list, function(tk) {
    g   <- grid_df[tk$gi, , drop = FALSE]
    fid <- tk$fid
    tr_i <- fo$train_idx[[fid]]; va_i <- fo$val_idx[[fid]]
    sc   <- fit_scaler(sp$train[tr_i, sp$fitur], scaler_type)
    x_tr <- apply_scaler(sp$train[tr_i, sp$fitur], sc)
    x_va <- apply_scaler(sp$train[va_i, sp$fitur], sc)
    y_tr <- sp$train$Class[tr_i]; y_va <- sp$train$Class[va_i]

    fp <- fit_predict_model(model_name, as.list(g), x_tr, y_tr, x_va, sp$kelas, seed = SEED_SPLIT)
    ev <- eval_metrics(fp$pred, y_va, sp$kelas)
    data.frame(
      gi = tk$gi, fid = fid,
      Akurasi = ev$akurasi, Macro_F1 = ev$macro_f1,
      Waktu_dtk = fp$train_time + fp$pred_time
    )
  }, export_vars = c("sp", "fo", "grid_df", "model_name", "scaler_type"))

  raw_df <- do.call(rbind, res_list)
  summary_list <- lapply(seq_len(nrow(grid_df)), function(gi) {
    g <- grid_df[gi, , drop = FALSE]
    sub <- raw_df[raw_df$gi == gi, ]
    data.frame(
      Model = model_name, Grid_ID = gi,
      Konfigurasi = format_param_str(g),
      Scaler = scaler_type,
      Mean_Macro_F1 = mean(sub$Macro_F1),
      SD_Macro_F1   = sd(sub$Macro_F1),
      Mean_Akurasi  = mean(sub$Akurasi),
      SD_Akurasi    = sd(sub$Akurasi),
      Mean_Waktu_dtk = mean(sub$Waktu_dtk),
      stringsAsFactors = FALSE
    )
  })
  do.call(rbind, summary_list)
}

all_tuning <- list()
best_rows  <- list()

for (nm in MODEL_ORDER) {
  grid_df     <- grids[[nm]]
  scaler_type <- unname(model_scaler[nm])
  fp_cache <- paste(sp$fingerprint, fo$fold_fingerprint, QUICK_MODE, nm, scaler_type,
                    paste(capture.output(str(grid_df)), collapse = ""), sep = "|")
  cache_file <- file.path(out, sprintf("cache_tuning_%s.rds", gsub(" ", "_", tolower(nm))))

  t0 <- Sys.time()
  if (file.exists(cache_file)) {
    obj <- readRDS(cache_file)
    if (identical(obj$fp, fp_cache)) {
      df_res <- obj$res
      cat(sprintf("[CACHE] %-14s (%d kombinasi) dimuat.\n", nm, nrow(grid_df)))
    } else {
      cat(sprintf("[TUNING] %-14s (%d kombinasi x %d fold)...\n", nm, nrow(grid_df), length(active_folds)))
      df_res <- if (nm == "KNN") tune_knn_fast(grid_df, scaler_type) else tune_generic_model(nm, grid_df, scaler_type)
      saveRDS(list(fp = fp_cache, res = df_res), cache_file)
    }
  } else {
    cat(sprintf("[TUNING] %-14s (%d kombinasi x %d fold)...\n", nm, nrow(grid_df), length(active_folds)))
    df_res <- if (nm == "KNN") tune_knn_fast(grid_df, scaler_type) else tune_generic_model(nm, grid_df, scaler_type)
    saveRDS(list(fp = fp_cache, res = df_res), cache_file)
  }
  el <- as.numeric(difftime(Sys.time(), t0, units = "secs"))

  # Pilih terbaik menurut Mean_Macro_F1 (Mean_Akurasi sebagai tie-break)
  ord <- order(-round(df_res$Mean_Macro_F1, 6), -round(df_res$Mean_Akurasi, 6))
  df_res <- df_res[ord, ]
  rownames(df_res) <- NULL
  all_tuning[[nm]] <- df_res

  best_gi <- df_res$Grid_ID[1]
  best_param_df <- grid_df[best_gi, , drop = FALSE]
  # Pastikan semua kolom parameter tersedia agar mudah dibaca skrip berikutnya
  param_cols <- c("cp", "minsplit", "maxdepth", "usekernel", "laplace", "adjust",
                  "metric", "k", "kernel", "cost", "gamma", "degree", "coef0",
                  "ntree", "mtry", "nodesize", "eta", "max_depth", "subsample",
                  "colsample_bytree", "nrounds")
  full_p <- as.data.frame(setNames(replicate(length(param_cols), NA, simplify = FALSE), param_cols))
  for (cn in names(best_param_df)) full_p[[cn]] <- best_param_df[[cn]]

  best_rows[[nm]] <- cbind(
    data.frame(
      Model = nm,
      Scaler = scaler_type,
      Konfigurasi = df_res$Konfigurasi[1],
      CV_Macro_F1 = round(df_res$Mean_Macro_F1[1], 4),
      CV_Akurasi  = round(df_res$Mean_Akurasi[1], 4),
      Split_Fingerprint = sp$fingerprint,
      Fold_Fingerprint  = fo$fold_fingerprint,
      stringsAsFactors = FALSE
    ),
    full_p
  )
  cat(sprintf("   -> Terpilih: %s | Macro-F1: %.2f%% | Akurasi: %.2f%% (%.1f dtk)\n",
              df_res$Konfigurasi[1], df_res$Mean_Macro_F1[1], df_res$Mean_Akurasi[1], el))
}

tuning_all_df <- do.call(rbind, all_tuning)
param_best_df <- do.call(rbind, best_rows)
rownames(tuning_all_df) <- NULL
rownames(param_best_df) <- NULL

write.csv(tuning_all_df, file.path(out, "tuning_hasil.csv"), row.names = FALSE)
write.csv(param_best_df, file.path(out, "parameter_terpilih.csv"), row.names = FALSE)
cat("\nSELESAI 10_tuning.R -> Tersimpan di", normalizePath(out), "\n")