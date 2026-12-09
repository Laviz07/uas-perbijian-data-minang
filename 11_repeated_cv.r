# ==============================================================================
# 11_repeated_cv.R - Estimasi Kinerja Repeated Stratified 5-Fold (25 Lipatan)
# - Memakai parameter terpilih dari parameter_terpilih.csv
# - Scaler dipasang ulang di dalam tiap lipatan latih (mencegah data leakage)
# - Menghasilkan 25 skor per model -> Mean, SD, CI 95% (Nadeau-Bengio & Naive)
# ==============================================================================
source("00_common.R")
pkg_needed(c("caret", "rpart", "naivebayes", "e1071", "randomForest", "xgboost"))
set_workdir()
save_session_info("11_repeated_cv.R")

sp  <- load_split(); cek_split(sp)
fo  <- load_folds(sp)
out <- siapkan_output("repeated_cv")
active_folds <- get_active_fold_ids(fo)

param_file <- file.path(OUT_ROOT, "tuning", "parameter_terpilih.csv")
stopifnot(file.exists(param_file))
params_df <- read.csv(param_file, stringsAsFactors = FALSE)
stopifnot(identical(params_df$Split_Fingerprint[1], sp$fingerprint),
          identical(params_df$Fold_Fingerprint[1], fo$fold_fingerprint))

cat(sprintf("Menjalankan Repeated CV pada %d lipatan untuk %d model...\n",
            length(active_folds), nrow(params_df)))

all_fold_scores <- list()
summary_rows    <- list()

for (i in seq_len(nrow(params_df))) {
  row_p <- params_df[i, , drop = FALSE]
  nm    <- row_p$Model
  sc_m  <- row_p$Scaler
  p_list <- as.list(row_p)

  t0 <- Sys.time()
  fold_res <- run_parallel(active_folds, function(fid) {
    tr_i <- fo$train_idx[[fid]]; va_i <- fo$val_idx[[fid]]
    sc   <- fit_scaler(sp$train[tr_i, sp$fitur], sc_m)
    x_tr <- apply_scaler(sp$train[tr_i, sp$fitur], sc)
    x_va <- apply_scaler(sp$train[va_i, sp$fitur], sc)
    y_tr <- sp$train$Class[tr_i]; y_va <- sp$train$Class[va_i]

    fp <- fit_predict_model(nm, p_list, x_tr, y_tr, x_va, sp$kelas, seed = SEED_SPLIT)
    ev <- eval_metrics(fp$pred, y_va, sp$kelas)

    data.frame(
      Model = nm,
      Fold_Name = fo$fold_names[fid],
      Repeat = fo$rep_id[fid],
      Fold   = fo$fold_id[fid],
      N_Train_Fold = length(tr_i),
      N_Val_Fold   = length(va_i),
      Akurasi         = ev$akurasi,
      Macro_Precision = ev$macro_precision,
      Macro_Recall    = ev$macro_recall,
      Macro_F1        = ev$macro_f1,
      Waktu_Latih_dtk = fp$train_time,
      Waktu_Pred_dtk  = fp$pred_time,
      stringsAsFactors = FALSE
    )
  }, export_vars = c("sp", "fo", "nm", "sc_m", "p_list"))

  df_m <- do.call(rbind, fold_res)
  all_fold_scores[[nm]] <- df_m

  ci_acc <- calc_ci95(df_m$Akurasi, k_folds = fo$k)
  ci_f1  <- calc_ci95(df_m$Macro_F1, k_folds = fo$k)
  el <- as.numeric(difftime(Sys.time(), t0, units = "secs"))

  summary_rows[[nm]] <- data.frame(
    Model = nm,
    Konfigurasi = row_p$Konfigurasi,
    Scaler = sc_m,
    Jumlah_Lipatan = nrow(df_m),
    Acc_Mean = round(ci_acc$Mean, 2),
    Acc_SD   = round(ci_acc$SD, 2),
    Acc_CI95_NB_Lower = round(ci_acc$CI95_NB_Lower, 2),
    Acc_CI95_NB_Upper = round(ci_acc$CI95_NB_Upper, 2),
    Acc_CI95_Naive_Lower = round(ci_acc$CI95_Naive_Lower, 2),
    Acc_CI95_Naive_Upper = round(ci_acc$CI95_Naive_Upper, 2),
    F1_Mean = round(ci_f1$Mean, 2),
    F1_SD   = round(ci_f1$SD, 2),
    F1_CI95_NB_Lower = round(ci_f1$CI95_NB_Lower, 2),
    F1_CI95_NB_Upper = round(ci_f1$CI95_NB_Upper, 2),
    F1_CI95_Naive_Lower = round(ci_f1$CI95_Naive_Lower, 2),
    F1_CI95_Naive_Upper = round(ci_f1$CI95_Naive_Upper, 2),
    Mean_Waktu_Latih_dtk = round(mean(df_m$Waktu_Latih_dtk), 3),
    Mean_Waktu_Pred_dtk  = round(mean(df_m$Waktu_Pred_dtk), 3),
    Split_Fingerprint = sp$fingerprint,
    Fold_Fingerprint  = fo$fold_fingerprint,
    stringsAsFactors = FALSE
  )
  cat(sprintf("%-14s | Acc: %.2f ± %.2f%% [CI95 NB: %.2f-%.2f] | Macro-F1: %.2f ± %.2f%% (%.1f dtk)\n",
              nm, ci_acc$Mean, ci_acc$SD, ci_acc$CI95_NB_Lower, ci_acc$CI95_NB_Upper,
              ci_f1$Mean, ci_f1$SD, el))
}

skor_fold_df <- do.call(rbind, all_fold_scores)
ringkasan_df <- do.call(rbind, summary_rows)
ringkasan_df <- ringkasan_df[order(match(ringkasan_df$Model, MODEL_ORDER)), ]
rownames(skor_fold_df) <- NULL
rownames(ringkasan_df) <- NULL

write.csv(skor_fold_df, file.path(out, "cv_skor_per_fold.csv"), row.names = FALSE)
write.csv(ringkasan_df, file.path(out, "cv_ringkasan.csv"), row.names = FALSE)
cat("\nSELESAI 11_repeated_cv.R -> Tersimpan di", normalizePath(out), "\n")