# ==============================================================================
# 12_holdout_test.R - Ujian Akhir pada Data Uji Bersih (n = 2.707)
# - Melatih seluruh 7 model pada 100% data latih (10.836 sampel) memakai
#   hiperparameter terpilih dari 10_tuning.R
# - Menyimpan prediksi per sampel (holdout_prediksi.csv) untuk uji McNemar
# - Mencatat waktu latih dan waktu prediksi secara terpisah (waktu_komputasi.csv)
# ==============================================================================
source("00_common.R")
pkg_needed(c("caret", "rpart", "naivebayes", "e1071", "randomForest", "xgboost", "ggplot2"))
set_workdir()
save_session_info("12_holdout_test.R")

sp  <- load_split(); cek_split(sp)
fo  <- load_folds(sp)
out <- siapkan_output("holdout_test")

param_file <- file.path(OUT_ROOT, "tuning", "parameter_terpilih.csv")
stopifnot(file.exists(param_file))
params_df <- read.csv(param_file, stringsAsFactors = FALSE)
stopifnot(identical(params_df$Split_Fingerprint[1], sp$fingerprint))

pred_table <- data.frame(
  Index  = seq_len(nrow(sp$test)),
  Aktual = as.character(sp$test$Class),
  stringsAsFactors = FALSE
)

ringkasan_list <- list()
waktu_list     <- list()
per_kelas_list <- list()

for (i in seq_len(nrow(params_df))) {
  row_p <- params_df[i, , drop = FALSE]
  nm    <- row_p$Model
  sc_m  <- row_p$Scaler
  p_list <- as.list(row_p)

  # Fit scaler pada seluruh train, terapkan ke test (tanpa data leakage)
  sc   <- fit_scaler(sp$train[sp$fitur], sc_m)
  x_tr <- apply_scaler(sp$train[sp$fitur], sc)
  x_te <- apply_scaler(sp$test[sp$fitur], sc)
  y_tr <- sp$train$Class
  y_te <- sp$test$Class

  fp <- fit_predict_model(nm, p_list, x_tr, y_tr, x_te, sp$kelas, seed = SEED_SPLIT)
  ev <- eval_metrics(fp$pred, y_te, sp$kelas)

  col_nm <- gsub(" ", "_", nm)
  pred_table[[col_nm]] <- as.character(fp$pred)

  ringkasan_list[[nm]] <- data.frame(
    Model = nm,
    Konfigurasi = row_p$Konfigurasi,
    Scaler = sc_m,
    N_Train = nrow(sp$train),
    N_Test  = nrow(sp$test),
    Benar   = ev$benar,
    Akurasi         = round(ev$akurasi, 2),
    Macro_Precision = round(ev$macro_precision, 2),
    Macro_Recall    = round(ev$macro_recall, 2),
    Macro_F1        = round(ev$macro_f1, 2),
    Kappa           = round(ev$kappa, 4),
    Waktu_Latih_dtk = round(fp$train_time, 3),
    Waktu_Pred_dtk  = round(fp$pred_time, 3),
    Split_Fingerprint = sp$fingerprint,
    stringsAsFactors = FALSE
  )

  waktu_list[[nm]] <- data.frame(
    Model = nm,
    Scaler = sc_m,
    Waktu_Latih_dtk = round(fp$train_time, 4),
    Waktu_Pred_Total_dtk = round(fp$pred_time, 4),
    Waktu_Pred_Per_1000_Sampel_ms = round((fp$pred_time / nrow(sp$test)) * 1000 * 1000, 2),
    Throughput_Sampel_Per_Detik = ifelse(fp$pred_time > 0, round(nrow(sp$test) / fp$pred_time, 1), NA_real_),
    stringsAsFactors = FALSE
  )

  pk <- ev$per_kelas
  pk$Model <- nm
  pk$Precision <- round(pk$Precision, 2)
  pk$Recall    <- round(pk$Recall, 2)
  pk$F1        <- round(pk$F1, 2)
  per_kelas_list[[nm]] <- pk[, c("Model", "Kelas", "Support", "Precision", "Recall", "F1")]

  simpan_plot(
    plot_cm(ev$cm, sprintf("Confusion Matrix Hold-Out - %s (Acc: %.2f%%)", nm, ev$akurasi)),
    file.path(out, sprintf("cm_holdout_%s.png", tolower(col_nm))), 7.5, 6
  )

  cat(sprintf("%-14s | Benar: %4d/%d | Acc: %6.2f%% | Macro-F1: %6.2f%% | Latih: %6.3fs | Pred: %6.3fs\n",
              nm, ev$benar, nrow(sp$test), ev$akurasi, ev$macro_f1, fp$train_time, fp$pred_time))
}

holdout_df <- do.call(rbind, ringkasan_list)
holdout_df <- holdout_df[order(match(holdout_df$Model, MODEL_ORDER)), ]
waktu_df   <- do.call(rbind, waktu_list)
waktu_df   <- waktu_df[order(match(waktu_df$Model, MODEL_ORDER)), ]
pk_all_df  <- do.call(rbind, per_kelas_list)

rownames(holdout_df) <- NULL
rownames(waktu_df)   <- NULL
rownames(pk_all_df)  <- NULL

write.csv(pred_table, file.path(out, "holdout_prediksi.csv"), row.names = FALSE)
write.csv(holdout_df, file.path(out, "holdout_ringkasan.csv"), row.names = FALSE)
write.csv(waktu_df,   file.path(out, "waktu_komputasi.csv"), row.names = FALSE)
write.csv(pk_all_df,  file.path(out, "holdout_metrik_per_kelas.csv"), row.names = FALSE)

cat("\nSELESAI 12_holdout_test.R -> Tersimpan di", normalizePath(out), "\n")