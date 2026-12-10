# ==============================================================================
# patch_14_15.R (Versi Cepat ~3-5 Menit)
# 1. Perluas grid SVM khusus skenario [none] (tuning 5-fold -> evaluasi penuh 25-fold)
#    + perbaiki sumbu Y grafik_studi_normalisasi.png (ylim 70-96.5)
# 2. Ganti PCA 95% dengan PCA 5 & 6 komponen tetap pada reduksi_fitur.csv
# 3. Sinkronkan tabel artikel lewat 16_rekap.R
# ==============================================================================
Sys.unsetenv("DRYBEAN_QUICK")
source("00_common.R")
pkg_needed(c("caret", "naivebayes", "e1071", "randomForest", "xgboost", "ggplot2"))
set_workdir()
save_session_info("patch_14_15.R")

sp  <- load_split(); cek_split(sp)
fo  <- load_folds(sp)
active_folds <- get_active_fold_ids(fo)
tune_folds   <- active_folds[seq_len(min(5L, length(active_folds)))] # 5-fold Repeat 1 untuk seleksi cepat

X_tr_raw <- sp$train[sp$fitur]
y_tr     <- sp$train$Class
X_te_raw <- sp$test[sp$fitur]
y_te     <- sp$test$Class

# ==============================================================================
# BAGIAN A: PATCH SVM SKENARIO [none] PADA STUDI NORMALISASI + GRAFIK
# ==============================================================================
cat("\n=== [PATCH 1/2] MEMPERLUAS GRID SVM SKENARIO [none] ===\n")
norm_dir  <- siapkan_output("normalization_study")
norm_file <- file.path(norm_dir, "studi_normalisasi.csv")
stopifnot(file.exists(norm_file))
if (!file.exists(file.path(norm_dir, "studi_normalisasi.bak.csv"))) {
  file.copy(norm_file, file.path(norm_dir, "studi_normalisasi.bak.csv"), overwrite = TRUE)
}
norm_df <- read.csv(norm_file, stringsAsFactors = FALSE)

sc_code    <- "none"
cost_grid  <- c(100, 500, 1000, 5000)
gamma_mult <- c(5, 10, 20, 50)
base_gamma <- estimate_rbf_gamma(X_tr_raw)
grid_df    <- expand.grid(cost = cost_grid, gmult = gamma_mult, stringsAsFactors = FALSE)
grid_df$gamma <- grid_df$gmult * base_gamma

cat(sprintf("-> Seleksi kandidat SVM [none] (%d kandidat x %d lipatan)...\n",
            nrow(grid_df), length(tune_folds)))

tune_res <- run_parallel(tune_folds, function(fid) {
  tr_i <- fo$train_idx[[fid]]; va_i <- fo$val_idx[[fid]]
  xtr  <- X_tr_raw[tr_i, , drop = FALSE]; ytr <- y_tr[tr_i]
  xva  <- X_tr_raw[va_i, , drop = FALSE]; yva <- y_tr[va_i]
  
  vapply(seq_len(nrow(grid_df)), function(gi) {
    p <- list(kernel = "Radial", cost = grid_df$cost[gi], gamma = grid_df$gamma[gi])
    fp <- fit_predict_model("SVM", p, xtr, ytr, xva, sp$kelas, seed = SEED_SPLIT)
    ev <- eval_metrics(fp$pred, yva, sp$kelas)
    c(acc = ev$akurasi, f1 = ev$macro_f1)
  }, numeric(2))
}, export_vars = c("grid_df", "X_tr_raw", "y_tr", "fo", "sp"))

f1_tune  <- do.call(rbind, lapply(tune_res, function(m) m["f1", ]))
acc_tune <- do.call(rbind, lapply(tune_res, function(m) m["acc", ]))
ord_best <- order(-colMeans(f1_tune), -colMeans(acc_tune), grid_df$cost, grid_df$gamma)
best     <- grid_df[ord_best[1], ]

cat(sprintf("-> Terpilih: cost=%g, gamma=%.4g (gmult=%gx). Evaluasi penuh 25 lipatan...\n",
            best$cost, best$gamma, best$gmult))

p_best <- list(kernel = "Radial", cost = best$cost, gamma = best$gamma)
cv_25 <- run_parallel(active_folds, function(fid) {
  tr_i <- fo$train_idx[[fid]]; va_i <- fo$val_idx[[fid]]
  fp <- fit_predict_model("SVM", p_best,
                          X_tr_raw[tr_i, , drop = FALSE], y_tr[tr_i],
                          X_tr_raw[va_i, , drop = FALSE], sp$kelas, seed = SEED_SPLIT)
  ev <- eval_metrics(fp$pred, y_tr[va_i], sp$kelas)
  data.frame(Akurasi = ev$akurasi, Macro_F1 = ev$macro_f1)
}, export_vars = c("p_best", "X_tr_raw", "y_tr", "fo", "sp"))
cv_25_df <- do.call(rbind, cv_25)

fp_te <- fit_predict_model("SVM", p_best, X_tr_raw, y_tr, X_te_raw, sp$kelas, seed = SEED_SPLIT)
ev_te <- eval_metrics(fp_te$pred, y_te, sp$kelas)

param_str <- sprintf("kernel=Radial, cost=%g, gamma=%.4g", best$cost, best$gamma)
svm_none_row <- data.frame(
  Model              = "SVM",
  Skenario_Kode      = "none",
  Skenario           = "Mentah (Tanpa Scaling)",
  Parameter_Terpilih = param_str,
  CV_Akurasi_Mean    = round(mean(cv_25_df$Akurasi), 2),
  CV_Akurasi_SD      = round(sd(cv_25_df$Akurasi), 2),
  CV_Macro_F1_Mean   = round(mean(cv_25_df$Macro_F1), 2),
  CV_Macro_F1_SD     = round(sd(cv_25_df$Macro_F1), 2),
  Holdout_Akurasi    = round(ev_te$akurasi, 2),
  Holdout_Macro_F1   = round(ev_te$macro_f1, 2),
  stringsAsFactors   = FALSE
)
cat(sprintf("   [none  ] SVM | CV Acc: %6.2f%% (±%.2f) | Holdout Acc: %6.2f%% | Macro-F1: %6.2f%% (%s)\n",
            mean(cv_25_df$Akurasi), sd(cv_25_df$Akurasi), ev_te$akurasi, ev_te$macro_f1, param_str))

# Timpa hanya baris SVM pada skenario "none" (minmax & zscore tetap dipertahankan)
norm_keep <- norm_df[!(norm_df$Model == "SVM" & norm_df$Skenario_Kode == "none"), ]
norm_new  <- rbind(norm_keep, svm_none_row)
norm_new$ord_sc  <- match(norm_new$Skenario_Kode, c("none", "minmax", "zscore"))
norm_new$ord_mod <- match(norm_new$Model, MODEL_ORDER)
norm_new <- norm_new[order(norm_new$ord_sc, norm_new$ord_mod), ]
norm_new$ord_sc <- NULL; norm_new$ord_mod <- NULL
rownames(norm_new) <- NULL
write.csv(norm_new, norm_file, row.names = FALSE)

# Gambar ulang grafik dengan sumbu Y dari 70% agar KNN mentah (72.70%) terlihat utuh
norm_new$Skenario <- factor(norm_new$Skenario,
                            levels = c("Mentah (Tanpa Scaling)", "Min-Max Scaling", "Standardisasi Z-Score"))
p_norm <- ggplot2::ggplot(norm_new, ggplot2::aes(x = Model, y = Holdout_Akurasi, fill = Skenario)) +
  ggplot2::geom_col(position = ggplot2::position_dodge(width = 0.78), width = 0.7) +
  ggplot2::geom_text(ggplot2::aes(label = sprintf("%.1f", Holdout_Akurasi)),
                     position = ggplot2::position_dodge(width = 0.78),
                     vjust = -0.35, size = 2.6) +
  ggplot2::coord_cartesian(ylim = c(70, 96.5)) +
  ggplot2::scale_y_continuous(breaks = seq(70, 95, by = 5)) +
  ggplot2::theme_minimal(base_size = 11) +
  ggplot2::labs(title = "Studi Normalisasi dengan Penyetelan Hiperparameter Independen",
                subtitle = "Perbandingan Data Mentah, Min-Max, dan Z-Score pada Data Uji (Sumbu Y: 70%-96,5%)",
                x = NULL, y = "Akurasi Hold-Out (%)", fill = "Skenario Skala") +
  ggplot2::theme(axis.text.x = ggplot2::element_text(angle = 20, hjust = 1),
                 legend.position = "top",
                 plot.title = ggplot2::element_text(face = "bold", hjust = 0.5),
                 plot.subtitle = ggplot2::element_text(hjust = 0.5))
simpan_plot(p_norm, file.path(norm_dir, "grafik_studi_normalisasi.png"), 10, 5.8)

# ==============================================================================
# BAGIAN B: PATCH PCA JUMLAH KOMPONEN TETAP (5 & 6 PC) PADA SKRIP 15
# ==============================================================================
cat("\n=== [PATCH 2/2] MENJALANKAN PCA KOMPONEN TETAP (5 PC & 6 PC) ===\n")
feat_dir <- siapkan_output("feature_analysis")
red_file <- file.path(feat_dir, "reduksi_fitur.csv")
stopifnot(file.exists(red_file))
if (!file.exists(file.path(feat_dir, "reduksi_fitur.bak.csv"))) {
  file.copy(red_file, file.path(feat_dir, "reduksi_fitur.bak.csv"), overwrite = TRUE)
}
red_df <- read.csv(red_file, stringsAsFactors = FALSE)

param_file <- file.path(OUT_ROOT, "tuning", "parameter_terpilih.csv")
params_df  <- read.csv(param_file, stringsAsFactors = FALSE)
get_model_param <- function(nm) as.list(params_df[params_df$Model == nm, , drop = FALSE])

prep_fixed_pca <- function(n_pc, x_tr, x_ev, sc_type) {
  pca <- prcomp(x_tr, center = TRUE, scale. = TRUE)
  tr_pc <- as.data.frame(pca$x[, seq_len(n_pc), drop = FALSE])
  ev_pc <- as.data.frame(predict(pca, newdata = x_ev)[, seq_len(n_pc), drop = FALSE])
  sc <- fit_scaler(tr_pc, sc_type)
  list(tr = apply_scaler(tr_pc, sc), ev = apply_scaler(ev_pc, sc), n_feat = as.integer(n_pc))
}

pca_specs <- list("3a_PCA_5_Komponen" = 5L, "3b_PCA_6_Komponen" = 6L)
target_models <- c("Naive Bayes", "KNN", "SVM", "XGBoost")
pca_rows <- list()

for (md in names(pca_specs)) {
  n_pc <- pca_specs[[md]]
  for (nm in target_models) {
    sc_type <- if (nm %in% c("KNN", "SVM")) "minmax" else "none"
    p_list  <- get_model_param(nm)
    
    cv_res <- run_parallel(active_folds, function(fid) {
      tr_i <- fo$train_idx[[fid]]; va_i <- fo$val_idx[[fid]]
      xtr <- X_tr_raw[tr_i, , drop = FALSE]; ytr <- y_tr[tr_i]
      vw  <- prep_fixed_pca(n_pc, xtr, X_tr_raw[va_i, , drop = FALSE], sc_type)
      p_use <- if (nm == "SVM") adapt_svm_params(p_list, vw$tr, xtr, sc_type) else p_list
      fp <- fit_predict_model(nm, p_use, vw$tr, ytr, vw$ev, sp$kelas, seed = SEED_SPLIT)
      ev <- eval_metrics(fp$pred, y_tr[va_i], sp$kelas)
      data.frame(Akurasi = ev$akurasi, Macro_F1 = ev$macro_f1)
    }, export_vars = c("n_pc", "nm", "sc_type", "p_list", "X_tr_raw", "y_tr", "fo", "sp", "prep_fixed_pca"))
    
    cv_df <- do.call(rbind, cv_res)
    
    vw_te <- prep_fixed_pca(n_pc, X_tr_raw, X_te_raw, sc_type)
    p_te  <- if (nm == "SVM") adapt_svm_params(p_list, vw_te$tr, X_tr_raw, sc_type) else p_list
    fp_te <- fit_predict_model(nm, p_te, vw_te$tr, y_tr, vw_te$ev, sp$kelas, seed = SEED_SPLIT)
    ev_te <- eval_metrics(fp_te$pred, y_te, sp$kelas)
    
    key <- paste(md, nm, sep = "_")
    pca_rows[[key]] <- data.frame(
      Skenario_Reduksi     = md,
      Model                = nm,
      Jumlah_Fitur_Holdout = as.integer(n_pc),
      CV_Akurasi_Mean      = round(mean(cv_df$Akurasi), 2),
      CV_Akurasi_SD        = round(sd(cv_df$Akurasi), 2),
      CV_Macro_F1_Mean     = round(mean(cv_df$Macro_F1), 2),
      CV_Macro_F1_SD       = round(sd(cv_df$Macro_F1), 2),
      Holdout_Akurasi      = round(ev_te$akurasi, 2),
      Holdout_Macro_F1     = round(ev_te$macro_f1, 2),
      Waktu_Total_dtk      = round(fp_te$train_time + fp_te$pred_time, 3),
      Delta_CV_MacroF1_vs16      = NA_real_,
      Delta_Holdout_Akurasi_vs16 = NA_real_,
      stringsAsFactors     = FALSE
    )
    cat(sprintf("[REDUKSI] %-20s | %-12s (p=%d) | CV Macro-F1: %6.2f%% (±%.2f) | Holdout Acc: %6.2f%%\n",
                md, nm, n_pc, mean(cv_df$Macro_F1), sd(cv_df$Macro_F1), ev_te$akurasi))
  }
}

red_keep <- red_df[!red_df$Skenario_Reduksi %in% c("3_PCA_95_Varians", "3a_PCA_5_Komponen", "3b_PCA_6_Komponen"), ]
red_new  <- rbind(red_keep, do.call(rbind, pca_rows))
scen_ord <- c("1_Semua_Fitur_16", "2_Filter_Korelasi_095",
              "3a_PCA_5_Komponen", "3b_PCA_6_Komponen", "4_Top8_Permutation_Imp")
red_new <- red_new[order(match(red_new$Skenario_Reduksi, scen_ord),
                         match(red_new$Model, target_models)), ]
rownames(red_new) <- NULL

base <- red_new[red_new$Skenario_Reduksi == "1_Semua_Fitur_16",
                c("Model", "CV_Macro_F1_Mean", "Holdout_Akurasi")]
red_new$Delta_CV_MacroF1_vs16 <- round(
  red_new$CV_Macro_F1_Mean - base$CV_Macro_F1_Mean[match(red_new$Model, base$Model)], 2)
red_new$Delta_Holdout_Akurasi_vs16 <- round(
  red_new$Holdout_Akurasi - base$Holdout_Akurasi[match(red_new$Model, base$Model)], 2)
write.csv(red_new, red_file, row.names = FALSE)

# ==============================================================================
# BAGIAN C: SINKRONISASI TABEL REKAP UTAMA (16_rekap.R)
# ==============================================================================
cat("\n=== MENYINKRONKAN TABEL ARTIKEL MELALUI 16_rekap.R ===\n")
source("16_rekap.R")
cat("\nSELESAI SEMUA PATCH!\n")