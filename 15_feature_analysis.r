# ==============================================================================
# 15_feature_analysis.R - Analisis Korelasi, Redundansi (VIF), Pasangan Sulit,
#                         Reduksi Fitur, dan Ablasi Kelompok Morfologi
# REVISI: (1) fungsi helper dipindah ke 00_common.R (aman di Windows multi-core)
#         (2) peringkat Top-8 dihitung DI DALAM lipatan (tanpa kebocoran)
#         (3) gamma SVM disetarakan antar skenario fitur
#         (4) ablasi dievaluasi dengan CV (mean +- SD) selain hold-out
# ==============================================================================
source("00_common.R")
pkg_needed(c("caret", "naivebayes", "e1071", "randomForest", "xgboost", "ggplot2", "reshape2"))
set_workdir()
save_session_info("15_feature_analysis.R")

sp  <- load_split(); cek_split(sp)
fo  <- load_folds(sp)
out <- siapkan_output("feature_analysis")
active_folds <- get_active_fold_ids(fo)

X_tr_raw <- sp$train[sp$fitur]
y_tr     <- sp$train$Class
X_te_raw <- sp$test[sp$fitur]
y_te     <- sp$test$Class

# ------------------------------------------------------------------------------
# 1. MATRIKS KORELASI PEARSON & VIF (PADA DATA LATIH SAJA)
# ------------------------------------------------------------------------------
cor_mat <- cor(X_tr_raw, method = "pearson")
write.csv(round(cor_mat, 4), file.path(out, "korelasi_fitur.csv"))

# Hitung VIF setiap fitur: VIF_j = 1 / (1 - R^2_j)
vif_vals <- vapply(sp$fitur, function(f) {
  fml <- as.formula(paste(f, "~ ."))
  r2  <- summary(lm(fml, data = X_tr_raw))$r.squared
  if (r2 >= 0.999999) Inf else 1 / (1 - r2)
}, numeric(1))

# Peringkat Permutation Importance (Random Forest pada data latih)
set.seed(SEED_SPLIT)
rf_imp <- randomForest::randomForest(x = X_tr_raw, y = y_tr, ntree = 100L, mtry = 4L, importance = TRUE)
perm_imp <- randomForest::importance(rf_imp)[, "MeanDecreaseAccuracy"]
gini_imp <- randomForest::importance(rf_imp)[, "MeanDecreaseGini"]

vif_df <- data.frame(
  Fitur = sp$fitur,
  VIF = round(vif_vals, 2),
  Permutation_Importance = round(perm_imp[sp$fitur], 3),
  Gini_Importance = round(gini_imp[sp$fitur], 3),
  Jumlah_Korelasi_Tinggi_gt090 = vapply(sp$fitur, function(f) sum(abs(cor_mat[f, ]) > 0.90) - 1L, integer(1)),
  stringsAsFactors = FALSE
)
vif_df <- vif_df[order(-vif_df$VIF), ]
rownames(vif_df) <- NULL
write.csv(vif_df, file.path(out, "vif_fitur.csv"), row.names = FALSE)
cat("\n=== TOP VIF & MULTIKOLINEARITAS FITUR ===\n")
print(head(vif_df, 8), row.names = FALSE)

# Heatmap korelasi
cor_long <- reshape2::melt(round(cor_mat, 2))
p_cor <- ggplot2::ggplot(cor_long, ggplot2::aes(x = Var1, y = Var2, fill = value)) +
  ggplot2::geom_tile(color = "white") +
  ggplot2::scale_fill_gradient2(low = "#2166AC", mid = "white", high = "#B2182B", midpoint = 0, limits = c(-1, 1)) +
  ggplot2::theme_minimal(base_size = 9) +
  ggplot2::labs(title = "Matriks Korelasi Pearson Antar-Fitur (Data Latih)", x = NULL, y = NULL, fill = "r") +
  ggplot2::theme(axis.text.x = ggplot2::element_text(angle = 45, hjust = 1),
                 plot.title = ggplot2::element_text(face = "bold", hjust = 0.5))
simpan_plot(p_cor, file.path(out, "heatmap_korelasi_fitur.png"), 8.5, 7)

# ------------------------------------------------------------------------------
# 2. ANALISIS KUANTITATIF PASANGAN KELAS SULIT (DERMASON-SIRA & BARBUNYA-CALI)
# ------------------------------------------------------------------------------
analyze_pair <- function(cls1, cls2) {
  d1 <- X_tr_raw[y_tr == cls1, , drop = FALSE]
  d2 <- X_tr_raw[y_tr == cls2, , drop = FALSE]
  do.call(rbind, lapply(sp$fitur, function(f) {
    v1 <- d1[[f]]; v2 <- d2[[f]]
    s_pool <- sqrt(((length(v1) - 1) * var(v1) + (length(v2) - 1) * var(v2)) /
                     (length(v1) + length(v2) - 2))
    cohen_d <- if (s_pool > 0) (mean(v1) - mean(v2)) / s_pool else 0
    wt <- wilcox.test(v1, v2)
    data.frame(
      Pasangan = paste(cls1, "vs", cls2),
      Fitur = f,
      Mean_1 = signif(mean(v1), 4), SD_1 = signif(sd(v1), 4),
      Mean_2 = signif(mean(v2), 4), SD_2 = signif(sd(v2), 4),
      Cohens_d = round(cohen_d, 4),
      Abs_Cohens_d = round(abs(cohen_d), 4),
      Wilcox_p = signif(wt$p.value, 4),
      stringsAsFactors = FALSE
    )
  }))
}

pair_diff_df <- rbind(
  analyze_pair("DERMASON", "SIRA"),
  analyze_pair("BARBUNYA", "CALI")
)
pair_diff_df <- pair_diff_df[order(pair_diff_df$Pasangan, pair_diff_df$Abs_Cohens_d), ]
rownames(pair_diff_df) <- NULL
write.csv(pair_diff_df, file.path(out, "pasangan_kelas_sulit.csv"), row.names = FALSE)


# ------------------------------------------------------------------------------
# 3. REDUKSI FITUR: Semua 16, Filter Korelasi (|r|>0,95), PCA 95%, Top-8 Importance
#    Diuji pada NB, KNN, SVM, XGBoost dengan hiperparameter terpilih (tanpa tuning ulang).
#    Seluruh transformasi dipasang HANYA pada data latih tiap lipatan.
# ------------------------------------------------------------------------------
target_models <- c("Naive Bayes", "KNN", "SVM", "XGBoost")
param_file <- file.path(OUT_ROOT, "tuning", "parameter_terpilih.csv")
params_df <- if (file.exists(param_file)) read.csv(param_file, stringsAsFactors = FALSE) else NULL
if (is.null(params_df)) warning("parameter_terpilih.csv tidak ditemukan; memakai parameter cadangan.")

get_model_param <- function(nm) {
  if (!is.null(params_df) && nm %in% params_df$Model) {
    return(as.list(params_df[params_df$Model == nm, , drop = FALSE]))
  }
  switch(nm,
         "Naive Bayes" = list(usekernel = FALSE, laplace = 0, adjust = 1),
         "KNN"         = list(metric = "Minkowski", k = 11L),
         "SVM"         = list(kernel = "Radial", cost = 10, gamma = 1),
         "XGBoost"     = list(eta = 0.1, max_depth = 6L, subsample = 0.8, colsample_bytree = 0.8, nrounds = 100L))
}

red_modes <- c("1_Semua_Fitur_16", "2_Filter_Korelasi_095", "3_PCA_95_Varians", "4_Top8_Permutation_Imp")
red_rows  <- list()

for (md in red_modes) {
  for (nm in target_models) {
    sc_type <- if (nm %in% c("KNN", "SVM")) "minmax" else "none"
    p_list  <- get_model_param(nm)

    cv_res <- run_parallel(active_folds, function(fid) {
      tr_i <- fo$train_idx[[fid]]; va_i <- fo$val_idx[[fid]]
      xtr <- X_tr_raw[tr_i, , drop = FALSE]; ytr <- y_tr[tr_i]
      vw <- prep_feature_view(md, xtr, ytr, X_tr_raw[va_i, , drop = FALSE], sc_type)
      p_use <- if (nm == "SVM") adapt_svm_params(p_list, vw$tr, xtr, sc_type) else p_list
      fp <- fit_predict_model(nm, p_use, vw$tr, ytr, vw$ev, sp$kelas, seed = SEED_SPLIT)
      ev <- eval_metrics(fp$pred, y_tr[va_i], sp$kelas)
      data.frame(Akurasi = ev$akurasi, Macro_F1 = ev$macro_f1, n_feat = vw$n_feat)
    }, export_vars = c("md", "nm", "sc_type", "p_list", "X_tr_raw", "y_tr", "fo", "sp"))

    cv_df <- do.call(rbind, cv_res)

    vw_te <- prep_feature_view(md, X_tr_raw, y_tr, X_te_raw, sc_type)
    p_te  <- if (nm == "SVM") adapt_svm_params(p_list, vw_te$tr, X_tr_raw, sc_type) else p_list
    fp_te <- fit_predict_model(nm, p_te, vw_te$tr, y_tr, vw_te$ev, sp$kelas, seed = SEED_SPLIT)
    ev_te <- eval_metrics(fp_te$pred, y_te, sp$kelas)

    key <- paste(md, nm, sep = "_")
    red_rows[[key]] <- data.frame(
      Skenario_Reduksi = md,
      Model = nm,
      Jumlah_Fitur_Holdout = vw_te$n_feat,
      CV_Akurasi_Mean  = round(mean(cv_df$Akurasi), 2),
      CV_Akurasi_SD    = round(sd(cv_df$Akurasi), 2),
      CV_Macro_F1_Mean = round(mean(cv_df$Macro_F1), 2),
      CV_Macro_F1_SD   = round(sd(cv_df$Macro_F1), 2),
      Holdout_Akurasi  = round(ev_te$akurasi, 2),
      Holdout_Macro_F1 = round(ev_te$macro_f1, 2),
      Waktu_Total_dtk  = round(fp_te$train_time + fp_te$pred_time, 3),
      stringsAsFactors = FALSE
    )
    cat(sprintf("[REDUKSI] %-22s | %-12s (p=%2d) | CV Macro-F1: %6.2f%% | Holdout Acc: %6.2f%%\n",
                md, nm, vw_te$n_feat, mean(cv_df$Macro_F1), ev_te$akurasi))
  }
}

reduksi_df <- do.call(rbind, red_rows)
rownames(reduksi_df) <- NULL
# Selisih terhadap model yang memakai seluruh 16 fitur (per model)
base <- reduksi_df[reduksi_df$Skenario_Reduksi == "1_Semua_Fitur_16", c("Model", "CV_Macro_F1_Mean", "Holdout_Akurasi")]
reduksi_df$Delta_CV_MacroF1_vs16  <- round(reduksi_df$CV_Macro_F1_Mean -
                                             base$CV_Macro_F1_Mean[match(reduksi_df$Model, base$Model)], 2)
reduksi_df$Delta_Holdout_Akurasi_vs16 <- round(reduksi_df$Holdout_Akurasi -
                                                 base$Holdout_Akurasi[match(reduksi_df$Model, base$Model)], 2)
write.csv(reduksi_df, file.path(out, "reduksi_fitur.csv"), row.names = FALSE)

# ------------------------------------------------------------------------------
# 4. ABLASI KELOMPOK FITUR MORFOLOGI (CV + hold-out)
# ------------------------------------------------------------------------------
grp_dimensi  <- c("Area", "Perimeter", "MajorAxisLength", "MinorAxisLength", "ConvexArea", "EquivDiameter")
grp_geometri <- c("AspectRation", "Eccentricity", "Extent", "Solidity", "roundness", "Compactness")
grp_rasio    <- c("ShapeFactor1", "ShapeFactor2", "ShapeFactor3", "ShapeFactor4")

ablation_sets <- list(
  "Semua_Fitur (16)"       = sp$fitur,
  "Hanya_Dimensi (6)"      = grp_dimensi,
  "Hanya_Geometri (6)"     = grp_geometri,
  "Hanya_Rasio_Bentuk (4)" = grp_rasio,
  "Tanpa_Dimensi (10)"     = setdiff(sp$fitur, grp_dimensi),
  "Tanpa_Geometri (10)"    = setdiff(sp$fitur, grp_geometri),
  "Tanpa_Rasio_Bentuk (12)"= setdiff(sp$fitur, grp_rasio)
)

ablation_models <- c("SVM", "XGBoost")
abl_rows <- list()

for (ab_nm in names(ablation_sets)) {
  cols <- ablation_sets[[ab_nm]]
  for (nm in ablation_models) {
    sc_type <- if (nm == "SVM") "minmax" else "none"
    p_list  <- get_model_param(nm)

    cv_res <- run_parallel(active_folds, function(fid) {
      tr_i <- fo$train_idx[[fid]]; va_i <- fo$val_idx[[fid]]
      xtr <- X_tr_raw[tr_i, , drop = FALSE]; ytr <- y_tr[tr_i]
      sc  <- fit_scaler(xtr[, cols, drop = FALSE], sc_type)
      a_tr <- apply_scaler(xtr[, cols, drop = FALSE], sc)
      a_va <- apply_scaler(X_tr_raw[va_i, cols, drop = FALSE], sc)
      p_use <- if (nm == "SVM") adapt_svm_params(p_list, a_tr, xtr, sc_type) else p_list
      fp <- fit_predict_model(nm, p_use, a_tr, ytr, a_va, sp$kelas, seed = SEED_SPLIT)
      ev <- eval_metrics(fp$pred, y_tr[va_i], sp$kelas)
      tb <- ev$cm$table
      data.frame(Akurasi = ev$akurasi, Macro_F1 = ev$macro_f1,
                 Err_DS = tb["SIRA", "DERMASON"] + tb["DERMASON", "SIRA"],
                 Err_BC = tb["CALI", "BARBUNYA"] + tb["BARBUNYA", "CALI"])
    }, export_vars = c("cols", "nm", "sc_type", "p_list", "X_tr_raw", "y_tr", "fo", "sp"))
    cv_df <- do.call(rbind, cv_res)

    sc <- fit_scaler(X_tr_raw[, cols, drop = FALSE], sc_type)
    xtr_s <- apply_scaler(X_tr_raw[, cols, drop = FALSE], sc)
    xte_s <- apply_scaler(X_te_raw[, cols, drop = FALSE], sc)
    p_te  <- if (nm == "SVM") adapt_svm_params(p_list, xtr_s, X_tr_raw, sc_type) else p_list
    fp <- fit_predict_model(nm, p_te, xtr_s, y_tr, xte_s, sp$kelas, seed = SEED_SPLIT)
    ev <- eval_metrics(fp$pred, y_te, sp$kelas)

    tb <- ev$cm$table
    err_ds <- tb["SIRA", "DERMASON"] + tb["DERMASON", "SIRA"]
    err_bc <- tb["CALI", "BARBUNYA"] + tb["BARBUNYA", "CALI"]

    key <- paste(ab_nm, nm, sep = "_")
    abl_rows[[key]] <- data.frame(
      Skenario_Ablasi = ab_nm,
      Jumlah_Fitur = length(cols),
      Model = nm,
      CV_Akurasi_Mean  = round(mean(cv_df$Akurasi), 2),
      CV_Macro_F1_Mean = round(mean(cv_df$Macro_F1), 2),
      CV_Macro_F1_SD   = round(sd(cv_df$Macro_F1), 2),
      CV_Salah_Dermason_Sira_per_Lipatan = round(mean(cv_df$Err_DS), 2),
      CV_Salah_Barbunya_Cali_per_Lipatan = round(mean(cv_df$Err_BC), 2),
      Holdout_Akurasi  = round(ev$akurasi, 2),
      Holdout_Macro_F1 = round(ev$macro_f1, 2),
      Holdout_Salah_Dermason_Sira = as.integer(err_ds),
      Holdout_Salah_Barbunya_Cali = as.integer(err_bc),
      stringsAsFactors = FALSE
    )
    cat(sprintf("[ABLASI] %-24s | %-8s | CV Macro-F1: %6.2f%% | Holdout Acc: %6.2f%% | Err DS=%d, BC=%d\n",
                ab_nm, nm, mean(cv_df$Macro_F1), ev$akurasi, err_ds, err_bc))
  }
}

ablasi_df <- do.call(rbind, abl_rows)
rownames(ablasi_df) <- NULL
write.csv(ablasi_df, file.path(out, "ablasi_fitur.csv"), row.names = FALSE)

cat("\nSELESAI 15_feature_analysis.R -> Tersimpan di", normalizePath(out), "\n")
