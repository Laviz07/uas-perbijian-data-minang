# ==============================================================================
# 14_normalization_study.R - Studi Normalisasi yang Adil
# - Membandingkan 3 skenario skala: Mentah ("none"), Min-Max ("minmax"), Z-score ("zscore")
# - Setiap pasangan (Model, Skenario Skala) melakukan TUNING HIPERPARAMETER SENDIRI
#   di dalam data latih (gamma SVM diskalakan adaptif terhadap median jarak kuadrat
#   pada masing-masing skenario skala agar tidak kolaps seperti 26,19%)
# - Menguji baik model sensitif skala (KNN, SVM) maupun model invarian skala
#   (Decision Tree, Naive Bayes, Random Forest, Bagging, XGBoost)
# ==============================================================================
source("00_common.R")
pkg_needed(c("caret", "rpart", "naivebayes", "e1071", "randomForest", "xgboost", "ggplot2"))
set_workdir()
save_session_info("14_normalization_study.R")

sp  <- load_split(); cek_split(sp)
fo  <- load_folds(sp)
out <- siapkan_output("normalization_study")
active_folds <- get_active_fold_ids(fo)

scenarios <- c("none", "minmax", "zscore")
scenario_labels <- c(none = "Mentah (Tanpa Scaling)", minmax = "Min-Max Scaling", zscore = "Standardisasi Z-Score")

# Grid kandidat per model yang sensitif terhadap skala & model pembanding
get_norm_grid <- function(model_name, sc_type, x_train_example) {
  if (model_name == "SVM") {
    # Skala gamma relatif terhadap median jarak kuadrat pada skenario ini!
    g_base <- estimate_rbf_gamma(x_train_example, seed = SEED_TUNE)
    g_mult <- if (QUICK_MODE) c(0.5, 1, 2) else c(0.1, 0.5, 1, 2, 5)
    c_vals <- if (QUICK_MODE) c(1, 10) else c(1, 10, 100)
    return(expand.grid(kernel = "Radial", cost = c_vals, gamma = g_base * g_mult,
                       degree = NA, coef0 = NA, stringsAsFactors = FALSE))
  }
  if (model_name == "KNN") {
    k_vals <- if (QUICK_MODE) c(7L, 11L) else c(5L, 7L, 9L, 11L, 13L)
    return(expand.grid(metric = c("Euclidean", "Minkowski"), k = k_vals, stringsAsFactors = FALSE))
  }
  if (model_name == "Decision Tree") {
    cp_v <- if (QUICK_MODE) c(0.00044) else c(0.0001, 0.00044, 0.001)
    return(expand.grid(cp = cp_v, minsplit = 20L, maxdepth = 15L, stringsAsFactors = FALSE))
  }
  if (model_name == "Naive Bayes") {
    return(data.frame(usekernel = FALSE, laplace = 0, adjust = 1, stringsAsFactors = FALSE))
  }
  if (model_name == "Random Forest") {
    return(data.frame(ntree = 100L, mtry = 4L, nodesize = 1L, stringsAsFactors = FALSE))
  }
  if (model_name == "Bagging") {
    return(data.frame(ntree = 100L, nodesize = 1L, stringsAsFactors = FALSE))
  }
  if (model_name == "XGBoost") {
    return(data.frame(eta = 0.1, max_depth = 6L, subsample = 0.8,
                      colsample_bytree = 0.8, nrounds = 100L, stringsAsFactors = FALSE))
  }
}

study_rows <- list()

for (sc_type in scenarios) {
  # Contoh data terskala (hanya dari train) untuk menghitung gamma adaptif SVM
  sc_full_tr <- fit_scaler(sp$train[sp$fitur], sc_type)
  x_tr_scaled_full <- apply_scaler(sp$train[sp$fitur], sc_full_tr)
  x_te_scaled_full <- apply_scaler(sp$test[sp$fitur],  sc_full_tr)

  for (nm in MODEL_ORDER) {
    grid_df <- get_norm_grid(nm, sc_type, x_tr_scaled_full)

    # 1. Tuning di dalam lipatan CV
    tasks <- expand.grid(gi = seq_len(nrow(grid_df)), fid = active_folds, KEEP.OUT.ATTRS = FALSE)
    task_list <- split(tasks, seq_len(nrow(tasks)))

    cv_res <- run_parallel(task_list, function(tk) {
      g <- grid_df[tk$gi, , drop = FALSE]
      fid <- tk$fid
      tr_i <- fo$train_idx[[fid]]; va_i <- fo$val_idx[[fid]]
      sc_f <- fit_scaler(sp$train[tr_i, sp$fitur], sc_type)
      x_tr <- apply_scaler(sp$train[tr_i, sp$fitur], sc_f)
      x_va <- apply_scaler(sp$train[va_i, sp$fitur], sc_f)
      y_tr <- sp$train$Class[tr_i]; y_va <- sp$train$Class[va_i]

      fp <- fit_predict_model(nm, as.list(g), x_tr, y_tr, x_va, sp$kelas, seed = SEED_SPLIT)
      ev <- eval_metrics(fp$pred, y_va, sp$kelas)
      data.frame(gi = tk$gi, fid = fid, Akurasi = ev$akurasi, Macro_F1 = ev$macro_f1)
    }, export_vars = c("sp", "fo", "grid_df", "nm", "sc_type"))

    cv_df <- do.call(rbind, cv_res)
    agg <- aggregate(cbind(Macro_F1, Akurasi) ~ gi, data = cv_df, FUN = mean)
    agg_sd <- aggregate(cbind(Macro_F1, Akurasi) ~ gi, data = cv_df, FUN = sd)
    best_gi <- agg$gi[order(-round(agg$Macro_F1, 6), -round(agg$Akurasi, 6))[1]]
    best_g  <- grid_df[best_gi, , drop = FALSE]

    # 2. Evaluasi hold-out dengan parameter terbaik milik skenario ini
    fp_te <- fit_predict_model(nm, as.list(best_g), x_tr_scaled_full, sp$train$Class,
                               x_te_scaled_full, sp$kelas, seed = SEED_SPLIT)
    ev_te <- eval_metrics(fp_te$pred, sp$test$Class, sp$kelas)

    keep <- names(best_g)[!vapply(best_g, function(v) is.na(v), logical(1))]
    param_txt <- paste(sprintf("%s=%s", keep,
                               ifelse(vapply(best_g[1, keep], is.numeric, logical(1)),
                                      signif(as.numeric(best_g[1, keep]), 4),
                                      as.character(best_g[1, keep]))),
                       collapse = ", ")

    key <- paste(nm, sc_type, sep = "_")
    study_rows[[key]] <- data.frame(
      Model = nm,
      Skenario_Kode = sc_type,
      Skenario = unname(scenario_labels[sc_type]),
      Parameter_Terpilih = param_txt,
      CV_Akurasi_Mean  = round(agg$Akurasi[agg$gi == best_gi], 2),
      CV_Akurasi_SD    = round(agg_sd$Akurasi[agg_sd$gi == best_gi], 2),
      CV_Macro_F1_Mean = round(agg$Macro_F1[agg$gi == best_gi], 2),
      CV_Macro_F1_SD   = round(agg_sd$Macro_F1[agg_sd$gi == best_gi], 2),
      Holdout_Akurasi  = round(ev_te$akurasi, 2),
      Holdout_Macro_F1 = round(ev_te$macro_f1, 2),
      stringsAsFactors = FALSE
    )
    cat(sprintf("[%-6s] %-14s | CV Acc: %6.2f%% | Holdout Acc: %6.2f%% | Macro-F1: %6.2f%% (%s)\n",
                sc_type, nm, study_rows[[key]]$CV_Akurasi_Mean,
                study_rows[[key]]$Holdout_Akurasi, study_rows[[key]]$Holdout_Macro_F1, param_txt))
  }
}

norm_study_df <- do.call(rbind, study_rows)
rownames(norm_study_df) <- NULL
write.csv(norm_study_df, file.path(out, "studi_normalisasi.csv"), row.names = FALSE)

p_norm <- ggplot2::ggplot(norm_study_df, ggplot2::aes(x = Model, y = Holdout_Akurasi, fill = Skenario)) +
  ggplot2::geom_col(position = ggplot2::position_dodge(width = 0.8), width = 0.72) +
  ggplot2::coord_cartesian(ylim = c(85, 96)) +
  ggplot2::theme_minimal(base_size = 11) +
  ggplot2::labs(title = "Studi Normalisasi dengan Penyetelan Hiperparameter Independen",
                subtitle = "Perbandingan Data Mentah, Min-Max, dan Z-Score pada Data Uji",
                x = NULL, y = "Akurasi Hold-Out (%)", fill = "Skenario Skala") +
  ggplot2::theme(axis.text.x = ggplot2::element_text(angle = 25, hjust = 1, face = "bold"),
                 plot.title = ggplot2::element_text(face = "bold", hjust = 0.5),
                 plot.subtitle = ggplot2::element_text(hjust = 0.5),
                 legend.position = "top")
simpan_plot(p_norm, file.path(out, "grafik_studi_normalisasi.png"), 9.5, 5.5)

cat("\nSELESAI 14_normalization_study.R -> Tersimpan di", normalizePath(out), "\n")