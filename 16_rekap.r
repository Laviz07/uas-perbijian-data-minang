# ==============================================================================
# 16_rekap.R - Uji Keseragaman Data & Rekap Tabel Siap Tempel ke Artikel
# ==============================================================================
source("00_common.R")
pkg_needed("ggplot2")
set_workdir()
save_session_info("16_rekap.R")

sp <- load_split()
fo <- load_folds(sp)

f_cv   <- file.path(OUT_ROOT, "repeated_cv", "cv_ringkasan.csv")
f_ho   <- file.path(OUT_ROOT, "holdout_test", "holdout_ringkasan.csv")
f_wkt  <- file.path(OUT_ROOT, "holdout_test", "waktu_komputasi.csv")
f_mcn  <- file.path(OUT_ROOT, "stat_tests", "uji_mcnemar.csv")
f_fld  <- file.path(OUT_ROOT, "stat_tests", "uji_fold.csv")

stopifnot(file.exists(f_cv), file.exists(f_ho), file.exists(f_wkt))

cv_df  <- read.csv(f_cv, stringsAsFactors = FALSE)
ho_df  <- read.csv(f_ho, stringsAsFactors = FALSE)
wkt_df <- read.csv(f_wkt, stringsAsFactors = FALSE)

# ------------------------------------------------------------------------------
# 1. UJI KESERAGAMAN SPLIT & LIPATAN CV
# ------------------------------------------------------------------------------
cat("=== UJI KESERAGAMAN PARTISI & LIPATAN ===\n")
cat("Acuan Split:", sp$fingerprint, "| Acuan Folds:", fo$fold_fingerprint, "\n")
ok_cv <- all(cv_df$Split_Fingerprint == sp$fingerprint) &&
         all(cv_df$Fold_Fingerprint == fo$fold_fingerprint)
ok_ho <- all(ho_df$Split_Fingerprint == sp$fingerprint) &&
         all(ho_df$N_Train == nrow(sp$train)) &&
         all(ho_df$N_Test == nrow(sp$test))

f_par <- file.path(OUT_ROOT, "tuning", "parameter_terpilih.csv")
ok_par <- file.exists(f_par) && {
  pr <- read.csv(f_par, stringsAsFactors = FALSE)
  all(pr$Split_Fingerprint == sp$fingerprint) && all(pr$Fold_Fingerprint == fo$fold_fingerprint)
}
if (!ok_cv || !ok_ho || !ok_par) {
  stop("TIDAK SERAGAM! Terdapat perbedaan split/lipatan antarberkas. Jalankan ulang dari 00_preprocess.R.")
}
cat("-> LOLOS UJI KESERAGAMAN: seluruh 7 model memakai partisi & lipatan identik.\n")

# ------------------------------------------------------------------------------
# 2. TABEL UTAMA ARTIKEL (GABUNGAN CV 5x5 + HOLD-OUT + WAKTU KOMPUTASI)
# ------------------------------------------------------------------------------
mrg <- merge(cv_df, ho_df[, c("Model", "Benar", "Akurasi", "Macro_F1", "Kappa")], by = "Model")
mrg <- merge(mrg, wkt_df[, c("Model", "Waktu_Latih_dtk", "Waktu_Pred_Total_dtk", "Throughput_Sampel_Per_Detik")], by = "Model")
mrg <- mrg[order(match(mrg$Model, MODEL_ORDER)), ]
rownames(mrg) <- NULL

tabel_artikel_utama <- data.frame(
  Pendekatan_Algoritma = mrg$Model,
  Konfigurasi_Terbaik  = mrg$Konfigurasi,
  Perlakuan_Skala      = mrg$Scaler,
  CV_Akurasi_Mean_SD   = sprintf("%.2f ± %.2f", mrg$Acc_Mean, mrg$Acc_SD),
  CV_Acc_CI95_NB       = sprintf("[%.2f, %.2f]", mrg$Acc_CI95_NB_Lower, mrg$Acc_CI95_NB_Upper),
  CV_MacroF1_Mean_SD   = sprintf("%.2f ± %.2f", mrg$F1_Mean, mrg$F1_SD),
  CV_F1_CI95_NB        = sprintf("[%.2f, %.2f]", mrg$F1_CI95_NB_Lower, mrg$F1_CI95_NB_Upper),
  Holdout_Benar        = sprintf("%d/%d", mrg$Benar, nrow(sp$test)),
  Holdout_Akurasi_pct  = mrg$Akurasi,
  Holdout_MacroF1_pct  = mrg$Macro_F1,
  Waktu_Latih_dtk      = mrg$Waktu_Latih_dtk,
  Waktu_Pred_dtk       = mrg$Waktu_Pred_Total_dtk,
  stringsAsFactors     = FALSE
)

cat("\n=== TABEL UTAMA ARTIKEL (PENGGANTI TABEL 9) ===\n")
print(tabel_artikel_utama, row.names = FALSE)
write.csv(tabel_artikel_utama, file.path(OUT_ROOT, "tabel_artikel_utama.csv"), row.names = FALSE)

# Tabel waktu: ms PER SAMPEL (kolom di 12_holdout_test.R bersatuan ms per 1.000 sampel)
tabel_waktu <- data.frame(
  Model = wkt_df$Model,
  Waktu_Latih_dtk = wkt_df$Waktu_Latih_dtk,
  Waktu_Pred_Total_dtk = wkt_df$Waktu_Pred_Total_dtk,
  Waktu_Pred_ms_per_sampel = round(wkt_df$Waktu_Pred_Total_dtk / nrow(sp$test) * 1000, 4),
  Throughput_Sampel_per_dtk = wkt_df$Throughput_Sampel_Per_Detik
)
tabel_waktu <- tabel_waktu[order(match(tabel_waktu$Model, MODEL_ORDER)), ]
write.csv(tabel_waktu, file.path(OUT_ROOT, "tabel_artikel_waktu.csv"), row.names = FALSE)
cat("\n=== TABEL WAKTU (ms per sampel) ===\n"); print(tabel_waktu, row.names = FALSE)

# Salin hasil studi tambahan (bila sudah dijalankan)
extra <- c(tabel_artikel_normalisasi = file.path(OUT_ROOT, "normalization_study", "studi_normalisasi.csv"),
           tabel_artikel_vif         = file.path(OUT_ROOT, "feature_analysis", "vif_fitur.csv"),
           tabel_artikel_pasangan    = file.path(OUT_ROOT, "feature_analysis", "pasangan_kelas_sulit.csv"),
           tabel_artikel_reduksi     = file.path(OUT_ROOT, "feature_analysis", "reduksi_fitur.csv"),
           tabel_artikel_ablasi      = file.path(OUT_ROOT, "feature_analysis", "ablasi_fitur.csv"))
for (nm_e in names(extra)) {
  if (file.exists(extra[[nm_e]])) file.copy(extra[[nm_e]], file.path(OUT_ROOT, paste0(nm_e, ".csv")), overwrite = TRUE)
  else cat(sprintf("[PERINGATAN] %s belum ada -> jalankan skrip terkait.\n", basename(extra[[nm_e]])))
}

# Salin tabel uji statistik ke akar folder output agar mudah diakses
if (file.exists(f_mcn)) file.copy(f_mcn, file.path(OUT_ROOT, "tabel_artikel_mcnemar.csv"), overwrite = TRUE)
if (file.exists(f_fld)) file.copy(f_fld, file.path(OUT_ROOT, "tabel_artikel_uji_fold.csv"), overwrite = TRUE)

# ------------------------------------------------------------------------------
# 3. GRAFIK PERBANDINGAN GLOBAL DENGAN ERROR BAR (MEAN ± SD CV 5x5)
# ------------------------------------------------------------------------------
p_glob <- ggplot2::ggplot(mrg, ggplot2::aes(x = reorder(Model, F1_Mean), y = F1_Mean, fill = Model)) +
  ggplot2::geom_col(width = 0.62, show.legend = FALSE) +
  ggplot2::geom_errorbar(ggplot2::aes(ymin = F1_Mean - F1_SD, ymax = F1_Mean + F1_SD),
                         width = 0.2, linewidth = 0.7) +
  ggplot2::geom_text(ggplot2::aes(y = F1_Mean + F1_SD + 0.35,
                                  label = sprintf("%.2f%% (±%.2f)", F1_Mean, F1_SD)),
                     hjust = 0, size = 3.2, fontface = "bold") +
  ggplot2::coord_flip(ylim = c(85, 98)) +
  ggplot2::theme_minimal(base_size = 11) +
  ggplot2::labs(title = "Perbandingan Kinerja Global Model (Repeated Stratified 5-Fold CV)",
                subtitle = sprintf("Mean ± SD Macro-F1 pada %d lipatan (n latih = %d)",
                                   mrg$Jumlah_Lipatan[1], nrow(sp$train)),
                x = NULL, y = "Macro-F1 (%)") +
  ggplot2::theme(plot.title = ggplot2::element_text(face = "bold", hjust = 0.5),
                 plot.subtitle = ggplot2::element_text(hjust = 0.5))
simpan_plot(p_glob, file.path(OUT_ROOT, "Gambar_Perbandingan_Global_CV.png"), 9.5, 5.2)

cat("\nSemua rekap resmi tersimpan di:", normalizePath(OUT_ROOT), "\n")