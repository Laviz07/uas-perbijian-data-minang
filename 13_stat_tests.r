# ==============================================================================
# 13_stat_tests.R - Uji Signifikansi Statistik Antarmodel
# 1. Uji McNemar berpasangan pada prediksi data uji (holdout_prediksi.csv)
#    + koreksi Holm-Bonferroni untuk perbandingan berganda
# 2. Uji-t berpasangan terkoreksi Nadeau & Bengio (2003) + koreksi Holm
#    pada skor Macro-F1 dan Akurasi di 25 lipatan CV (cv_skor_per_fold.csv)
# ==============================================================================
source("00_common.R")
set_workdir()
save_session_info("13_stat_tests.R")

sp  <- load_split()
fo  <- load_folds(sp)
out <- siapkan_output("stat_tests")

pred_file <- file.path(OUT_ROOT, "holdout_test", "holdout_prediksi.csv")
cv_file   <- file.path(OUT_ROOT, "repeated_cv", "cv_skor_per_fold.csv")
stopifnot(file.exists(pred_file), file.exists(cv_file))

pred_df <- read.csv(pred_file, stringsAsFactors = FALSE)
cv_df   <- read.csv(cv_file, stringsAsFactors = FALSE)

# ------------------------------------------------------------------------------
# 1. UJI MCNEMAR BERPASANGAN PADA DATA UJI + KOREKSI HOLM
# ------------------------------------------------------------------------------
pairs <- combn(MODEL_ORDER, 2, simplify = FALSE)
mcnemar_rows <- lapply(pairs, function(pr) {
  mA <- pr[1]; mB <- pr[2]
  cA <- gsub(" ", "_", mA); cB <- gsub(" ", "_", mB)
  okA <- (pred_df[[cA]] == pred_df$Aktual)
  okB <- (pred_df[[cB]] == pred_df$Aktual)

  n11 <- sum(okA & okB)    # Keduanya benar
  b   <- sum(okA & !okB)   # Model A benar, Model B salah
  c   <- sum(!okA & okB)   # Model A salah, Model B benar
  n00 <- sum(!okA & !okB)  # Keduanya salah

  if ((b + c) == 0L) {
    chi2_cc <- 0
    p_raw   <- 1.0
    p_exact <- 1.0
  } else {
    chi2_cc <- (abs(b - c) - 1)^2 / (b + c)
    p_raw   <- pchisq(chi2_cc, df = 1, lower.tail = FALSE)
    p_exact <- min(1.0, 2 * pbinom(min(b, c), size = b + c, prob = 0.5))
  }

  data.frame(
    Model_A = mA,
    Model_B = mB,
    Selisih_Benar_A_minus_B = b - c,
    A_Benar_B_Salah_b = b,
    A_Salah_B_Benar_c = c,
    Keduanya_Benar = n11,
    Keduanya_Salah = n00,
    McNemar_Chi2_CC = round(chi2_cc, 4),
    p_value_raw   = p_raw,
    p_value_exact = p_exact,
    stringsAsFactors = FALSE
  )
})

mcnemar_df <- do.call(rbind, mcnemar_rows)
mcnemar_df$p_value_holm <- p.adjust(mcnemar_df$p_value_raw, method = "holm")
# Uji eksak (binomial) juga dikoreksi Holm; disarankan bila b + c kecil (< 25)
mcnemar_df$p_value_exact_holm <- p.adjust(mcnemar_df$p_value_exact, method = "holm")
mcnemar_df$Signifikan_Holm_05 <- ifelse(mcnemar_df$p_value_holm < 0.05, "Signifikan", "Tidak Signifikan")
mcnemar_df$p_value_raw   <- round(mcnemar_df$p_value_raw, 6)
mcnemar_df$p_value_exact <- round(mcnemar_df$p_value_exact, 6)
mcnemar_df$p_value_holm  <- round(mcnemar_df$p_value_holm, 6)
mcnemar_df$p_value_exact_holm <- round(mcnemar_df$p_value_exact_holm, 6)

cat("\n=== HASIL UJI MCNEMAR (DATA UJI) ===\n")
print(mcnemar_df[, c("Model_A", "Model_B", "Selisih_Benar_A_minus_B",
                     "A_Benar_B_Salah_b", "A_Salah_B_Benar_c",
                     "p_value_raw", "p_value_holm", "Signifikan_Holm_05")], row.names = FALSE)
write.csv(mcnemar_df, file.path(out, "uji_mcnemar.csv"), row.names = FALSE)

# ------------------------------------------------------------------------------
# 2. UJI BERPASANGAN TERKOREKSI NADEAU & BENGIO PADA SKOR LIPATAN CV
# ------------------------------------------------------------------------------
ratio_val_tr <- 1 / (fo$k - 1)

fold_test_rows <- lapply(pairs, function(pr) {
  mA <- pr[1]; mB <- pr[2]
  dA <- cv_df[cv_df$Model == mA, ]; dA <- dA[order(dA$Fold_Name), ]
  dB <- cv_df[cv_df$Model == mB, ]; dB <- dB[order(dB$Fold_Name), ]
  stopifnot(identical(dA$Fold_Name, dB$Fold_Name))

  n_f <- nrow(dA)
  diff_f1  <- dA$Macro_F1 - dB$Macro_F1
  diff_acc <- dA$Akurasi  - dB$Akurasi

  # Nadeau & Bengio (2003) corrected resampled t-test
  calc_nb_t <- function(d) {
    md <- mean(d); sd_d <- sd(d)
    if (is.na(sd_d) || sd_d == 0) return(list(t = 0, p = 1.0))
    se_nb <- sd_d * sqrt((1 / n_f) + ratio_val_tr)
    t_val <- md / se_nb
    p_val <- 2 * pt(-abs(t_val), df = n_f - 1L)
    list(t = t_val, p = p_val)
  }

  nb_f1  <- calc_nb_t(diff_f1)
  nb_acc <- calc_nb_t(diff_acc)

  data.frame(
    Model_A = mA,
    Model_B = mB,
    Mean_Diff_MacroF1 = round(mean(diff_f1), 4),
    SD_Diff_MacroF1   = round(sd(diff_f1), 4),
    t_NB_MacroF1      = round(nb_f1$t, 4),
    p_raw_MacroF1     = nb_f1$p,
    Mean_Diff_Akurasi = round(mean(diff_acc), 4),
    t_NB_Akurasi      = round(nb_acc$t, 4),
    p_raw_Akurasi     = nb_acc$p,
    stringsAsFactors = FALSE
  )
})

fold_test_df <- do.call(rbind, fold_test_rows)
fold_test_df$p_holm_MacroF1 <- round(p.adjust(fold_test_df$p_raw_MacroF1, method = "holm"), 6)
fold_test_df$p_holm_Akurasi <- round(p.adjust(fold_test_df$p_raw_Akurasi, method = "holm"), 6)
fold_test_df$p_raw_MacroF1  <- round(fold_test_df$p_raw_MacroF1, 6)
fold_test_df$p_raw_Akurasi  <- round(fold_test_df$p_raw_Akurasi, 6)
fold_test_df$Signifikan_MacroF1_Holm05 <- ifelse(fold_test_df$p_holm_MacroF1 < 0.05, "Signifikan", "Tidak Signifikan")

cat("\n=== HASIL UJI BERPASANGAN TERKOREKSI NADEAU-BENGIO (25 LIPATAN CV) ===\n")
print(fold_test_df[, c("Model_A", "Model_B", "Mean_Diff_MacroF1",
                       "p_raw_MacroF1", "p_holm_MacroF1", "Signifikan_MacroF1_Holm05")], row.names = FALSE)
write.csv(fold_test_df, file.path(out, "uji_fold.csv"), row.names = FALSE)

cat("\nSELESAI 13_stat_tests.R -> Tersimpan di", normalizePath(out), "\n")