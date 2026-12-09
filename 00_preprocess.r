# ==============================================================================
# 00_preprocess.R - JALANKAN PERTAMA.
# Membuat partisi hold-out 80:20 (seed 42) dan 25 lipatan Repeated Stratified
# 5-Fold (5 pengulangan, seed 123) di dalam data latih saja.
# ==============================================================================
source("00_common.R")
set_workdir()
save_session_info("00_preprocess.R")

if (file.exists(SPLIT_FILE)) file.remove(SPLIT_FILE)
if (file.exists(FOLDS_FILE)) file.remove(FOLDS_FILE)

sp <- make_split()
cek_split(sp)

fo <- make_folds(sp, k = CV_K, times = CV_REPEATS, seed = SEED_TUNE)
cat(sprintf("Lipatan CV dibuat: %d lipatan (%d-fold x %d pengulangan) | Fingerprint: %s\n",
            length(fo$fold_names), fo$k, fo$times, fo$fold_fingerprint))

tbl <- data.frame(
  Kelas = sp$kelas,
  Train = as.numeric(table(sp$train$Class)),
  Test  = as.numeric(table(sp$test$Class))
)
tbl$Total    <- tbl$Train + tbl$Test
tbl$Prop_pct <- round(tbl$Total / sum(tbl$Total) * 100, 2)
cat("\nDistribusi kelas (data bersih):\n")
print(tbl, row.names = FALSE)

dir.create(OUT_ROOT, recursive = TRUE, showWarnings = FALSE)
write.csv(tbl, file.path(OUT_ROOT, "proporsi_kelas_train_test.csv"), row.names = FALSE)
cat("\nTersimpan:", SPLIT_FILE, "dan", FOLDS_FILE, "\n")