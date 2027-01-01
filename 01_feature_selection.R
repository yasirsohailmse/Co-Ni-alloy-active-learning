# =============================================================================
# 01_feature_selection.R  -  feature shortlisting (Section 2.1, Fig. 2(a))
#   step 1: drop rarely applied / redundant processing parameters (13 -> 7)
#   step 2: RF recursive feature elimination of the 19 descriptors,
#           keeping the 6 elements and 7 processing parameters fixed
#   step 3: keep delta (delta_r) and Ec; compare candidate feature sets
# Output: results/processing_sparsity.csv, results/rfe_path.csv,
#         results/descriptor_correlation.csv, results/feature_sets_cv.csv
# =============================================================================
source("R/00_setup.R")
d <- full_data(); y <- d[[TARGET]]
rf_fp <- function(Xtr, ytr, Xte) predict(fit_rf(Xtr, ytr), Xte)

# ---- step 1: how often each processing step was applied -----------------------
default_val <- c(homogenize_K = 298, HR_Temp_K = 298, recrystalize_K = 298, annealing_K = 298,
                 aging_K = 298)
sparsity <- sapply(PROC_ALL, function(p) {
  def <- if (p %in% names(default_val)) default_val[[p]] else 0
  mean(d[[p]] != def)
})
write.csv(data.frame(parameter = PROC_ALL, nondefault_fraction = round(sparsity, 3)),
          "results/processing_sparsity.csv", row.names = FALSE)

# ---- step 2: recursive feature elimination of the descriptors -----------------
fixed <- c(ELEMENTS, PROC7); desc <- DESC; path <- list()
while (length(desc) >= 1) {
  feats <- c(fixed, desc)
  cv <- repeated_cv(d[, feats], y, rf_fp)
  path[[length(path) + 1]] <- data.frame(n_desc = length(desc), n_feat = length(feats),
                                         RMSE = cv$RMSE, sd = cv$RMSE_sd,
                                         set = paste(desc, collapse = ";"))
  cat(sprintf("RFE: %2d descriptors  RMSE = %.1f\n", length(desc), cv$RMSE))
  set.seed(SEED)
  imp <- importance(fit_rf(d[, feats], y, importance = TRUE), type = 1)[desc, 1]
  desc <- desc[-which.min(imp)]                 # remove the least important descriptor
}
write.csv(do.call(rbind, path), "results/rfe_path.csv", row.names = FALSE)

# ---- step 3: redundancy among the last descriptors ----------------------------
write.csv(round(cor(d[, DESC]), 3), "results/descriptor_correlation.csv")
print(round(cor(d[, c("delta_r", "Ec", "mue", "d_g", "delta_h")]), 2))

# ---- comparison of feature sets (Fig. 2(a)) -----------------------------------
sets <- list(elements_only    = ELEMENTS,
             el_proc7         = c(ELEMENTS, PROC7),
             el_proc_all      = c(ELEMENTS, PROC_ALL),
             el_proc7_alldesc = c(ELEMENTS, PROC7, DESC),
             all38            = c(ELEMENTS, PROC_ALL, DESC),
             final15          = FEAT15)
fs <- t(sapply(sets, function(f) { cv <- repeated_cv(d[, f], y, rf_fp); c(n_feat = length(f), RMSE = cv$RMSE, sd = cv$RMSE_sd) }))
print(round(fs, 1))
write.csv(fs, "results/feature_sets_cv.csv")
