# =============================================================================
# 04_final_model.R  -  final RF model on all 191 entries (Section 3.1, Fig. 2(c, d))
#   10-fold cross-validated predictions (5 repeats) and permutation importance
# Output: results/final_cv_predictions.csv, results/final_model_metrics.csv,
#         results/importance_final.csv, results/rf_final_model.rds
# =============================================================================
source("R/00_setup.R")
d <- full_data(); X <- d[, FEAT15]; y <- d[[TARGET]]

cv <- repeated_cv(X, y, function(Xtr, ytr, Xte) predict(fit_rf(Xtr, ytr), Xte))
cat(sprintf("Final RF, 10-fold CV: R2 = %.2f, RMSE = %.0f MPa, MAE = %.0f MPa\n", cv$R2, cv$RMSE, cv$MAE))
write.csv(data.frame(metric = c("R2", "R2_sd", "RMSE", "RMSE_sd", "MAE"),
                     value = unlist(cv[c("R2", "R2_sd", "RMSE", "RMSE_sd", "MAE")])),
          "results/final_model_metrics.csv", row.names = FALSE)
write.csv(data.frame(source = d$source, measured = y, predicted_cv = cv$pred),
          "results/final_cv_predictions.csv", row.names = FALSE)

# permutation importance (%IncMSE, scaled) = increase in out-of-bag error when the
# values of one feature are randomly permuted
set.seed(SEED)
rf <- fit_rf(X, y, importance = TRUE)
imp <- importance(rf, scale = TRUE)
imp <- imp[order(-imp[, "%IncMSE"]), ]
print(round(imp, 1))
write.csv(imp, "results/importance_final.csv")
saveRDS(rf, "results/rf_final_model.rds")   # reuse: predict(readRDS(...), newdata[, FEAT15])
