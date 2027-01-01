# =============================================================================
# 02_model_comparison.R  -  seven regression models on the 15 features
#   (Section 2.1, Fig. 2(b)); 5 x 10-fold cross-validation
#   also: models trained on the initial 164 entries, tested on the 27 cast entries
# Output: results/tuning_grid.csv, results/model_cv.csv, results/model_cv_preds.csv,
#         results/external_test_cast.csv
# =============================================================================
source("R/00_setup.R")
d <- full_data(); X <- d[, FEAT15]; y <- d[[TARGET]]

# scaling helpers for distance/kernel/NN models
scale_fit   <- function(X) list(m = colMeans(X), s = pmax(apply(X, 2, sd), 1e-12))
scale_apply <- function(X, sc) sweep(sweep(as.matrix(X), 2, sc$m), 2, sc$s, "/")

make_svr  <- function(C, gamma, eps) function(Xtr, ytr, Xte) {
  sc <- scale_fit(Xtr)
  m  <- svm(scale_apply(Xtr, sc), ytr, type = "eps-regression", kernel = "radial",
            cost = C, gamma = gamma, epsilon = eps)
  predict(m, scale_apply(Xte, sc)) }
make_ann  <- function(size, decay) function(Xtr, ytr, Xte) {
  sc <- scale_fit(Xtr); my <- mean(ytr); sy <- sd(ytr)
  m  <- nnet(scale_apply(Xtr, sc), (ytr - my) / sy, size = size, decay = decay,
             linout = TRUE, maxit = 2000, trace = FALSE)
  as.numeric(predict(m, scale_apply(Xte, sc))) * sy + my }
make_rf   <- function(mtry) function(Xtr, ytr, Xte) predict(fit_rf(Xtr, ytr, mtry = mtry), Xte)
gbm_fp    <- function(Xtr, ytr, Xte) {
  m <- gbm.fit(as.data.frame(Xtr), ytr, distribution = "gaussian", n.trees = 1000,
               interaction.depth = 4, shrinkage = 0.02, n.minobsinnode = 5,
               bag.fraction = 0.8, verbose = FALSE)
  predict(m, as.data.frame(Xte), n.trees = 1000) }
gpr_fp    <- function(Xtr, ytr, Xte) {
  sc <- scale_fit(Xtr); my <- mean(ytr); sy <- sd(ytr)
  invisible(capture.output(m <- gausspr(scale_apply(Xtr, sc), (ytr - my) / sy, kernel = "rbfdot", var = 0.05)))
  as.numeric(predict(m, scale_apply(Xte, sc))) * sy + my }
knn_fp    <- function(Xtr, ytr, Xte, k = 5) {
  sc <- scale_fit(Xtr); A <- scale_apply(Xtr, sc); B <- scale_apply(Xte, sc)
  apply(B, 1, function(b) mean(ytr[order(colSums((t(A) - b)^2))[1:k]])) }
lasso_fp  <- function(Xtr, ytr, Xte) {
  m <- cv.glmnet(as.matrix(Xtr), ytr, alpha = 1, nfolds = 10)
  as.numeric(predict(m, as.matrix(Xte), s = "lambda.min")) }

# ---- grid search for SVR, ANN and RF -------------------------------------------
grid <- list()
for (C in c(10, 100, 1000, 10000)) for (g in c(0.005, 0.01, 0.02, 0.05, 0.1)) for (e in c(0.01, 0.1))
  grid[[length(grid) + 1]] <- data.frame(model = "SVR", par = sprintf("C=%g;gamma=%g;eps=%g", C, g, e),
                                         RMSE = repeated_cv(X, y, make_svr(C, g, e), repeats = 1)$RMSE)
for (s in c(3, 5, 8, 12)) for (dc in c(0.001, 0.01, 0.1, 1))
  grid[[length(grid) + 1]] <- data.frame(model = "ANN", par = sprintf("size=%d;decay=%g", s, dc),
                                         RMSE = repeated_cv(X, y, make_ann(s, dc), repeats = 1)$RMSE)
for (m in c(2, 3, 5, 8, 15))
  grid[[length(grid) + 1]] <- data.frame(model = "RF", par = sprintf("mtry=%d", m),
                                         RMSE = repeated_cv(X, y, make_rf(m), repeats = 1)$RMSE)
grid <- do.call(rbind, grid); write.csv(grid, "results/tuning_grid.csv", row.names = FALSE)
best <- function(mod) grid$par[grid$model == mod][which.min(grid$RMSE[grid$model == mod])]
pv   <- function(s) { kv <- strsplit(strsplit(s, ";")[[1]], "="); setNames(as.numeric(sapply(kv, `[`, 2)), sapply(kv, `[`, 1)) }
bs <- pv(best("SVR")); ba <- pv(best("ANN"))
cat("Best SVR:", best("SVR"), " Best ANN:", best("ANN"), " Best RF:", best("RF"), "\n")

# ---- 5 x 10-fold CV of the seven models -----------------------------------------
# RF uses the default mtry (one-third of the features), as in the paper
models <- list(RF = make_rf(5), GBM = gbm_fp,
               SVR = make_svr(bs["C"], bs["gamma"], bs["eps"]),
               GPR = gpr_fp, ANN = make_ann(ba["size"], ba["decay"]),
               kNN = knn_fp, LASSO = lasso_fp)
cv  <- lapply(models, function(f) repeated_cv(X, y, f))
tab <- data.frame(model = names(cv), t(sapply(cv, function(r) unlist(r[c("RMSE", "RMSE_sd", "R2", "R2_sd", "MAE")]))))
print(tab, digits = 3)
write.csv(tab, "results/model_cv.csv", row.names = FALSE)
write.csv(data.frame(obs = y, source = d$source, sapply(cv, `[[`, "pred")),
          "results/model_cv_preds.csv", row.names = FALSE)

# ---- trained on the initial 164 entries only, tested on the 27 cast entries -----
tr <- d$source == "training"
ext <- t(sapply(models, function(f) { set.seed(SEED); p <- f(X[tr, ], y[tr], X[!tr, ])
  c(RMSE_cast = rmse(y[!tr], p), bias = mean(p - y[!tr])) }))
print(round(ext, 1))
write.csv(ext, "results/external_test_cast.csv")
