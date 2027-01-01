# =============================================================================
# 00_setup.R  -  shared settings, data loading and helper functions
# Active-learning design of the Co49.4Cr12Ni28.8Al5.4Ta4.4 (Ta4.4) alloy
# Run all scripts from the project root (the folder that contains data/ and R/).
# =============================================================================

pkgs <- c("randomForest", "gbm", "e1071", "kernlab", "nnet", "glmnet")
miss <- pkgs[!vapply(pkgs, requireNamespace, logical(1), quietly = TRUE)]
if (length(miss)) install.packages(miss, repos = "https://cloud.r-project.org")
suppressPackageStartupMessages(invisible(lapply(pkgs, library, character.only = TRUE)))

SEED <- 2026
dir.create("results", showWarnings = FALSE)

# ---- data -------------------------------------------------------------------
train0  <- read.csv("data/training_data_initial_164.csv", check.names = FALSE)   # initial training set
cast    <- read.csv("data/cast_alloys_27.csv",            check.names = FALSE)   # alloys cast in iterations 1-4
virtual <- read.csv("data/virtual_space_2411.csv",        check.names = FALSE)   # candidate compositions
TARGET  <- "ys_Mpa"

# ---- feature sets -----------------------------------------------------------
ELEMENTS <- c("Al", "Co", "Cr", "Fe", "Ni", "Ta")
PROC_ALL <- c("homogenize_K", "h_time_h", "CR_01", "HR", "HR_Temp_K", "recrystalize_K",
              "recrystalize_t_min", "CR_02", "annealing_K", "an_time_h", "wq",
              "aging_K", "ag_time_h")                                   # 13 processing parameters
PROC7    <- c("homogenize_K", "h_time_h", "CR_01", "recrystalize_K",
              "annealing_K", "aging_K", "ag_time_h")                    # 7 kept after step 1
DESC     <- c("delta_s", "delta_r", "vec", "delta_en", "delta_h", "sigma", "Ec", "G",
              "delta_g", "mue", "anti_v", "F", "A", "eeta", "d_r", "d_g",
              "wf_sixsq", "e.a", "d_qai")                               # 19 physical descriptors
FEAT15   <- c(ELEMENTS, PROC7, "delta_r", "Ec")                         # final 15-feature set

# full data set after the four iterations (164 + 27 = 191 entries)
full_data <- function() {
  cols <- c(ELEMENTS, PROC_ALL, DESC, TARGET)
  rbind(cbind(train0[, cols], source = "training"),
        cbind(cast[, cols],   source = "cast"))
}

# ---- helpers ----------------------------------------------------------------
rmse <- function(y, p) sqrt(mean((y - p)^2))
r2   <- function(y, p) 1 - sum((y - p)^2) / sum((y - mean(y))^2)

# random forest with the settings used in the paper
fit_rf <- function(X, y, ntree = 500, mtry = max(floor(ncol(X) / 3), 1), nodesize = 5, ...)
  randomForest(x = X, y = y, ntree = ntree, mtry = mtry, nodesize = nodesize, ...)

# repeated k-fold cross-validation; fit_pred(Xtr, ytr, Xte) must return predictions
repeated_cv <- function(X, y, fit_pred, k = 10, repeats = 5, seed = SEED) {
  set.seed(seed)
  res <- lapply(seq_len(repeats), function(r) {
    folds <- sample(rep(seq_len(k), length.out = nrow(X)))
    pred  <- numeric(nrow(X))
    for (f in seq_len(k)) {
      te <- folds == f
      pred[te] <- fit_pred(X[!te, , drop = FALSE], y[!te], X[te, , drop = FALSE])
    }
    list(pred = pred, rmse = rmse(y, pred), r2 = r2(y, pred), mae = mean(abs(y - pred)))
  })
  list(RMSE = mean(sapply(res, `[[`, "rmse")), RMSE_sd = sd(sapply(res, `[[`, "rmse")),
       R2   = mean(sapply(res, `[[`, "r2")),   R2_sd   = sd(sapply(res, `[[`, "r2")),
       MAE  = mean(sapply(res, `[[`, "mae")),
       pred = rowMeans(sapply(res, `[[`, "pred")))   # CV prediction averaged over repeats
}

# expected improvement, Eq. (1)
expected_improvement <- function(mu, sigma, y_best) {
  z  <- (mu - y_best) / sigma
  ei <- (mu - y_best) * pnorm(z) + sigma * dnorm(z)
  ei[sigma <= 0] <- pmax(mu[sigma <= 0] - y_best, 0)
  ei
}

# bootstrap RF ensemble: mean (mu) and standard deviation (sigma) of B predictions
bootstrap_rf <- function(X, y, Xnew, B = 1000, ntree = 100, seed = SEED) {
  set.seed(seed)
  P <- matrix(NA_real_, nrow(Xnew), B)
  for (b in seq_len(B)) {
    idx <- sample.int(nrow(X), replace = TRUE)
    P[, b] <- predict(fit_rf(X[idx, , drop = FALSE], y[idx], ntree = ntree), Xnew)
  }
  data.frame(mu = rowMeans(P), sigma = apply(P, 1, sd))
}

comp_label <- function(d) sprintf("Al%.1f/Co%.1f/Cr%.1f/Ni%.1f/Ta%.1f", d$Al, d$Co, d$Cr, d$Ni, d$Ta)
