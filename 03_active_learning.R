# =============================================================================
# 03_active_learning.R  -  four-iteration active-learning loop (Section 2.1, 3.1, Fig. 1)
#   iteration k: train on all data then available -> 1000 bootstrap RF models ->
#   mean mu and uncertainty sigma for the 2,411 candidates -> rank by EI
#   The alloy that was actually cast in iteration k (FEI0k) is then added,
#   with all of its processing conditions, before iteration k + 1.
#   Iteration 5 is the final model trained on all 191 entries.
# Output: results/iterations.csv, results/iteration_predictions.csv,
#         results/virtual_ranked_final.csv
# Run time: ~1-3 min per iteration (B = 1000 bootstrap forests of 100 trees).
# =============================================================================
source("R/00_setup.R")
B <- 1000                       # number of bootstrap RF models
Xv <- virtual[, FEAT15]
cast_ids <- c("FEI01", "FEI02", "FEI03", "FEI04")
cast_comp <- unique(cast[, c("Alloy_ID", ELEMENTS)])
match_cand <- function(a) which(rowSums(abs(sweep(as.matrix(virtual[, ELEMENTS]), 2,
                                   as.numeric(cast_comp[cast_comp$Alloy_ID == a, ELEMENTS])))) < 1e-6)

summary_rows <- list(); all_pred <- list()
for (k in 1:5) {
  added <- cast[cast$Iteration < k, ]
  Xtr <- rbind(train0[, FEAT15], added[, FEAT15]); ytr <- c(train0[[TARGET]], added[[TARGET]])
  y_best <- max(ytr)
  pr <- bootstrap_rf(Xtr, ytr, Xv, B = B, seed = SEED + k)
  pr$EI <- expected_improvement(pr$mu, pr$sigma, y_best)
  pr$rank_EI <- rank(-pr$EI, ties.method = "first"); pr$rank_mu <- rank(-pr$mu, ties.method = "first")
  top <- which.max(pr$EI)
  row <- data.frame(iteration = k, n_train = length(ytr), y_best = y_best,
                    top_EI_candidate = comp_label(virtual[top, ]),
                    top_mu = round(pr$mu[top]), top_sd = round(pr$sigma[top]))
  for (a in cast_ids) {
    i <- match_cand(a)
    row[[paste0(a, "_mu")]] <- round(pr$mu[i]); row[[paste0(a, "_sd")]] <- round(pr$sigma[i])
    row[[paste0(a, "_rankEI")]] <- pr$rank_EI[i]; row[[paste0(a, "_rankMu")]] <- pr$rank_mu[i]
  }
  summary_rows[[k]] <- row
  all_pred[[k]] <- data.frame(iteration = k, Candidate_ID = virtual$Candidate_ID,
                              virtual[, ELEMENTS], pr)
  cat(sprintf("Iteration %d: n = %d, y* = %d MPa, top EI = %s (mu = %.0f, sigma = %.0f)\n",
              k, length(ytr), y_best, row$top_EI_candidate, pr$mu[top], pr$sigma[top]))
}
write.csv(do.call(rbind, summary_rows), "results/iterations.csv", row.names = FALSE)
all_pred <- do.call(rbind, all_pred)
write.csv(all_pred, "results/iteration_predictions.csv", row.names = FALSE)
final <- all_pred[all_pred$iteration == 5, ]
write.csv(final[order(final$rank_EI), ], "results/virtual_ranked_final.csv", row.names = FALSE)

# Al-Ta map of the maximum predicted yield strength (Fig. 1(b)):
# maximum of mu over Co, Cr and Ni at each Al-Ta pair, from the final model
map <- aggregate(mu ~ Al + Ta, data = final, FUN = max)
write.csv(map, "results/AlTa_map_max_mu.csv", row.names = FALSE)
print(xtabs(round(mu) ~ Al + Ta, data = map))
