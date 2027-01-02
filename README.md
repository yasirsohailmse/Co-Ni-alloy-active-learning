# Co-Ni-alloy-active-learning

Active-learning design of a gigapascal Co–Ni-based alloy.
Repository: https://github.com/yasirsohailmse/Co-Ni-alloy-active-learning

Data and R code for the machine-learning part of:

> F. Wang, Y. Sohail, J. Zhang, G. Liu, J. Sun, *Active-learning-designed gigapascal Co–Ni-based alloy with stacking-fault-mediated deformation of coherent and incoherent precipitates*, submitted to Acta Materialia (2027).

A random-forest (RF) model with bootstrap uncertainty and expected-improvement (EI) Bayesian optimization was run for four iterations over 2,411 candidate Co–Cr–Ni–Al–Ta compositions. One alloy was cast in each iteration (FEI01–FEI04). FEI02 is Co49.4Cr12Ni28.8Al5.4Ta4.4 (Ta4.4), the alloy studied in the paper.

## Contents

```
data/
  training_data_initial_164.csv   initial training set: 86 entries from 29 published studies + 78 from our laboratory
  cast_alloys_27.csv              27 entries of the four alloys cast in iterations 1-4 (FEI01-FEI04)
  virtual_space_2411.csv          2,411 candidate compositions with the fixed processing route
  feature_dictionary.csv          meaning, symbol and unit of every column; marks the 15 model features
R/
  00_setup.R                      packages, data loading, feature lists, helper functions (sourced by all scripts)
  01_feature_selection.R          feature shortlisting: processing sparsity, RFE of descriptors, feature-set comparison (Fig. 2a)
  02_model_comparison.R           7 models, grid search, 5 x 10-fold CV (Fig. 2b); test on cast alloys
  03_active_learning.R            4-iteration loop: 1000 bootstrap RF models, mu, sigma, EI ranking (Fig. 1)
  04_final_model.R                final RF on 191 entries: CV predictions and permutation importance (Fig. 2c, d)
results/                          outputs of the scripts (regenerated on every run)
```

## Data

* **Target:** `ys_Mpa`, room-temperature tensile yield strength (MPa). `uts_Mpa` and `El_percentage` are given for information and are not used by the model.
* **Features:** the 38 candidate features are 6 element contents (at.%), 13 processing parameters and 19 composition-based physical descriptors. Processing steps that were not applied are encoded as 298 K with zero time.
* **Model features:** the final model uses 15 features: Al, Co, Cr, Fe, Ni, Ta, homogenization temperature and time, cold-rolling reduction, recrystallization, annealing and aging temperatures, aging time, atomic-size difference δ (`delta_r`) and cohesive energy Ec.
* **`Source` column** (training data): a DOI for literature entries, or a code (Fei, Lab, YSG, …) for entries measured in our laboratory.
* **Cast alloys:** each alloy was processed under several recrystallization and aging conditions, one row per condition. `Iteration` gives the iteration in which the alloy was selected, and its rows are added to the training set before the next iteration. Over the loop the training set grows 164 → 173 → 181 → 187 → 191.
* **Virtual space:** Al 5–6, Co 47–50, Cr 10–12, Ni 27–30 and Ta 4–5 at.% in steps of 0.2 at.%, Fe-free, with every composition summing to 100 at.%. Every candidate has the same processing route: 1200 °C/2 h, 82% cold rolling, 1100 °C/3 min, 750 °C/1 h.

## How to run

Requirements: R ≥ 4.1 with `randomForest`, `gbm`, `e1071`, `kernlab`, `nnet` and `glmnet` (installed automatically by `00_setup.R` if missing).

Open R in this folder and run:

```r
source("R/01_feature_selection.R")   # ~3 min
source("R/02_model_comparison.R")    # ~1 min
source("R/03_active_learning.R")     # ~2-3 min
source("R/04_final_model.R")         # < 1 min
```

Alternatively, from a terminal: `Rscript R/03_active_learning.R`.

The saved final model can be reused on new compositions:

```r
source("R/00_setup.R")
rf <- readRDS("results/rf_final_model.rds")
predict(rf, newdata = my_alloys[, FEAT15])
```


## GPA (Fig. 11)

`GPA/gpa_analysis.py` reproduces the geometric phase analysis of the two planar defects in the Ta-rich phase (Fig. 11).
It reads the original ADF-STEM image (`JEOL-ADF1_10MX_5949.dm4`). Put the image in the `GPA/` folder, then run:

```
pip install numpy scipy matplotlib ncempy
python GPA/gpa_analysis.py GPA/JEOL-ADF1_10MX_5949.dm4
```

The analysis uses Gaussian masks (σ = 0.51 nm⁻¹) on g1 (d = 0.208 nm, perpendicular to the faults) and g2 (d = 0.208 nm), with region R between the faults as the zero-strain reference.
It reports the phase jumps, the fault spacing and the median shear strain near each fault, and writes the strain/rotation maps and the profiles.

## Reproducibility

All random steps use a fixed seed (`SEED = 2026` in `00_setup.R`). Bootstrap resampling, cross-validation folds and permutation importance are stochastic, so another seed or package version can change the numbers slightly. Typical changes are a few MPa in RMSE and small swaps in the importance ranking. The selected candidates and the conclusions do not change.

Tested with R 4.3.3: randomForest 4.7-1.1, gbm 2.1.8.1, e1071 1.7-14, kernlab 0.9-32, nnet 7.3-19, glmnet 4.1-8.

## Licence

* **Code:** MIT licence (see `LICENSE`).
* **Data:** CC BY 4.0. Please cite the paper above when you use them.

Contact: Jinyu Zhang, jinyuzhang1002@xjtu.edu.cn
