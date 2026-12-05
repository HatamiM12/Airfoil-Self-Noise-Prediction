# Airfoil Self-Noise: Decision Trees and Bagging from Scratch

A decision tree (entropy / information gain) and a bagged forest, written in plain Python and applied to NASA wind-tunnel data to predict whether an airfoil is **loud or quiet**. Every result is compared with a majority baseline and checked against scikit-learn.

## Problem

Airfoil self-noise matters for aircraft, drones and wind turbines. The question: **which flow and design parameters decide whether an airfoil is loud?** Given five measurements, predict whether the scaled sound pressure level is above the median.

## Data

- Source: NASA airfoil self-noise data (UCI Machine Learning Repository, "Airfoil Self-Noise"): NACA 0012 airfoil sections tested in an anechoic wind tunnel.
- 1,503 rows, no missing values (`data/airfoil_self_noise.csv`).
- Inputs: `frequency` (Hz), `angle` of attack (degrees), `chord` length (m), `velocity` of the free stream (m/s), `thickness` of the suction-side displacement layer (m).
- Target: `spl`, sound pressure level in dB. Label `loud = 1` if `spl` is above the median (125.72 dB), else 0, so the classes are about 50/50.
- Split (`random_state=42`): train 961 / validation 241 / test 301.

## Method

1. **Entropy and information gain** on a toy example (reproduces the textbook values 0.940 and 0.152).
2. **Best split:** for each feature, try the midpoint between every pair of neighbouring sorted values and keep the threshold with the highest gain.
3. **Decision tree:** recursive `build` with `max_depth`; leaves return the majority label. `max_depth = 10` was chosen on the validation set.
4. **Bagging:** bootstrap samples (draw N rows with replacement), one tree per sample, majority vote; out-of-bag (OOB) score from the rows each tree did not see.
5. **Checks against scikit-learn:** my tree gives the same predictions as `DecisionTreeClassifier(criterion="entropy")` for depths 1 to 5 (and 7). Deeper trees differ on a few rows because scikit-learn stores thresholds as 32-bit floats and breaks exact ties in gain differently.

## Results (301 test rows; depth and number of trees fixed before testing)

| Model | Test accuracy |
|---|---|
| Majority baseline | 52.8% |
| My decision tree (depth 10) | 86.7% |
| My bagging (101 trees, depth 10) | 88.7% |
| scikit-learn RandomForest (101 trees, depth 10, random feature subsets) | 89.0% |

My bagging's OOB score on the training set is 90.4%, which agrees with the validation and test results within the expected noise of a few points.

Notes:
- Validation accuracy was higher than test accuracy (for example 90.5% vs 86.7% for the single tree) because the depth was picked on the validation set; the test number is the honest one.
- With 301 test rows, one row is 0.3 percentage points, so differences of about 2 points between models are within noise.
- The scikit-learn forest differs from my bagging by considering only a random subset of features at each split (2 of 5), which lowers the correlation between trees.

## Findings

- The tree's very first question is `frequency <= 2250 Hz`: high-frequency measurements are mostly quiet.
- Feature importance (scikit-learn random forest, permutation importance on the validation set): `frequency` matters most, then `thickness` and `chord`; `angle` and `velocity` matter little on their own. See the notebook cell for the numbers.

## Limitations

- One random split and one seed; no cross-validation.
- The target was turned into a binary label, which throws away information. A regression tree on `spl` is the natural next step.
- My trees scan all thresholds for each node, so they are slow for big datasets (fine for 1,503 rows).

## Files

| File | What it is |
|---|---|
| `tree.py` | entropy, gain, best split, `build`, `predict`, bagging, OOB score, `accuracy` |
| `Notebook.ipynb` | experiments: data, depth choice, verification, final comparison |
| `data/airfoil_self_noise.csv` | the dataset |
| `requirements.txt` | numpy, pandas, matplotlib, scikit-learn, jupyter |

## How to run

```
git clone https://github.com/HatamiM12/Airfoil-Self-Noise-Prediction
cd Airfoil-Self-Noise-Prediction
pip install -r requirements.txt
jupyter notebook Notebook.ipynb
```
