# Predicting Dietary Vitamin B12 Deficiency in Vegetarians Using Interpretable ML

This is my MSc thesis (Practicum) for the **MSc in AI for Business at the National College of Ireland**, submitted in 2025.

The project asks whether **self-reported diet and basic demographics** can flag people at risk of vitamin B12 deficiency, so that some screening could happen *without* blood tests. It focuses on vegetarians, who are a high-risk group. It also makes the model's reasoning visible with **SHAP** and **LIME**, so that a public-health or nutrition professional could understand and question each prediction.

> Steps 1–7 are published exactly as submitted. Step 8 is a sanity check I added afterwards: it shows that the headline scores were inflated by data leakage, and that the core idea still works once the leakage is removed. See [A critical look](#a-critical-look-sanity-check).

---

**Scope:** this is a **preventive, informational** risk signal based on dietary intake. It is not a clinical diagnosis. Blood biomarkers (serum B12, MMA) already exist for diagnosis, so they were deliberately left out. The target question is whether someone's eating pattern puts them at risk of not meeting their B12 needs.

## Research questions

1. Can dietary records and demographics predict B12 deficiency in vegetarians without clinical tests?
2. Which nutritional and demographic factors matter most?
3. How can SHAP and LIME make the model transparent enough to support public-health decisions?

## Data

- **NHANES** (U.S. CDC National Health and Nutrition Examination Survey), cycles **2017–2020** and **2021–2023**. I used two-day 24-hour dietary recalls (individual food files `DR1IFF` / `DR2IFF`) and demographics (`P_DEMO`, `DEMO_L`).
- **Vegetarian flag:** a participant was tagged as vegetarian when no meat, poultry or fish appeared on either recall day.
- **Deficiency label:** average daily B12 intake below the age-specific Recommended Dietary Allowance (NIH, 2022).

The dietary intake files are too large for this repo. Download them from the [NHANES website](https://wwwn.cdc.gov/nchs/nhanes/) (Dietary Interview, Individual Foods, Day 1 and Day 2). The demographics files and every intermediate dataset are included.

## Pipeline

The work is a reproducible sequence of 7 notebooks. Each one reads the previous one's output.

| Step | Notebook | What it does | Output |
|---|---|---|---|
| 1 | Build intakes and flag | Merges the Day 1 and Day 2 recalls across both cycles, adds demographics and the vegetarian flag, and engineers B12 density (µg per 1,000 kcal), the RDA by age and the deficiency label | `b12_clean_final_with_age_rda.csv` |
| 2 | Rename and round | Standardises column names, rounds nutrient values and filters valid IDs | `b12_nutrients_cleaned_rounded.csv` |
| 3 | EDA (imbalanced) | Class distributions, nutrient distributions by diet, correlations | plots |
| 4 | Random Forest (imbalanced) | Baseline model trained without resampling | metrics |
| 5 | Downsample and SMOTE | Takes a 5,000-row stratified sample, then applies SMOTE to balance the vegetarian group | `b12_smote_tagged_cleaned.csv` |
| 6 | EDA (balanced) | Repeats the EDA on the balanced data | plots |
| 7 | Random Forest (balanced) | Final model on the vegetarian subset, with SHAP and LIME explanations | metrics, plots |
| 7b | Grid search and emissions | Variant of step 7 with carbon-footprint tracking (CodeCarbon); the grid-search cell was not run | metrics |
| 8 | Sanity check *(added later)* | Re-runs the model without leakage and compares it with the thesis result | metrics, chart |

**Stack:** Python, pandas, NumPy, scikit-learn, imbalanced-learn, SHAP, LIME, matplotlib / seaborn, CodeCarbon.

## The modelling challenge

Vegetarians are only **0.6 % of NHANES participants** (102 of 16,244), so the group of interest is tiny. SMOTE was used to address this.

![Vegetarian vs non-vegetarian class distribution](figures/class-distribution-vegetarian.png)

## Results as reported in the thesis

*These scores are inflated by data leakage. See [A critical look](#a-critical-look-sanity-check) for the corrected numbers.*

| Random Forest | Accuracy | Balanced acc. | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|---|
| Imbalanced data | 0.952 | 0.964 | 1.000 | 0.929 | 0.963 | 0.990 |
| SMOTE-balanced | 0.987 | 0.988 | 0.976 | 0.993 | 0.985 | 0.997 |

![Confusion matrix](figures/confusion-matrix-balanced.png)

### Explainability

SHAP ranks **B12 per 1,000 kcal** and **average B12 intake** as the main drivers, followed by energy intake, phosphorus and iron. LIME explains individual predictions, which is how a nutritionist would use the model for a single person.

![SHAP global feature importance](figures/shap-global-importance.png)
![SHAP beeswarm](figures/shap-beeswarm.png)

---

## A critical look: sanity check

Close to the submission deadline, I noticed that a cleaner re-run did not reproduce the reported scores. There wasn't time to rebuild the pipeline before submitting, so I've documented the issue afterwards in [`notebooks/STEP 8. SANITY CHECK.ipynb`](notebooks/STEP%208.%20SANITY%20CHECK.ipynb). The notebook runs on the included data.

![Thesis result vs leakage-free versions](figures/sanity-check-comparison.png)

| Set-up (vegetarians only) | AUC | Accuracy |
|---|---|---|
| A. Thesis pipeline: SMOTE before the split (reproduces the reported result) | 0.997 | 0.987 |
| B. Clean: 102 real participants, SMOTE inside 5×10 cross-validation | 0.997 | 0.964 |
| C. Clean **and** without B12 intake variables | **0.897** | **0.844** |
| Naive baseline: always predict "deficient" | – | 0.667 |

What it shows:

1. **SMOTE before the split** inflated the scores. Only 39 of the 4,961 vegetarian rows in the thesis model are real people; the rest are synthetic points interpolated from them, so the test set was very similar to the training set. Moving SMOTE inside cross-validation drops accuracy from 0.99 to 0.96. This is the gap I noticed before submission.
2. **Label leakage was the bigger issue.** "At risk" is defined as *B12 intake below the age-specific RDA*. That is a sensible preventive definition, but B12 intake was also a model input. A one-line rule (`avg_b12 < 2.4`) already reaches 92 % accuracy, which is why B12 dominates the SHAP plots.
3. **The core idea still holds, and set-up C is the question worth asking.** If you already know someone's B12 intake, the threshold answers the question and no model is needed. The useful case is estimating the risk *without* tracking B12 itself. With **no B12 variable at all**, the rest of the diet (iron, phosphorus, choline, folate, energy) plus age and gender reaches **AUC ≈ 0.90** on real participants, well above the naive baseline. The sample is small (n = 102, ± 0.07), so this is a promising signal, not a final result.

**Next steps:** build the model around set-up C (no B12 intake as input); pool more NHANES cycles to get more vegetarians; keep all resampling inside the cross-validation loop; and test whether simpler food-group questions (dairy, eggs, fortified foods) can replace full nutrient recalls, which would make a lightweight screening questionnaire possible.

## Repository structure

```
├── notebooks/        # Steps 1–7 as submitted (+ 7b variant), Step 8 sanity check
├── data/
│   ├── nhanes/       # Demographics files for both cycles (dietary files: download from CDC)
│   └── processed/    # Intermediate datasets produced by the pipeline
├── figures/          # Key charts exported from the notebooks
└── docs/             # Thesis report and configuration manual (PDF)
```

**Running it:** Python ≥ 3.10 and Jupyter. Run `pip install pandas numpy scikit-learn imbalanced-learn shap lime matplotlib seaborn codecarbon`. The notebooks use the absolute file paths from my machine, so update the `pd.read_csv(...)` paths to point to `data/`.

## References

- Centers for Disease Control and Prevention (n.d.) *National Health and Nutrition Examination Survey*. Available at: https://www.cdc.gov/nchs/nhanes/
- Chawla, N.V. *et al.* (2002) 'SMOTE: Synthetic minority over-sampling technique', *Journal of Artificial Intelligence Research*, 16, pp. 321–357.
- Lundberg, S.M. and Lee, S.-I. (2017) 'A unified approach to interpreting model predictions', *Advances in Neural Information Processing Systems*, 30.
- National Institutes of Health (2022) *Vitamin B12 – Health Professional Fact Sheet*. Office of Dietary Supplements.
- Ribeiro, M.T., Singh, S. and Guestrin, C. (2016) '"Why should I trust you?": Explaining the predictions of any classifier', *Proceedings of the 22nd ACM SIGKDD*, pp. 1135–1144.

---

**Author:** Felipe Rojas · MSc in AI for Business, National College of Ireland
