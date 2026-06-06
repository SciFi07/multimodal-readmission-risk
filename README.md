# Clinical Readmission Prediction

Machine-learning pipeline for 30-day hospital readmission prediction using structured EHR features and discharge-summary text.

This public version includes preprocessing code, structured baselines, text baselines, ClinicalBERT sliding-window inference, early multimodal fusion, late fusion, and public results up to the second-best model.

The final stacked ensemble code, trained stacked model, private calibration artifacts, and final paper-facing analysis are intentionally withheld pending research-paper submission.

## Public Results

See `docs/public_results_up_to_late_fusion.csv`.

Best public model:

- Late Fusion LR over base probabilities
- AUROC: 0.6906
- AUPRC: 0.5297
- F1: 0.5397

## Repository Scope

Included:

- Data preprocessing scripts
- Structured-only baselines
- TF-IDF text baseline
- ClinicalBERT training and sliding-window inference
- Early fusion and late fusion model code
- Public summary metrics up to late fusion

Not included:

- MIMIC-derived datasets
- Prediction CSVs with admission/patient identifiers
- Trained model weights
- Final stacked ensemble code and artifacts
- Private final-result/calibration/interpretability artifacts

## Setup

```bash
pip install -r requirements.txt
```

The project expects the required MIMIC data files to be available locally. MIMIC-derived data is not distributed in this repository.
