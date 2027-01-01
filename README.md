
# Phishing Email Detection (Text + URL Features)
Bachelor graduation project, Islamic University of Minnesota (IUM).
It compares Naive Bayes, Logistic Regression, Random Forest and LinearSVM for
detecting phishing/unwanted emails using TF-IDF text features, structural URL
features, and a hybrid of both.

## Experiments
- E1 text only, E2 URLs only, E3 hybrid (train/internal test on CEAS-08)
- E4 external test on SpamAssassin
- E5 test on real phishing emails (Nazario)
- E6 retraining with half of Nazario added to the training data
- Repeated splits (5 seeds) for the text vs hybrid difference

## Data (not included)
Download the public datasets from Zenodo (record 8339691):
CEAS_08, SpamAssassin and Nazario. Put the CSV files next to the notebook
(in Colab: upload them to /content) using the names
`CEAS_08.csv`, `SpamAssasin.csv`, `Nazario.csv`.

## Run
1. Open `phishing_project.ipynb` in Google Colab.
2. Upload the three CSV files.
3. Run the cells in order (random seed 42).
4. Optional demo: `pip install -r requirements.txt` then `streamlit run app.py`
   (needs `phish_model.joblib` produced by the notebook).

## Results
Saved in `results/`. Main finding: hybrid features add very little internally
(F1 0.9970 text vs 0.9976 hybrid) and do not help externally; adding real
phishing emails to training matters much more.

## Limitations
The "spam/phishing" class in CEAS-08 and SpamAssassin is mostly spam, Nazario
halves come from one source, and URL addresses are mostly absent from
Nazario's text field.
