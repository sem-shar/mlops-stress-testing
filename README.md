#### Loan Eligibility Stress-Testing Pipeline

##### What it is

- A small MLOps project that predicts whether someone earns over $50K a year (used as a stand-in for loan eligibility), trained on the Adult Census dataset.
- Its main focus is stress-testing the model for fairness, robustness, recall stability and data drift before it is trusted.

##### Features
- Trains 5 models (Logistic Regression, SVM, KNN, Decision Tree, Random Forest) and logs each run to MLflow under the income_prediction experiment.
- Picks the best model by averaging three scores: recall, fairness (gender approval-rate gap) and robustness (how often predictions flip when hours.per.week is nudged by 1).
- Serves predictions through a FastAPI app at POST /predict.
- Includes a dark-themed dashboard (index.html) with a Prediction tab and a Stress Tests tab.
- Runs four pass/fail tests that exit with an error when a threshold is broken:
- - Bias: the male/female approval-rate gap must be 0.2 or less.
- - Recall: recall must be at least 0.5 on clean data, and drop no more than 10 points under three shift scenarios (capital gain +50%, hours +20%, age +5 years).
- - Robustness: prediction flip rate must be 15% or less under Gaussian noise on age, hours and capital gain.
- - Drift: PSI is checked on 3 features (fail above 0.25), plus a shift in approval rate (fail above 5 points).
- Generates shifted test data (simulate_data.py) to feed the drift test.
- GitHub Actions runs the whole pipeline on every push to master.

##### Project structure
- train.py – trains, logs and selects the best model, and saves the test split
- app.py – FastAPI service that loads the best model
- simulate_data.py – creates simulated_data.csv and drift_summary.json
- tests/ – bias_test.py, recall_test.py, robustness_test.py, drift_test.py
- index.html – prediction and stress-test dashboard
- data/ – adult.csv, test split and simulated data
- models/ – saved .pkl models and best_model.json
- mlruns/, mlflow.db – MLflow tracking store
- .github/workflows/ml_pipeline.yml – CI pipeline
- Dockerfile, requirements.txt – packaging (Python 3.14)
- .dvc/, .dvcignore – DVC set up, but no remote or tracked files yet
  
#### How to run

- Clone the repo and install dependencies:
  ```bash
  git clone https://github.com/sem-shar/mlops-stress-testing.git
  cd mlops-stress-testing
  pip install -r requirements.txt
  ```
- Train the models:
  ```bash
  python train.py
  ```
- Run the tests one at a time:
  ```bash
  python tests/bias_test.py
  python tests/recall_test.py
  python tests/robustness_test.py
  python simulate_data.py        # run this before the drift test
  python tests/drift_test.py
  ```
- Start the API:
  ```bash
  uvicorn app:app --port 8000
  ```
- Open `index.html` in a browser for the dashboard.
- Or use Docker:
  ```bash
  docker build -t loan-stress-test .
  docker run -p 8000:8000 loan-stress-test
  ```
- View experiments:
  ```bash
  mlflow ui
  ```

#### Things to know

- The dashboard calls a hosted API at `mlops-stress-testing.onrender.com`. To use your local API, change the URL in `index.html`.
- The numbers on the Stress Tests tab are hardcoded, not live results.
- Inputs are label-encoded numbers (for example `sex`: 1 is male, 0 is female), not raw text.
- `train.py` overwrites the committed models and test data.

#### Future scope and improvements

**Stress tests**

- Replace the flip rate with F1 averaged per feature, and tighten the threshold. Justify every threshold with a rationale or baseline.
- Use the noise levels the comment describes. The code uses only 10% and 50%, not 100%.
- Make the tests config-driven and dataset-agnostic.
- Add precision, F1 and PR-AUC alongside recall.
- Cover all features and categorical drift, not just three numeric ones.

**Fairness**

- Add equal opportunity, equalized odds and disparate impact ratio.
- Cover other protected attributes (race, age, country), not just sex.
- Try mitigation such as reweighing, per-group threshold tuning, or class weights.

**Modelling**

- Scale features before SVM, KNN and Logistic Regression. Currently nothing is scaled.
- Use one-hot or target encoding for nominal columns, since label encoding implies a false order.
- Save the encoders and preprocessing in a pipeline, so the API takes raw values instead of encoded integers.
- Add cross-validation and hyperparameter tuning, and compare imbalance handling (SMOTE vs class weights).

**MLOps and deployment**

- Make DVC actually track the data (it's set up but unused), and add a remote.
- Add a model registry with promotion rules, so a model that fails the tests can't be deployed.
- Replace pickle with a safer format, or load models through MLflow.
- Add live monitoring with real drift detection and alerts.
- Make the dashboard read live test results instead of hardcoded numbers.
- Add concept drift detection, not just covariate drift, and automatic retraining triggers.
