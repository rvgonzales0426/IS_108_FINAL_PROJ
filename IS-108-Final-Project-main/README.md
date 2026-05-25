## Setup

Install dependencies:

`pip install numpy pandas matplotlib scikit-learn`

Optional (only if you want the ANN model to run):

`pip install tensorflow`

## Run

From the `IS-108-Final-Project-main/` folder:

`python app.py`

## Using the provided Loan Dataset

1. Click **Load CSV** and select the training file in `Loan Dataset/` (the one that includes `Loan_Status`).
2. (Optional) Click **Load CSV** again and select the test file (no `Loan_Status`).
3. Ensure **Target Column** is `Loan_Status`.
4. Click **Preprocess** then **Train Models**.
5. Click **Predict Sample**:
	- If you loaded the test file, it predicts the first test row.
	- Otherwise, it predicts the first training row.
