# Human Activity Recognition Using Multichannel Sensor Data

A machine learning project for classifying **12 human activities** from multichannel time-series sensor readings.

## Project overview

Each sample contains 250 time steps from 23 sensor channels, collected at 50 Hz (approximately 5 seconds per sample). The notebook builds a complete workflow from data cleaning and signal processing to feature extraction, model comparison, and Kaggle submission generation.

## Workflow

1. **Data inspection and cleaning** — handles placeholder values, decimal-comma formatting, sentinel values, and missing readings.
2. **Signal preprocessing** — applies a median filter and interpolation.
3. **Feature engineering** — extracts 621 features, including:
   - Statistical and time-domain features
   - FFT-based frequency-domain features
   - Three-axis magnitude features
   - Inter-axis correlation features
4. **Model comparison** — evaluates Random Forest, Extra Trees, Logistic Regression, RBF SVM, and a soft-voting ensemble.
5. **Prediction** — trains the selected Random Forest + Extra Trees soft-voting ensemble and generates a submission file.

## Repository contents

- `Human_Activity_Recognition.ipynb` — end-to-end project notebook.

## Requirements

Python 3 with the following libraries:

- NumPy
- pandas
- SciPy
- scikit-learn

## Running the notebook

1. Clone or download this repository.
2. Install the dependencies listed above.
3. Open the notebook in Jupyter Notebook, JupyterLab, or Google Colab.
4. Add the competition's `train.csv` and `test.csv` files in the input location expected by the notebook, or update the data-loading paths.
5. Run the cells in order.

**Dataset note:** The competition dataset is not included in this repository. Use the dataset provided by the original course/Kaggle competition and follow its access and usage terms.

## Validation note

The notebook uses five-fold cluster-based validation within activity groups. This is not subject-wise validation and does not guarantee that samples from the same participant are separated across folds.

## Competition result

The best recorded submission shown during the project achieved a **0.935 public leaderboard score** and a **0.975 private leaderboard score**. These are leaderboard scores, not claims of model accuracy.

## Tools

Python · NumPy · pandas · SciPy · scikit-learn · Jupyter Notebook
