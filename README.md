# California Housing Price Prediction

A machine learning project for predicting California housing prices using a **Random Forest Regressor**, a **scikit-learn** preprocessing pipeline, and a prediction comparison script.

## Project Files

| File | Description |
| --- | --- |
| `California Price Prediction.py` | Main script for data preprocessing, training the Random Forest Regressor, and saving the model and pipeline. |
| `Price Prediction Realibity.py` | Script for evaluating model reliability and prediction performance. |
| `compare.py` | Compares actual housing prices (`housing.csv`) against predicted prices (`input.csv`), computes error metrics (`Difference`, `Abs_Error`, `Percent_Error_%`), and exports `comparison.csv`. |
| `comparison.csv` | Generated output comparing actual vs. predicted prices and error percentages. |
| `housing.csv` | California housing dataset used for training and actual price reference. |
| `input.csv` | Input dataset containing predicted housing values for comparison. |
| `model.pkl` | Trained Random Forest Regressor model (stored via **Git LFS**). |
| `pipeline.pkl` | Serialized `scikit-learn` preprocessing pipeline. |
| `requirements.txt` | Python dependencies required to run the project. |

## Setup

1. Clone the repository (ensure **Git LFS** is installed to fetch `model.pkl`):
   ```bash
   git lfs install
   git clone <repository-url>
   cd Shiven
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

To compare actual vs. predicted housing prices and generate `comparison.csv`, run:

```bash
python compare.py
```

This will merge `housing.csv` and `input.csv` on `longitude` and `latitude`, print the total rows compared along with the first 10 results, and save the full comparison to `comparison.csv`.
