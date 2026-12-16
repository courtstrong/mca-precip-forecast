# MCA Precipitation Forecast

This repository contains code and resources for performing Maximum Covariance Analysis (MCA) to forecast precipitation based on sea surface temperature (SST) data. The repository includes Python scripts, a mathematical explanation in PDF format, and precomputed artifacts for standalone forecasting.

## Repository Contents

### Files
- **`01_build_model_parameters.py`** *(Optional)*:
  - This script builds the MCA model parameters, including detrending, z-scoring, and computing MCA patterns and scores.
  - Outputs the `mca_training_artifacts.nc` file, which contains the precomputed artifacts for forecasting.

- **`02_perform_forecast.py`**:
  - This script uses the precomputed MCA artifacts to perform precipitation forecasts based on SST data.
  - Requires the `mca_training_artifacts.nc` file.

- **`MCA_based_precip_forecast.pdf`**:
  - A detailed explanation of the mathematical formulation behind the MCA process, including detrending, z-scoring, area weighting, and the linear regression model used for forecasting.

- **`mca_training_artifacts.nc`**:
  - A NetCDF file containing precomputed MCA artifacts, including SST and precipitation coefficients, regression parameters, and other metadata.
