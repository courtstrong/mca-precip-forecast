# mca-precip-forecast

SST-based (Maximum Covariance Analysis) forecast of Dec–Mar precipitation for the
western US.

- **[`portable/`](portable/)** is the weekly operational forecast. It is
  self-contained: it loads the shipped MCA weights, gets the latest CFS SST
  forecast, and writes the precipitation forecast NetCDF. **Collaborators should
  use only this folder.** See [portable/README.md](portable/README.md).
- [`research/`](research/) holds the research and development code, including
  rebuilding the MCA weights (`01_build_model_parameters.py`) and the
  documentation of the mathematics (`MCA_based_precip_forecast.pdf`). It isn't
  needed to run the forecast.
