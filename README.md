# pyifors

Run the full **IFORS** (Iterative Fitting Of Raman Spectra) workflow for Raman spectroscopy of carbonaceous material (RSCM) thermometry from a Jupyter notebook with a single function call, instead of running each step in batch mode from the terminal.

## What it does
`run_ifors_pipeline()` processes one batch of spectra in four steps:

1. **Curve fitting** (`cf`): fits all spectra in the batch
2. **Readout** (`ro`): extracts the fitted spectral parameters
3. **Temperature estimation** (`et`): converts parameters to temperatures using a reference series
4. **Merge**: combines temperatures and fit parameters into one CSV (`ifors_temperature_estimates.csv`)

All outputs are saved to `results/<batch>/`.

## Quick start
1. Place `ifors_pipeline.py` and `Run_IFORS_TL.ipynb` in your IFORS folder, alongside `ifors_run_function_TL.py`.
2. Put your spectra (`.txt`) in `spectra/<batch>/`.
3. Open `Run_IFORS_TL.ipynb`, set `batch`, `config`, and `reference_data`, and run all cells.

```python
from ifors_pipeline import run_ifors_pipeline

df = run_ifors_pipeline(
    batch='REHR/Batch1',
    config='config/ifors_default_config_exclude3_600_1150.cfg',
    reference_data='docs/reference_series_data_UNR.txt',
)
```

## Requirements
- Python 3, `pandas`
- IFORS, modified to run as a function (`ifors_run_function.py`)

## Credit
This repository provides a notebook interface to IFORS and does not replace it. Please cite the original IFORS publications when using this workflow:
- Lünsdorf, N. K., & Lünsdorf, J. O. (2016). Evaluating Raman spectra of carbonaceous matter by automated, iterative curve-fitting. *International Journal of Coal Geology*, 160–161, 51–62.
- Lünsdorf, N. K., Dunkl, I., Schmidt, B. C., Rantitsch, G., & von Eynatten, H. (2017). Towards a higher comparability of geothermometric data obtained by Raman spectroscopy of carbonaceous material. Part 2: A revised geothermometer. *Geostandards and Geoanalytical Research*, 41(4), 593–612.

Developed by Terry Lee (University of Nevada, Reno).
