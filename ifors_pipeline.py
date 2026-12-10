"""
Run the full IFORS workflow (curve fit -> readout -> temperature estimates)
with a single function call, from a Jupyter notebook or the terminal.

Terry Lee, April 2026

Requires `ifors_run_function_TL.run_ifors` (IFORS modified to run as a
function instead of in batch mode) to be importable from the working
directory.

Notebook usage
--------------
    from ifors_pipeline import run_ifors_pipeline

    df = run_ifors_pipeline(
        batch='REHR/Batch1',
        config='config/ifors_default_config_exclude3_600_1150.cfg',
        reference_data='docs/reference_series_data_UNR.txt',
    )

Terminal usage
--------------
    python ifors_pipeline.py REHR/Batch1 \
        --config config/ifors_default_config_exclude3_600_1150.cfg \
        --reference docs/reference_series_data_UNR.txt
"""

from pathlib import Path
import shutil

import pandas as pd

from ifors_run_function_TL import run_ifors


def _snapshot(folder, suffixes):
    """Return the set of files in `folder` with the given suffixes."""
    return {f for f in Path(folder).iterdir() if f.is_file() and f.suffix in suffixes}


def _move_new_files(before, folder, suffixes, out_dir):
    """Move files with `suffixes` that appeared in `folder` since `before`."""
    moved = []
    for f in _snapshot(folder, suffixes) - before:
        dst = out_dir / f.name
        shutil.move(str(f), dst)
        moved.append(dst)
    return moved


def run_ifors_pipeline(batch,
                       config,
                       reference_data,
                       spectra_root='spectra',
                       results_root='results',
                       output_csv='ifors_temperature_estimates.csv',
                       verbose=True):
    """
    Run IFORS curve fitting, readout, and temperature estimation for one
    batch of Raman spectra, then merge the results into a single CSV.

    Parameters
    ----------
    batch : str or Path
        Sub-folder of the spectra, e.g. 'CJ_Albion/Batch3'. Spectra are read
        from `spectra_root/batch/*.txt` and results are written to
        `results_root/batch/`.
    config : str or Path
        IFORS configuration file (.cfg).
    reference_data : str or Path
        Reference series data used for the temperature calibration.
    spectra_root : str or Path, default 'spectra'
        Folder that holds all spectra.
    results_root : str or Path, default 'results'
        Folder where batch results are saved.
    output_csv : str, default 'ifors_temperature_estimates.csv'
        Name of the merged output CSV (saved in the batch results folder).
    verbose : bool, default True
        Print progress messages.

    Returns
    -------
    pandas.DataFrame
        Temperature estimates merged with the fitted spectral parameters.
    """
    batch = Path(batch)
    config = str(config)
    work_dir = Path('.')  # IFORS writes its outputs to the working directory

    # ---- Inputs and output folder ----
    spectra = sorted((Path(spectra_root) / batch).glob('*.txt'))
    if not spectra:
        raise FileNotFoundError(f"No .txt spectra found in {Path(spectra_root) / batch}")

    out_dir = Path(results_root) / batch
    out_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print(f"[IFORS] {len(spectra)} spectra in {Path(spectra_root) / batch}")
        print(f"[IFORS] Results -> {out_dir}")

    # ---- Step 1: curve fitting ('cf') ----
    if verbose:
        print("[IFORS] Step 1/4: curve fitting")
    suffixes = {'.npz', '.pdf', '.png'}
    before = _snapshot(work_dir, suffixes)
    run_ifors(config, option='cf', file_list=[str(f) for f in spectra])
    _move_new_files(before, work_dir, suffixes, out_dir)

    # ---- Step 2: read out fit results ('ro') ----
    if verbose:
        print("[IFORS] Step 2/4: reading out fit results")
    npz_files = sorted(out_dir.glob('*.npz'))
    suffixes = {'.fit', '.pdf', '.png'}
    before = _snapshot(work_dir, suffixes)
    run_ifors(config, option='ro', file_list=[str(f) for f in npz_files])
    _move_new_files(before, work_dir, suffixes, out_dir)

    fit_path = out_dir / 'ifors_averaged_data.fit'
    if not fit_path.exists():
        raise FileNotFoundError(f"Expected readout file not found: {fit_path}")

    # ---- Step 3: temperature estimates ('et') ----
    if verbose:
        print("[IFORS] Step 3/4: estimating temperatures")
    run_ifors(config, option='et', file_list=[str(fit_path)],
              reference_data=[str(reference_data)])

    temp_src = work_dir / 'temperature_estimates.txt'
    temp_path = out_dir / temp_src.name
    shutil.move(str(temp_src), temp_path)

    # ---- Step 4: merge temperatures with fit parameters ----
    if verbose:
        print("[IFORS] Step 4/4: merging results")
    df_temp = pd.read_csv(temp_path, sep=r'\s+')
    df_temp['sample'] = df_temp['sample'].str.replace('fit_', '', regex=False)
    df_temp = df_temp.drop(columns=['conf_int_lvl:0.95', 'pred_int_lvl:0.90'],
                           errors='ignore')

    df_fit = pd.read_csv(fit_path, sep=r'\s+')
    df_fit['sample'] = df_fit['sample'].str.replace('fit_', '', regex=False)

    df = pd.merge(df_temp, df_fit, on='sample')
    csv_path = out_dir / output_csv
    df.to_csv(csv_path, index=False)

    if verbose:
        print(f"[IFORS] Done: {len(df)} samples with temperature estimates -> {csv_path}")

    return df


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Run the full IFORS workflow for one batch of spectra.')
    parser.add_argument('batch', help="Batch sub-folder, e.g. 'CJ_Albion/Batch3'")
    parser.add_argument('--config', required=True, help='IFORS configuration file (.cfg)')
    parser.add_argument('--reference', required=True, help='Reference series data file')
    parser.add_argument('--spectra-root', default='spectra')
    parser.add_argument('--results-root', default='results')
    args = parser.parse_args()

    run_ifors_pipeline(args.batch, args.config, args.reference,
                       spectra_root=args.spectra_root,
                       results_root=args.results_root)
