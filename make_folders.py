## Function to create folders for running IFORS
## By Terry Lee Nov 2026

from pathlib import Path
import pandas as pd

# Find all Raman spectra
def find_spectra(path):
    batch = Path(path)
    files = list((Path('spectra') / batch).glob('*.txt')) # Make sure put all your spectra into a folder call 'spectra' (like the usual way)

    return batch, files

# Create folders to store results
def create_result_folder(batch):
    out_dir = (Path('results') / batch)
    out_dir.mkdir(parents = True, exist_ok = True)

    return out_dir

# Find the spectra that haven't been ran yet, that is spectra that doesn't have any output in the result folders
def find_missing_files(out_dir, files):
    # Get .npz file stems (names without extension)
    npz_stems = {f.stem.replace('fit_', '') for f in Path(out_dir).glob('*.npz')}
    
    # Find .txt files that don't have a corresponding .npz
    missing = [f for f in files if Path(f).stem not in npz_stems]
    
    return missing

## Convert .txt temperature result to a .csv
def convert_temperature_to_csv(out_dir):
    # Open .txt in pandas
    df = pd.read_csv(Path(out_dir) / 'temperature_estimates.txt', sep=r'\s+')

    # Rename sample to remove 'fit_'
    df['sample'] = df['sample'].str.replace('fit_', '')

    # Remove columns
    df.drop(columns=['conf_int_lvl:0.95', 'pred_int_lvl:0.90'], inplace=True)

    # Read .fit file
    fit_file = pd.read_csv(Path(out_dir) / 'ifors_averaged_data.fit', sep=r'\s+')

    # Rename sample to remove 'fit_'
    fit_file['sample'] = fit_file['sample'].str.replace('fit_', '')

    # Merge .fit with .txt
    df_combined = pd.merge(df, fit_file, on='sample')

    # Export as csv
    out_path = Path(out_dir) / 'ifors_temperature_estimates.csv'
    df_combined.to_csv(out_path, index=False)