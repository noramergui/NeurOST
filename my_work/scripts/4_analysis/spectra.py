"""Spectral tools: power spectral density (PSD) along columns of the SWOT swath, spectral score and effective resolution.

Not meant to be run: it is imported by compute_spectra.py and plot_spectra.py.
The functions come unchanged from the notebooks psd_neurost_swot.ipynb and comparaison_swot.ipynb (now in
my_work/archive/notebooks/analyses/anciens/); only their names and comments were translated, and the lon/lat box is
passed as an argument.

Method:
  - a "column" of the swath is the line of KaRIn pixels at a given cross-track distance (here +-10, 20, ... 60 km);
  - along each column, SWOT and the map are cut into segments of 200 points at 2 km (400 km), every 50 points,
    keeping only stretches without gaps;
  - PSD with Welch's method, one window per segment (Hann window, mean removed), averaged over all segments;
  - score = 1 - PSD(map - SWOT) / PSD(SWOT); the effective resolution is the wavelength where the score drops below
    0.5 (Ballarotta et al., 2019).
"""
import numpy as np
import scipy.signal
import xarray as xr

COLUMNS = [-60, -50, -40, -30, -20, -10, 10, 20, 30, 40, 50, 60]   # cross-track distances (km)
N_POINTS, STEP, DX = 200, 50, 2.0                                   # segment length, sliding step (points), spacing (km)


def open_swot(path):
    """Open a SWOT file and add ssh_corr: SSH minus the long-wavelength errors of KaRIn (as for the fine-tuning)."""
    ds = xr.open_dataset(path)
    ds["ssh_corr"] = (ds["ssha_unfiltered"]
                      - ds["LongWavelenghtError_cnst_swot_karin"]
                      - ds["LongWavelenghtError_lin_swot_karin"])
    return ds


def extract_column(ds, neurost_map, j, box):
    """SWOT and the merged NeurOST map along column j of the swath, inside the lon/lat box.
    Points are not removed but set to NaN: removing them would glue together distant points and bias the PSD."""
    lon_min, lon_max, lat_min, lat_max = box
    lat_col = ds.latitude.values[:, j]
    lon_col = (ds.longitude.values[:, j] + 180) % 360 - 180          # to [-180, 180]
    ssh_col = ds["ssh_corr"].values[:, j]

    in_box = (lon_col >= lon_min) & (lon_col <= lon_max) & (lat_col >= lat_min) & (lat_col <= lat_max)
    ssh_col = np.where(in_box, ssh_col, np.nan)

    # point by point interpolation (the NeurOST map is in [0, 360])
    lon_interp = xr.DataArray(lon_col % 360, dims="points")
    lat_interp = xr.DataArray(lat_col, dims="points")
    map_col = neurost_map.sla.interp(longitude=lon_interp, latitude=lat_interp).values
    map_col = np.where(np.isfinite(ssh_col), map_col, np.nan)
    return ssh_col, map_col


def cut_segments(ssh, other, n_points, step):
    """Cut two 1D series (same points) into segments of n_points without NaN. Returns two lists of arrays."""
    valid = np.isfinite(ssh) & np.isfinite(other)

    # a) find the continuous stretches of valid points
    stretches = []          # list of (start, end), end excluded
    start = None
    for i in range(len(valid)):
        if valid[i] and start is None:
            start = i
        if not valid[i] and start is not None:
            stretches.append((start, i))
            start = None
    if start is not None:
        stretches.append((start, len(valid)))

    # b) sliding window in each stretch
    segments_ssh, segments_other = [], []
    for start, end in stretches:
        if end - start < n_points:          # stretch too short
            continue
        for i0 in range(start, end - n_points + 1, step):
            segments_ssh.append(ssh[i0:i0 + n_points])
            segments_other.append(other[i0:i0 + n_points])
    return segments_ssh, segments_other


def psd(segments):
    """Welch PSD: the segments are put end to end, one Welch window = one segment. The k = 0 value is dropped.
    Returns wavenumbers (cycles/km) and PSD (m^2 / (cycles/km))."""
    k, p = scipy.signal.welch(np.asarray(segments).flatten(), fs=1.0 / DX, nperseg=N_POINTS, scaling="density", noverlap=0)
    return k[1:], p[1:]


def spectral_score(segments, swot_segments):
    """Wavenumbers, PSD of the map, and score 1 - PSD(map - SWOT) / PSD(SWOT)."""
    k, p_swot = psd(swot_segments)
    _, p_map = psd(segments)
    _, p_error = psd(np.asarray(segments) - np.asarray(swot_segments))
    return k, p_map, 1 - p_error / p_swot


def effective_resolution(k, score):
    """Wavelength (km) where the score first drops below 0.5 (linear interpolation in k). NaN if never above 0.5."""
    below = np.where(score < 0.5)[0]
    if len(below) == 0 or below[0] == 0:
        return np.nan
    i = below[0]
    fraction = (score[i - 1] - 0.5) / (score[i - 1] - score[i])
    return 1 / (k[i - 1] + fraction * (k[i] - k[i - 1]))
