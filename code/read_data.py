
import numpy as np
from reading_noresm import read_noresm_cmor, Modelinfo, global_avg
import functions_heatbudget as fhb
import xarray as xr
import shap

#Reading the NorESM data, for a specific model and time period
SEASON_MONTHS = {"summer": [6, 7, 8], "winter": [12, 1, 2]}
def read_data(period="historical",season = "winter", dataset=None):
    """    INPUT    """
    modelname = "NorESM2-MM"  # name of model
    realiz = "r1i1p1f1"  # ensemble member
    """ END OF INPUT """

    if period == "historical":
        #Information of experiments in each period
        exps = "historical"
        activity_id = "CMIP"

    elif period == "ssp585":
        #Information of experiments in each period
        exps = "ssp585"
        activity_id = "ScenarioMIP"
    elif period == "sample":
        #Information of experiments in each period
        exps = "historical"
        activity_id = "CMIP"
    else:
        raise ValueError("Period must be either 'historical', 'ssp585', or 'sample'.")

    model = Modelinfo(name=modelname, activity_id=activity_id, expid=exps, realiz=realiz)

    #Reading the different experiments and getting the 30 year periods
    if dataset == "sample": #already selected relevant season and Arctic region
        var_s = xr.open_dataset(f"../data/var_{period}_{season}.nc")
        base_s = xr.open_dataset(f"../data/base_{period}_{season}.nc")
    else:
        if period == "historical":
            var = fhb.read_atmos_data(model=model,first_year = 1985,last_year = 2014)
            base = fhb.read_atmos_data(model=model,first_year = 1850,last_year = 1879)
        elif period == "ssp585":
            var = fhb.read_atmos_data(model=model,first_year = 2071,last_year = 2100)
            model_base = Modelinfo(name=modelname, activity_id="CMIP", expid="historical", realiz=realiz)
            base = fhb.read_atmos_data(model=model_base,first_year = 1985,last_year = 2014)

        if season not in SEASON_MONTHS:
            raise ValueError(f"season must be one of {list(SEASON_MONTHS)}")
        months = SEASON_MONTHS[season]

        # select season and Arctic
        var_s = var.isel(time=np.isin(var.get_index("time").month, months)).sel(lat=slice(66, None))
        base_s = base.isel(time=np.isin(base.get_index("time").month, months)).sel(lat=slice(66, None))
        # var_s.to_netcdf(f"../data/var_{period}_{season}.nc")
        # base_s.to_netcdf(f"../data/base_{period}_{season}.nc")

    return var_s, base_s


# Load SEB data

SEB_NAMES = ["SAF", "CRE", "HSTORE", "HFLUX", "SWCS", "LWCS"]

# Extra (non-SEB) inputs. Choose from "lat", "lon", "month"; use () for the SEB terms only.
# lon and month are cyclic, so they enter as sin/cos pairs (lon 359 and lon 0 are neighbours, as are Dec and Jan).
EXTRA_FEATURES = ("lat", "lon")#, "month")
EXTRA_COLS = {"lat": ["lat"], "lon": ["sin_lon", "cos_lon"], "month": ["sin_month", "cos_month"]}
FEATURE_NAMES = SEB_NAMES + [c for e in EXTRA_FEATURES for c in EXTRA_COLS[e]]

#Dictionary with info for the partial temperature contribution calculations
_PTC_CACHE = {}   # (period, season) -> Arctic partial temperature fluxes (loaded). _PTC_CACHE.clear() frees the memory.

def get_ptc(period="historical", season="winter"):
    """Partial temperature fluxes (SEB terms, dts, PTC_sum) for the Arctic (lat >= 66) and one season.
    Read and computed only once per (period, season); later calls return the cached result.
    LLM-assisted: Claude, made changes to existing function for more efficiency and flexibility, and added the description of the function
    """
    key = (period, season)
    if key not in _PTC_CACHE:
        ds, base = read_data(period=period,season=season,dataset="sample")
        _PTC_CACHE[key] = fhb.partial_temperature_fluxes(ds, base.mean(dim="time")).load()
    return _PTC_CACHE[key]


def load_SEB_data(return_gridinfo=False, split="blocks", n_test_years=10, block_len=2, seed=2026,
                  extra=None, period="historical", season="winter", dtype=np.float64):
    """Returns numpy arrays (x_tr, y_tr, x_te, y_te) with shapes (N, n_features) and (N, 1).

    Inputs: the 6 SEB terms, plus the features in `extra` (default EXTRA_FEATURES: "lat", "lon", "month";
    the column names are in FEATURE_NAMES / gridinfo["feature_names"]).

    split = "blocks":        the 30 years are cut into consecutive blocks of block_len years and
                             ceil(n_test_years / block_len) blocks are drawn at random as the test set
                             (block_len=1 gives single random years). Tests interpolation.
    split = "chronological": the last n_test_years are the test set. Tests extrapolation.

    With return_gridinfo=True a dict is also returned, with what is needed to map predictions back
    to (time, lat, lon) (see to_grid) and the year of every training row (groups_tr, for GroupKFold).
    dtype: np.float64 for the own NN / JAX code, np.float32 is enough (and half the memory) for PyTorch.
    LLM-assisted: Claude, made changes to existing function for more efficiency and flexibility, and added the description of the function
    """

    if extra is None:
        extra = EXTRA_FEATURES

    ptc = get_ptc(period, season)                       # cached: the slow part is only done once
    dims = ("time", "lat", "lon")
    T, Y, X = (ptc.sizes[d] for d in dims)
    shp, n_space = (T, Y, X), Y * X

    tindex = ptc.get_index("time")
    years, months = np.asarray(tindex.year), np.asarray(tindex.month)

    # ---- all features in ONE array (T, Y, X, F); C-order flattening of (T, Y, X) is kept ----
    seb = ptc[SEB_NAMES].to_array("var").transpose(*dims, "var").values            # (T, Y, X, 6)
    lon = np.deg2rad(ptc.lon.values)
    ang = 2 * np.pi * (months - 1) / 12
    extra_cols = {
        "lat":   [ptc.lat.values[None, :, None]],
        "lon":   [np.sin(lon)[None, None, :], np.cos(lon)[None, None, :]],
        "month": [np.sin(ang)[:, None, None], np.cos(ang)[:, None, None]],
    }
    cols = [seb] + [np.broadcast_to(c, shp)[..., None] for e in extra for c in extra_cols[e]]
    feats = np.concatenate(cols, axis=-1).astype(dtype, copy=False)                # (T, Y, X, F)
    target = ptc.dts.transpose(*dims).values.astype(dtype, copy=False)             # (T, Y, X)
    F = feats.shape[-1]
    feature_names = SEB_NAMES + [c for e in extra for c in EXTRA_COLS[e]]

    # ---- split by whole YEARS (a year is never split between train and test) ----
    uy = np.unique(years)
    if split == "chronological":                        # last n_test_years = test set
        te_years = uy[-n_test_years:]
    elif split == "blocks":                             # random blocks of block_len years = test set
        blocks = [uy[i:i + block_len] for i in range(0, len(uy), block_len)]
        n_te_blocks = int(np.ceil(n_test_years / block_len))
        pick = np.random.default_rng(seed).choice(len(blocks), size=n_te_blocks, replace=False)
        te_years = np.sort(np.concatenate([blocks[i] for i in pick]))
    else:
        raise ValueError("split must be 'blocks' or 'chronological'")
    is_te = np.isin(years, te_years)
    te_idx, tr_idx = np.flatnonzero(is_te), np.flatnonzero(~is_te)

    # ---- flatten (index on the time axis, then reshape) ----
    x_tr, x_te = feats[tr_idx].reshape(-1, F), feats[te_idx].reshape(-1, F)
    y_tr, y_te = target[tr_idx].reshape(-1, 1), target[te_idx].reshape(-1, 1)

    # year of every training row (time is the slowest axis) -> groups for GroupKFold
    groups_tr = np.repeat(years[tr_idx], n_space)

    # ---- remove NaN rows (remember where the test NaNs were, for to_grid) ----
    valid_tr = ~(np.isnan(x_tr).any(1) | np.isnan(y_tr[:, 0]))
    valid_te = ~(np.isnan(x_te).any(1) | np.isnan(y_te[:, 0]))
    shape_te = (len(te_idx), Y, X)
    assert valid_te.shape[0] == np.prod(shape_te), (valid_te.shape, shape_te)

    x_tr, y_tr, groups_tr = x_tr[valid_tr], y_tr[valid_tr], groups_tr[valid_tr]     # boolean indexing copies
    x_te, y_te = x_te[valid_te], y_te[valid_te]

    # ---- standardise with the TRAINING statistics (in place, no extra copies) ----
    x_mean, x_std = x_tr.mean(axis=0), x_tr.std(axis=0)
    y_mean, y_std = y_tr.mean(), y_tr.std()
    for a in (x_tr, x_te):
        a -= x_mean
        a /= x_std
    for a in (y_tr, y_te):
        a -= y_mean
        a /= y_std

    if not return_gridinfo:
        return x_tr, y_tr, x_te, y_te

    coords_te = {"time": ptc.time.values[te_idx], "lat": ptc.lat.values, "lon": ptc.lon.values}
    gridinfo = dict(valid_te=valid_te, shape_te=shape_te, coords_te=coords_te,
                    y_mean=y_mean, y_std=y_std, dims=dims, te_years=te_years, groups_tr=groups_tr,
                    feature_names=feature_names)
    return x_tr, y_tr, x_te, y_te, gridinfo


def to_grid(pred, gridinfo, name="dts"):
    """Standardised predictions/targets on the valid test rows -> DataArray (time, lat, lon) in K.
    LLM-assisted: Claude, created function with description, validated and tested by me
    """
    full = np.full(gridinfo["valid_te"].shape[0], np.nan)
    full[gridinfo["valid_te"]] = np.asarray(pred).ravel() * gridinfo["y_std"] + gridinfo["y_mean"]
    return xr.DataArray(full.reshape(gridinfo["shape_te"]), dims=gridinfo["dims"],
                        coords=gridinfo["coords_te"], name=name)

def to_explanation(values, base, data,gridinfo):
    """Convert SHAP values from standardised units to Kelvin.
    LLM-assisted: Claude, created function with description, validated and tested by me
    """
    return shap.Explanation(values=values * gridinfo["y_std"],
                            base_values=np.full(len(values), float(np.ravel(base)[0]) * gridinfo["y_std"] + gridinfo["y_mean"]),
                            data=data, feature_names=gridinfo["feature_names"])
