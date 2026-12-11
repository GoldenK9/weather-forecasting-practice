# Weather dataset

Source: Alistair King, [Weather Long-term Time Series Forecasting on Kaggle](https://www.kaggle.com/datasets/alistairking/weather-long-term-time-series-forecasting). Download the dataset there; the CSV is not bundled with this repository. Check the dataset page for its current license and redistribution terms.

Place a compatible CSV at `Data/cleaned_weather.csv`, or run:

```bash
python run.py train --data path/to/weather.csv --no-show
```

## Format

The default model expects a header, a `date` column, and 20 numeric observation columns, including the prediction target `T` (air temperature in degrees Celsius). The local dataset uses:

```text
date,p,T,Tpot,Tdew,rh,VPmax,VPact,VPdef,sh,H2OC,rho,wv,max. wv,wd,rain,raining,SWDR,PAR,max. PAR,Tlog
```

Timestamps must be chronological and on a 10-minute grid, formatted as `YYYY-MM-DD HH:MM:SS`. Unit suffixes in column names are stripped, so `T (degC)` maps to `T`. `Date Time` is accepted as a column name alias for `date`.

The loader moves `T` to the final numeric position internally. Preserve all other feature ordering between training and evaluation. The decoder uses the known calendar features, historical temperature, and zeros for future temperature values. Future observed temperatures are used only as evaluation labels.

## Cleanup and splitting

Cleanup happens in memory and never overwrites the downloaded file:

1. Drop identical duplicate rows. Reject conflicting observations at the same timestamp.
2. Restore missing timestamps on the 10-minute grid.
3. Treat `-9999`, infinities, and empty numeric values as missing. Forward fill using earlier observations only; reject missing values at the beginning that have no preceding observation.
4. Split chronologically into 80% train, 10% validation, and 10% test. Fit standardization on train and reuse those statistics for the other splits.

Each split must contain at least `enc_len + pred_len` rows (120 by default). Windows are kept within their split. Imputed observations, including imputed targets, are currently included in evaluation; record this choice when reporting results.

## Local data audit

The supplied local CSV has 52,696 rows covering `2020-01-01 00:10:00` through `2021-01-01 00:00:00`. The audit found one identical duplicate timestamp, nine missing 10-minute timestamps, one `-9999` wind-speed value, and thirty `-9999` maximum-PAR values. The loader reports these repairs and produces 52,704 regularly spaced rows. These counts describe the local file reviewed here, not every possible version of the Kaggle download.
