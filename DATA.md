# Data dictionary

## Conditional forecasts

The three [E21 forecast tables](outputs/e21/) contain one row per scored asset-month. `main_li.csv` covers US lithium-ion plants, `main_ps.csv` covers pumped storage and `main_act.csv` covers home batteries in the Australian Capital Territory (ACT). Plant energy is in MWh and home energy is in kWh. Blank entries denote unavailable estimates. Keep zero intake in the aggregate error calculation.

| Column | Meaning |
| --- | --- |
| `key` | Plant identifier within a technology or a release-specific battery label |
| `t` | Calendar month encoded as 12 × year + month − 1, with January numbered 1 |
| `n`, `active` | Earlier eligible records and the subset with positive intake and delivery |
| `c`, `d`, `x` | Observed intake, delivery and delivery plus change in stored energy. For US plants the change is unobserved and set to zero. |
| `own`, `ratio` | Local two-term prediction and local ratio prediction. `fallback` marks use of the ratio when the fit was unavailable. |
| `kin`, `median`, `swap` | Predictions from matched peers, all eligible peers and the closest peer. `donors` counts the matched peers. |
| `other`, `shrink` | Prediction from another technology and the weighted combination of local and matched forecasts |
| `attributes`, `global`, `trained` | Regression corrections to the peer and local predictions and a flag for regression availability |
| `r1` … `r12`, `a1` … `a12` | Ratio predictions using the indicated number of earlier eligible or active records. The ACT comparison ends at six. |

To reproduce the main comparison, select rows with `n >= 12` for plants and `n >= 6` for homes. For each predictor compute `100 * sum(abs(predicted - c)) / sum(c)`. For site-level estimates use only sites with positive total intake in that comparison. This explains why Fig. 3b and the scatter plots can cover different numbers of sites.

[E21 results](outputs/e21/results.json) contain the main analysis, the monthly-only filter, lagged equipment information and the check excluding nearly constant annual ratios. [E24](outputs/e24/results.json) describes the distributions, sensitivity to the treatment of extreme ratios, matched comparisons and dispatch diagnostics.

## Starting estimates

The three [E26 tables](outputs/e26/) contain one row per scored plant-month under the E21 rules. `kernel_li.csv` covers US lithium-ion plants and `kernel_ps.csv` pumped storage, row for row as in the E21 tables. `kernel_small.csv` covers the few sodium-based (`na`), nickel-based (`ni`), flow (`fl`, as filed), mixed-chemistry (`mix`) and flywheel (`fw`) plants that file monthly quantities. Energy is in MWh. Blank entries denote unavailable estimates.

| Column | Meaning |
| --- | --- |
| `family`, `key`, `t`, `n`, `active`, `c`, `d`, `x`, `donors` | Technology group, followed by the E21 columns of the same names |
| `own`, `ratio`, `fallback`, `swap` | As in the E21 tables |
| `pub` | Delivery divided by the published fleet-average round-trip efficiency, 0.82 for batteries and 0.79 for pumped storage |
| `other`, `rest` | Predictions from the median coefficients of the other technology and of all other families pooled |
| `median`, `kin` | Predictions from the median coefficients of all eligible plants of the family and of the 20 matched plants |
| suffix `_fixed` | That starting estimate combined with `own`, with weight `n / (n + 2)` on `own` |
| suffix `_learned` | The E21 weighting rule applied to that starting estimate. `kin_learned` equals `shrink` in the E21 tables. |
| suffix `_bayes` | The plant's own coefficients shrunk towards the starting estimate, with a strength set by the spread and the residuals of the estimate's own sources |

[E26 results](outputs/e26/results.json) give pooled errors by the number of earlier records, paired differences with intervals, the fixed cohort of 318 plants, the months after the efficiency was published, the small families and the outcomes of five expectations written before scoring. To reproduce a pooled error, select the rows of a band of `n` and compute `100 * sum(abs(predicted - c)) / sum(c)`.

## Figure data and dispatch

- In [E25](outputs/e25/), `sites.csv` gives quartiles of monthly delivery adjusted for inventory as a percentage of intake. `first` and `second` give half-record medians. In `homes.csv`, `h` counts observed hours. In `errors.csv` the prediction columns are absolute errors as percentages of site intake. In `plant.csv` they are intake forecasts in MWh.
- In `curves.csv`, `n` counts earlier records. The `all` group varies in composition. The `fixed` group contains 318 plants. In `capacity.csv` van values are kWh and German values are percentages of nameplate capacity. Dated columns give van measurements. Labels beginning with DE refer only to this release.
- [E22](outputs/e22/) separates the 100 eligible batteries (`act.csv`) from the 81 simulated pairings (`pairs.csv`). Each record contains fitted loss terms, intake and prediction errors. The paired file also contains 56-day bills in Australian dollars. The conversion coefficient `alpha` is dimensionless and standing power `beta` is in kW. `known` denotes the parameters used to simulate the battery. The paired load and battery came from different homes.
- `schedule_all.csv` reports hourly stored energy in kWh for four 14-day periods, with the import price in A$/kWh. `schedule.csv` is the earlier three-day extract. Figure 7 uses the four-period export.
- The [E23 results](outputs/e23/results.json) compare measured water-heater use across years. The [E13 data](outputs/e13/) cover annual plant outcomes. The [E11](outputs/e11/) and [E12](outputs/e12/) folders include capacity and event summaries. E11 gzip files are ordinary compressed CSV tables.

## Provenance

Files under [data/runs](data/runs/) are selected simulation summaries. The base case uses a time-of-use tariff. The single-rate case is under `variants/flat/`. The other six variant directories supply sensitivity comparisons. E8 batch results are summarised in `x27_batch`. The full sets of per-home trajectories and solver labels are excluded.

ACT and German device labels in the released figure data were recoded. Source household and battery identifiers were removed from paired simulations and nonessential household records were omitted from the simulation summaries. The original providers' file names and checksums in the acquisition manifests identify downloads. There is no lookup table connecting those file names to the recoded labels.

Use [checks/data.json](checks/data.json) to verify the public files. Historical `inputs` hashes in E24 and E25 identify the original analysis inputs before release preparation. The public plotting scripts check the corresponding released files, including the recoded tables. Historical references to WORLD_SPEC in the research code denote sections of the working protocols summarised in the [protocol guide](analysis/PROTOCOLS.md).
