# PhysAI-Storage

Data and code for *Physical artificial intelligence across energy storage and the individuality of each asset* by Yunfei Bai and Wei He.

Whose operating record best predicts how much electricity a storage asset will draw for a given delivery? The study compares an asset's own history with records from similar assets and from other technologies. It asks how specific a starting estimate must be before an asset has a record, and what such a start still adds afterwards. It also examines capacity forecasts and the effect of estimated losses on simulated household bills.

## Reproduce the paper

Use Python 3.12 in a fresh environment. From the repository root, run

```sh
python -m pip install -r requirements.txt
python reproduce.py --all
```

The analysis reads the released data offline. It verifies file checksums, recalculates the pooled errors in Figs 3b and 5 and the paired bill differences in Fig. 7b, runs synthetic tests and writes **seven main figures, twelve supplementary figures and 54 LaTeX files** to `build/`. The LaTeX files contain numerical macros, tables and generated passages. The script checks their contents against the manuscript inputs after normalising line endings. It does not compile a manuscript or require LaTeX.

For a quick check, run `python reproduce.py --check` with Python's standard library alone. Running `python reproduce.py` without options draws the seven main figures and Supplementary Fig. 1. The rendering scripts work in a temporary copy and leave the archived results unchanged. Figure fonts can vary across platforms. The E24 synthetic test includes identical sites, for which SciPy may warn that a rank correlation is undefined.

### Expected results

Each entry is the sum of absolute prediction errors divided by total observed intake on the same site-months. The plant comparison requires at least 12 earlier eligible records and the home comparison requires six.

| Cohort | Site-months | Own record | Matched peers | Other technology |
| --- | ---: | ---: | ---: | ---: |
| US lithium-ion plants | 15,550 | 3.05% | 4.83% | 6.90% |
| US pumped storage | 3,385 | 12.36% | 17.49% | 22.85% |
| Australian home batteries | 599 | 2.29% | 5.93% | Unavailable |

Starting estimates for US lithium-ion plants (Fig. 5) use the same error. The first three estimates use no record of the plant. The last shrinks the plant's own coefficients towards those of the matched plants.

| Earlier records | Site-months | Own record | Published efficiency | Pumped storage | 20 matched plants | Own, shrunk towards matched |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| None (first month) | 866 | Unavailable | 8.96% | 8.99% | 9.27% | Unavailable |
| One or two | 1,696 | 9.42% | 9.74% | 8.96% | 7.85% | 6.16% |
| Twelve or more | 15,550 | 3.05% | 7.54% | 6.90% | 4.83% | 2.99% |

Of five expectations written down before this comparison was scored, three held, one held in part and one failed. The [protocol guide](analysis/PROTOCOLS.md) lists them.

The dispatch experiment paired 81 Australian home load profiles with batteries from a separate study. Over 56 simulated days, replacing peer estimates with local estimates saved 0.08% of the mean bill. Supplying the simulated battery's loss parameters saved 0.55% relative to the same baseline.

## Find a result

| Figure | Released data and analysis |
| --- | --- |
| 1 · Records and locations | [Plant locations](outputs/e25/plants.csv), state outlines, coverage and sample counts in [E25](outputs/e25/) |
| 2 · Differences between assets | [Site distributions](outputs/e25/sites.csv) and [two batteries with the same ratings](outputs/e25/homes.csv) |
| 3 · Forecast sources | [Monthly forecasts](outputs/e21/), [site-level errors](outputs/e25/errors.csv) and [one plant](outputs/e25/plant.csv) |
| 4 · Length of history | [Learning curves](outputs/e25/curves.csv) and [paired comparisons](outputs/e24/results.json) |
| 5 · Starting estimates | [Monthly forecasts by origin and rule](outputs/e26/), their [summary](outputs/e26/results.json) and the [water-heater comparison](outputs/e23/results.json) |
| 6 · Longer horizons | [Vans and home systems](outputs/e25/capacity.csv) and [annual plant forecasts](outputs/e13/forecast_targets.csv) |
| 7 · Dispatch | [Paired simulations](outputs/e22/pairs.csv) and [four operating periods](outputs/e25/schedule_all.csv) |
| Supplementary figures and tables | [Rendering steps](supplement.py), [simulation summaries](data/runs/) and [field comparisons](outputs/) |

[Data dictionary](DATA.md) · [Study protocols and chronology](analysis/PROTOCOLS.md) · [Original data and model inputs](SOURCES.md)

## Scope of the release

The repository contains derived observations, forecasts, simulated outcomes, run summaries and the analysis source. Original meter traces, third-party archives and large intermediate solver files remain outside the repository. The source guide identifies the original releases and records known access limitations. Please cite the original providers when using their data.

The experiment numbers E1–E26 follow the order of the research. The current monthly comparison uses E21, and E26 adds the comparison of starting estimates on the same records. Earlier tests in E16–E20 used a broader sample and are reported separately in the supplement. The [protocol guide](analysis/PROTOCOLS.md) distinguishes planned comparisons from analyses added after outcomes had been inspected.

- [`src/`](src/) contains the simulation, analysis and reporting code. [`x56_figures.py`](src/x56_figures.py) draws six of the current main figures and [`x57_kernel.py`](src/x57_kernel.py) draws Fig. 5.
- [`hpc/`](hpc/) contains the field-data processing, forecasting, validation and dispatch programs used on King's College London's CREATE cluster. The [source guide](SOURCES.md) describes the inputs for an independent analysis.
- [`checks/`](checks/) contains SHA-256 digests of the released data and the expected generated LaTeX files. The default workflows use the archived results. They do not repeat the original one-time forecasting and simulation runs.
