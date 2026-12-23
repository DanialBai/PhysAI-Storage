# Original data and model inputs

The links below identify the releases used in *Physical artificial intelligence across energy storage and the individuality of each asset*. The repository contains derived results. Obtain original records from the cited providers if you want to repeat the analyses from raw data.

## Field measurements

| Record | Source and release | Use in this study |
| --- | --- | --- |
| US storage plants | [PUDL v2026.11.0](https://doi.org/10.5281/zenodo.24119965), `pudl.sqlite.zip`, Forms EIA-860 and EIA-923 | Equipment, locations, energy flows and retirements. The primary monthly comparison uses final data through 2025 and reporting codes M and AM. |
| Australian home batteries | [Sturmberg and Shaw, ACT NextGen trial (2025)](https://doi.org/10.5281/zenodo.14885589) | Monthly energy flows for 100 batteries and parameter estimates for simulated dispatch. |
| Australian solar homes | [Ausgrid Solar home electricity data, archived ZIP](https://pierreh.eu/downloads/Ausgrid_solar_home_data.zip) | Half-hourly consumption, generation and controlled load from July 2010 to June 2013. The simulations use 299 homes for battery replacement and 81 for water heating. |
| German home batteries | [Figgener et al., system metadata (2024)](https://doi.org/10.5281/zenodo.12091223), `Metadata_and_Code.zip`, and [source data for Fig. 8](https://static-content.springer.com/esm/art%3A10.1038%2Fs41560-024-01620-9/MediaObjects/41560_2024_1620_MOESM2_ESM.xlsx) from [the associated article](https://doi.org/10.1038/s41560-024-01620-9) | Nominal capacities and measured capacity tests for the last-test forecasts and the shared rate of decline. |
| Published fleet efficiency | [US Energy Information Administration, Today in Energy, 12 February 2021](https://www.eia.gov/todayinenergy/detail.php?id=46756) | Fleet-average monthly round-trip efficiencies for 2019, 82% for utility-scale batteries and 79% for pumped storage, used as the least specific starting estimate in E26. |
| Danish electric vans | [Thingvad et al. (2021), Table V](https://doi.org/10.1109/TVT.2021.3093161) · [DTU copy](https://backend.orbit.dtu.dk/ws/files/251913315/09468399.pdf) | Measured values outside parentheses for ten vans, converted to kWh using 23.0 kWh of initial usable capacity. |

The ACT batteries and Ausgrid homes came from separate studies. The dispatch experiment paired them by simulation. The Ausgrid analysis used an archive because the original provider had removed the download. The archive's SHA-256 is `5a766f52b6c8b3b72730380f4422e478934bc94640a4b089dd0e0e3c055c5d82`.

The US tables are derived from the [Public Utility Data Liberation Project release by Selvans et al.](https://doi.org/10.5281/zenodo.24119965) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The original SQLite archive had SHA-256 `5629e1d00a2b770dad6cebf97f0b609ec5b974dc270218bf45c7d87d7983d295`. We selected storage filings, aggregated them by plant, prime mover and month, applied the reporting criteria and added forecasts. The Australian household simulations derive from Ausgrid's Solar home electricity data ([CC BY 3.0 AU](https://creativecommons.org/licenses/by/3.0/au/)).

The two published efficiencies were read from the EIA page on 23 December 2026 through a page-retrieval tool. A direct download from the analysis workstation was refused, so no archived copy of that page accompanies the study.

The German workbook has two measures. For the German last-test forecasts, divide measured capacity in Ah (column D of `Fig 8 a)-d)`) by nominal capacity in Ah (column B of `Metadata_Systems.xlsx`). For the shared rate applied to vans, use the corresponding kWh values in columns E and D.

Figure 1b uses the public-domain [Natural Earth state boundaries at 1:50 million](https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_admin_1_states_provinces_lakes.geojson). This link follows the current file. The version used had SHA-256 `b92c3f709b691240f6320e5cd7fade78cedfa3b91ecff14cecd3de0616c764b9`.

## Additional field comparisons and screening

| Record | Source and release | Use in this study |
| --- | --- | --- |
| Off-grid batteries | [Aitio and Howey, Oxford University Research Archive (2021)](https://doi.org/10.5287/bodleian:aVR4oDV4N) | Repair outcomes in the Oxford/BBOXX lead-acid battery cohort. |
| Grid batteries | [Crawford and Thompson, PNNL/EPRI v1 (2026)](https://doi.org/10.5281/zenodo.22947521) | Operating windows of six lithium-ion and vanadium-flow systems. |
| Residential hydrogen | [Rodriguez De Lope et al., Novales (2025)](https://doi.org/10.5281/zenodo.15166733), `HY2RES_202404.csv` | Operating intervals in March and April 2024. The simulated hydrogen systems were modelled separately. |
| US utility accounts | [PUDL v2026.11.0](https://doi.org/10.5281/zenodo.24119965), `ferc1_dbf.sqlite.zip` and `ferc1_xbrl.sqlite.zip` | FERC Form 1 screening for charging costs and revenue. Too few projects qualified for a financial forecast. |

## Simulation inputs

- **Electricity prices.** [Origin Energy's residential standing offer](https://www.originenergy.com.au/content/dam/pricing/2026/pricechange/NSW_Resi_Standing_Ausgrid_July_2026.pdf) for the Ausgrid zone took effect on 1 July 2026. The original URL returned HTTP 404 on 16 November 2026. The rates used are recorded in `xcommon.py`. The export price of 4.95 Australian cents per kWh is the midpoint of [IPART's 2026–27 benchmark range](https://www.ipart.nsw.gov.au/documents/fact-sheet/fact-sheet-all-day-solar-feed-tariff-benchmark-tariff-2026-27).
- **Batteries and tanks.** [ITP Renewables, Battery Test Centre Public Report 12](https://storage.googleapis.com/itp-renewables-website/documents/Battlab_Report_12_Final.pdf) supplied projected cycle counts to 60% capacity. The [2003 regulatory impact statement](https://legislation.qld.gov.au/view/pdf/published.ris/sl-2007-0050) reproduces AS 1056.1 water-heater heat-loss limits.
- **Hydrogen.** The [US Department of Energy electrolysis targets](https://www.energy.gov/eere/fuelcells/technical-targets-proton-exchange-membrane-electrolysis) and [Clean Hydrogen Joint Undertaking research agenda (2022)](https://www.clean-hydrogen.europa.eu/system/files/2022-02/Clean%20Hydrogen%20JU%20SRIA%20-%20approved%20by%20GB%20-%20clean%20for%20publication%20%28ID%2013246486%29.pdf) informed the component models. The [US fuel-cell plan, Table 3.4.13](https://www.energy.gov/sites/prod/files/2017/05/f34/fcto_myrdd_fuel_cells.pdf) and [KeePEMalive field tests](https://www.sintef.no/globalassets/project/keepemalive/pdf/d5.2-identification-of-detrimental-conditions.pdf) informed the sensitivity analysis. Both simulated fuel-cell ageing rates were assumptions.

## From source records to forecasts

Use a separate working copy for an independent analysis. The numbered scripts can write many files, and several refuse to overwrite an existing result. The reader workflow in [README.md](README.md) needs none of the following downloads. The original large runs used Linux, Python 3.12, the package versions in [requirements.txt](requirements.txt) and single-threaded numerical libraries per worker. The E11 and E15 simulations also used C++17 shared libraries compiled with GCC and floating-point contraction disabled.

### Monthly comparison

For an independent E21 analysis, set `PROJECT` to an empty external directory. The following Linux commands identify the input and output paths used by the programs. The PUDL archive alone is about 3.5 GB and the expanded database requires additional space. The ACT download uses shards 4–6 of the [source manifest](analysis/field_sources.json). The earlier annual subgroup comparison reads the published E17 target table.

```sh
python hpc/e13_fetch.py "$PROJECT" 24119965 pudl.sqlite.zip
for shard in 4 5 6
do
    python hpc/field_fetch.py analysis/field_sources.json "$PROJECT/data/external" "$shard"
done
mkdir -p "$PROJECT/outputs/field_validation/e17"
cp outputs/e17/targets_e17.csv "$PROJECT/outputs/field_validation/e17/"
python hpc/e21_clean.py "$PROJECT"
```

The new comparison is written to `$PROJECT/outputs/field_validation/e21/`. To repeat E26 afterwards, run `python hpc/e26_kernel.py "$PROJECT"`. It reads the same database and the two E21 plant tables in that folder, refuses tables whose checksums differ from the archived ones, and writes to `$PROJECT/outputs/field_validation/e26/`. The historical files distributed under [outputs/e21](outputs/e21/) use the public ACT labels. Match summaries by technology and history length.

### Simulated dispatch and heating

In a separate copy of the analysis code, the Ausgrid preparation sequence is `src/x00_fetch.py`, `src/x01_ingest.py`, `src/x03_monthly.py` and `src/x11_tank_record.py`. These write inputs under `data/derived/`. E22 uses the ACT files in the external project and the prepared Ausgrid files beside the source code. Its portable Slurm launcher [e22_link.sbatch](hpc/e22_link.sbatch) expects the repository root as the submission directory and the environment variable `PROJECT_ROOT` set to the external project. [E23](hpc/e23_heat.py) reads `data/derived/tank_record.npz` and takes a new JSON path as its second argument.

E24 and E25 are historical analyses with checks against the original, unmodified inputs. They require the original working layout, including identifiers for simulated pairings. Use [reproduce.py](reproduce.py) to regenerate the published comparisons and plots from the released tables. The original working directories, scheduler logs, individual simulated trajectories and lookup tables are excluded.
