# Study protocols

*Physical artificial intelligence across energy storage and the individuality of each asset*

This English digest describes the study designs, the order in which they were developed and the information available at each step. It was prepared after analysis. The dates below refer to the underlying study procedures. See [Original data and model inputs](../SOURCES.md) for the releases and the Supplementary Notes for results, failed expectations and amendments.

| Analysis | Question | Design and timing | Supplementary Note |
| --- | --- | --- | --- |
| E21 | Whose records best predict intake given delivery? | Retrospective monthly comparison, 21 December 2026, after E13 and E16–E20 | 1 |
| E22 | How much do estimated battery losses change a simulated bill? | Retrospective linked simulation, 21 December 2026, after E17, E19 and E20 | 4 |
| E23 | How well does a heater's previous year predict its next one? | Exploratory comparison, 21 December 2026, after E3a and E17–E20 | 1 |
| E24 | How do assets differ, and how do forecast and bill differences relate? | Post hoc descriptions of E21 and E22, 22 December 2026 | 1 and 4 |
| E25 | Which observations and examples underlie the figures? | Post hoc descriptions and a dispatch replay, 22 December 2026 | 1, 2 and 4 |
| E26 | How specific must a starting estimate be, and what does it add to a plant's own record? | Retrospective comparison with five written expectations, 23 December 2026, after E21–E25 | 1 |

All six analyses were post hoc relative to earlier work. For E21–E23 and E26 the comparisons were specified before the respective new scores were calculated. E24 and E25 describe existing forecasts. None of these analyses constitutes a prospective deployment.

The dated protocols in Chinese accompany the code for [E21](../hpc/e21_protocol.md), [E22](../hpc/e22_protocol.md), [E23](../hpc/e23_protocol.md), [E24](../hpc/e24_protocol.md), [E25](../hpc/e25_protocol.md) and [E26](../hpc/e26_protocol.md), including the [dispatch addendum](../hpc/e25_schedule.md). The opening sentences of E24, E25 and E26 were edited for release to remove internal drafting references. The analysis definitions are unchanged.

## E21. Monthly intake conditional on use

The analysis in `e21_clean.py` asks how much electricity a store took in, given its realised delivery and the hours observed. Use is supplied to each predictor. The experiment evaluates conditional prediction and leaves the choice of dispatch to a separate experiment.

### Eligible records

**US plants.** Group EIA-923 records by plant, prime mover and month. For entries with both gross and net generation available, sum gross generation as delivery $D$ and sum gross less net generation as intake $C$. Retain non-negative totals, including zero. Use final data through 2025. On EIA-860, accept reporting codes M (monthly reporting) and AM (monthly quantities reported annually). Exclude A (annual totals allocated across months) and unknown codes throughout, including history, peers and model training.

For battery plants, require the latest technology filing available through that year to contain only LIB among non-empty codes. Identify pumped storage by prime mover PS. Use the latest available operating capacities and use flags through the given year. A month without rated power can enter the site's history. Matching and supplying a new peer fit require positive power. This reconstruction assumes an operator with access to the meter and current equipment information before public release.

Rebuild the US histories and forecasts separately with three changes, one at a time.

1. Accept M only.
2. Use equipment attributes available through the previous year.
3. Exclude plant-years with at least three months of positive intake and delivery in which the range of $D/C$ is below 0.001 times its median. This diagnostic uses the complete year. A nearly constant ratio alone cannot establish how a plant reported.

**Australian home batteries.** Use Sydney calendar months for 100 ACT NextGen batteries. Integrate charge and discharge separately by the trapezoidal rule over intervals contained in the month, with finite endpoints and an elapsed time above zero and at most 450 seconds. Require at least 80% coverage and positive integrated household load. Determine power direction from the sign of the correlation of average battery power with the rate of change in stored energy. By the end of the first accepted month require at least 30 valid intervals with absolute average power above 0.05 kW and an absolute correlation of at least 0.2. Reserve this month for history. For later months use the 99.5th percentile of absolute power through the preceding accepted month as the scale $P$.

### Forecasts

Let $x=D+\Delta S$ and let $h$ be hours observed. Sum changes in measured stored energy over valid home intervals. Set $\Delta S=0$ for US plants because monthly inventory changes are unobserved. Predict all assets for a calendar month before updating any histories, weights or regressions with that month's outcomes. Count earlier eligible records as $n$, and those with both positive intake and positive delivery as $a$. Gaps remain gaps.

| Code | Estimator |
| --- | --- |
| `ratio` | Divide current $x$ by the ratio of summed $x$ to summed $C$ over the latest 12 eligible records or all available if fewer. Bound the ratio to 0.2–1.05. Use 1 for zero summed intake. |
| `own` | On the same history, fit $\widehat C=\alpha x+\beta h$ by least squares with $1\leq\alpha\leq5$ and $\beta\geq0$. Fall back to the ratio with fewer than three records, non-positive summed $x$ or $C$, or a range of $x/h$ at most $10^{-12}$. |
| `kin` | Take the separate medians of $\alpha$ and $\beta/P$ from up to 20 nearest other eligible assets of the same family. Multiply the second median by the target's $P$. |
| `median` and `swap` | Use all eligible same-family peers or the nearest single peer, respectively, with the same power scaling. |
| `other` | Use the component medians of all eligible members of the comparison family. For lithium-ion plants use pumped storage. For pumped storage and ACT homes use lithium-ion plants. The latter comparison could not be made for the 2018 homes because too few plant histories were available. |
| `shrink` | Weight the local and matched predictions using earlier errors within the same family and history band. |
| `attributes` and `global` | Use a ridge regression across the family to correct the matched or local prediction, respectively. |

Peer estimates require at least three eligible peers after excluding the target. Each peer needs a valid two-term fit on its latest window and at least 12 earlier records for a plant or six for a home. Rank peers by Euclidean distance, breaking ties by identifier in string order. Coordinates are half the natural logarithm of power, log duration in hours with a 0.1-hour floor, the first year of operating capacity minus 2020 divided by five, and indicators for frequency regulation, AC coupling, DC coupling, renewable firming and arbitrage. Missing or inapplicable coordinates take zero.

For the weighted average use separate bands of 1, 2, 3–5, 6–11 and at least 12 earlier records. With fewer than 30 earlier paired site-months in a band, put weight $n/(n+2)$ on the local prediction. Subsequently minimise cumulative absolute error over weights from 0 to 1 in steps of 0.05, favouring the smaller weight on ties.

For the regressions write $q=Ph$ and $u=x/q$. Regress the residual divided by $q$ on an intercept, annual sine and cosine, matching coordinates, their products with $u$ including the intercept, $u^2$ and the matched prediction divided by $q$. The local correction adds the local and ratio predictions divided by $q$, historical summed $x$ divided by current power times historical hours, $a/n$, $\min(n,12)/12$, the local minus matched prediction divided by $q$, and the products of these extra features with $u$. Weight observations by $q$. Penalise each non-constant coefficient with 0.01 times the weighted sum of squared deviations of its feature from its mean, flooring that sum at $10^{-8}$ times total weight. Train on earlier months with both predictions available, including the target's own past. Use the starting prediction until 30 observations are available. Bound predicted intake below at zero.

### Comparisons and uncertainty

Compare predictors on the same site-months. The main comparison requires at least 12 earlier records for plants or six for homes. Also report the subset with an identifiable local fit, the subset with a trained regression and the subset with eligible peers from the comparison family. The first observation can support a peer estimate when a power scale is available.

Separate results by $n$ and by $a$. To vary only history length, hold target months and peer predictions fixed and give the ratio estimator 1, 2, 3, 6 or 12 earlier records, up to six for homes. Repeat with positive intake and delivery required in the history, retaining targets with enough history for the longest window. A separate fixed cohort consists of plants with comparisons available from the second through the 36th eligible record. That cohort requires retrospective selection. A crossing of the error curves does not establish a universal minimum history.

Compute aggregate error as

$$
100\,\frac{\sum_i |\widehat C_i-C_i|}{\sum_i C_i}.
$$

Series with zero summed intake still contribute to the aggregate numerator. For per-series percentages and wins, require positive summed intake. Also express error relative to summed $C-x$ when positive. Inventory changes and other unobserved flows can affect this quantity. For paired contrasts subtract the reference error, usually the local error, or the matched error for fixed windows. A negative difference favours the alternative.

Resample whole series with replacement 2,000 times using seed 20261221. Recompute ratios of sums, paired differences and equally weighted differences among defined series. Omit draws with zero relevant denominator. Report 95% percentile intervals conditional on the stored forecasts. These intervals omit model selection, retraining and common calendar shocks.

For lithium-ion plants with at least 12 earlier records, assess separately whether the matched minus local interval lies above zero and whether the local estimate wins at a majority of plants. For the weighted average and joint regression, an alternative minus local lower interval limit above −0.3 percentage points rules out an improvement of that size under this analysis. The benchmark came from E20. Failure to meet it leaves the question open.

The separate check on 62 annual E13 targets grouped the existing annual comparisons by reporting history through the forecast origin. Groups were entirely M or AM, entirely A, and mixed or unknown. This check retained the original annual predictions.

## E22. From battery forecasts to simulated bills

Use `e22_link.py` to distinguish the effect of the loss estimate on predicted intake from its effect on a planner. The protocol allowed those effects to have different signs.

1. **Split the ACT record.** Use the modal first eligible month across batteries, choosing the earliest on ties. Take six calendar months for calibration and the next six for evaluation. Require at least four eligible months and a full-rank fit in each period. Use only eligible calibration intervals to infer power direction under the thresholds above. Keep fitted values on the parameter bounds.
2. **Freeze three estimates.** Compare the local calibration fit, the component medians from at least three other identifiable calibration fits and their arithmetic midpoint. A peer need only qualify in calibration. Use $\beta$ in kW throughout. Estimate evaluation-period intake given measured delivery, inventory change and hours.
3. **Define simulated equipment.** A separate fit to the later period for the same battery supplies the simulated parameters, with one-way efficiency $\alpha^{-1/2}$ and continuous power draw $\beta$. This fit uses the observations on which prediction errors are measured. Its coefficients are estimates. The fourth planner knows these assigned coefficients and still forecasts future demand.
4. **Assign homes.** Shuffle eligible batteries in filename order with seed 20261221 and pair without replacement with 81 Ausgrid homes ordered by identifier. These homes and batteries came from separate studies. Use the same pairs for the primary forecast and bill comparisons. Also report forecast results for all eligible batteries.
5. **Run the planner.** Couple a 7 kWh, 3.5 kW battery and a hot-water tank behind one meter. Start a 14-day period on the tenth of July, October, January and April. Reset to an empty battery and full tank each time. Each hour solve a 24-hour linear programme with known current net demand and tank outflow and the preceding day's corresponding values for the next 23 hours. Apply only the first hour subject to the simulated limits. Credit changes in inventory at the off-peak rate, accounting for battery discharge efficiency. Include fixed charges over 56 days.
6. **Compare pairs.** Subtract the peer result from the local result for aggregate intake error in percentage points and mean bill in Australian dollars. Also compare monthly absolute errors in kWh, wins, joint changes, the midpoint and the reference with assigned parameters. Compute 95% percentile intervals from 2,000 paired household resamples, recalculating the aggregate ratio within each draw.

The reference with assigned coefficients provides a comparison for parameter knowledge. It has no advance knowledge of future demand. The simulation uses inferred hot-water draws and a shared daily profile. Its intervals condition on these pairs, fitted parameters and replayed periods. The bills describe the simulated equipment and controls.

## E23. Standing loss across metering years

In `e23_heat.py` retain the 81 homes classified as steady heater users using the full Ausgrid record. Earlier work had examined eligibility and repeatability. Identification of low-use spells also depends on the entire record. General consumption below half a home's median for at least three days identifies possible absences. Use interior noon-to-noon periods with the heater on. Residual hot-water demand can inflate the estimate.

Estimate each year's standing loss by median heating energy over eligible nights, in kWh per day, without a seasonal correction. Require five nights in each of two adjacent years. Compare the preceding year's local value, the preceding median of at least three other eligible homes and the equal average of those two estimates. Peer eligibility uses only the earlier year's night count within this cohort. Repeat with two nights per year and, separately, all ordered earlier–later year pairs at five nights.

The expectations were that the local estimate would reduce absolute error relative to peers and that averaging would provide no further gain. Average errors within homes before comparing homes. Report means, medians, wins and paired differences with 95% percentile intervals from 2,000 resamples of homes, seed 20261221.

## E24. Describing site differences and paired outcomes

These descriptions in `e24_reread.py` followed inspection of the results. They reuse the forecasts in E21 and the household pairs in E22. The resampling seed was 20261222.

- **Spread and persistence.** Use all eligible positive-intake months, at least 12 per plant or six per home. Compare the interquartile range of site medians of $x/C$ with the median within-site interquartile range. Compute Spearman rank correlation across sites between medians in the two chronological halves, assigning an odd extra month to the later half. Resample sites 2,000 times for 95% intervals.
- **Variance.** Include sites with at least two positive-intake months. Give sites equal weight and months equal weight within sites. Decompose variation between and within sites, and between technologies for the combined US plants. Compare unbounded ratios with values clipped to 0–1.2 and 0.2–1.05. Retain all contributing months.
- **History.** Use matched peers as the reference for local and weighted estimates within history bands. Report the fraction of lithium-ion plants with smaller local error and repeat within the fixed cohort. For one or two earlier records, rank sites by the reduction in summed absolute error from weighting instead of using the local estimate alone. Count how many sites contribute half the overall net reduction.
- **Dispatch.** Call a local coefficient nearer when its absolute distance from the assigned value is strictly smaller than the peer estimate's distance. Among pairs with smaller local prediction errors, group by whether both, only $\alpha$, only $\beta$ or neither coefficient was nearer. Count bill increases and decreases and resample pairs within groups for the mean change. Express mean savings as a percentage of the mean peer bill. This grouping was devised after the bills were known.

## E25. Figure definitions and example selection

`e25_figures.py` assembled descriptive tables and `x56_figures.py` drew six of the main figures and Supplementary Figure 1. Figure 5 was added with E26, so the capacity and dispatch figures are now Figures 6 and 7. The examples illustrate stored comparisons. Most descriptive values had already been inspected when the rules were documented. The direction of the German capacity errors had yet to be examined.

| Figure | Selection or transformation |
| --- | --- |
| 1. Records | Plot US plants with coordinates in the contiguous 48 states and account separately for those outside the map or missing coordinates. Use observed coverage dates and counts. |
| 2. Individual differences | Use the E24 ratios. Count values outside the displayed 40–110% range. Among ACT homes sharing the most frequent combination of rated energy and peak power, select the two with 12 positive-intake months nearest the lower and upper quartiles of the group medians. The fitted lines describe daily loss versus daily delivery adjusted for inventory. Shared ratings alone cannot identify a common model. |
| 3. Forecast sources | Calculate error within each positive-intake series using the E21 later-history comparison. Count sites above 20%, 50% and 100% local error and their shares of intake. Among lithium-ion plants with at least 36 scored months, minimise the sum of squared log distances from the three source-specific median errors. |
| 4. Record length | Calculate pooled errors at each of 1–35 previous records for all eligible lithium-ion plants and the fixed cohort. Inspect the largest individual contribution to the highest local error after at least 12 records. Keep the observation in the analysis. |
| 6. Capacity and annual efficiency | For ten vans and eleven German systems, compare the mean measured decline with the mean predicted decline and count final values below the shared forecast. Use the existing E13 annual plant errors for the separate efficiency panel. |
| 7. Dispatch | Select the pair nearest the means of three differences, each scaled by its standard deviation. Use the local minus peer changes in monthly absolute error and bill, and the peer minus known-parameter bill. Verify the four replayed bills within A$0.000001 of their stored values. |
| Supplementary 1. Available and used history | Contrast the changing samples by record length with the E21 fixed-target ratio comparison. |

**Dispatch addendum.** The initial three January days showed unusually similar plans. `e25_schedule.py` subsequently exported all four periods for the same pair. Figure 7 uses the fourth and fifth days in both January and October to show periods with and without peak pricing. `schedule_all.csv` contains the complete replay.

## E26. Starting estimates and a plant's own record

`e26_kernel.py` asks two things on the E21 records. Before a plant has a record of its own, how specific must a starting estimate be? Once the record exists, how much does the origin of the start still matter? The comparison followed everything above. A regrouping of the stored E21 forecasts by number of records, including the other technology used alone, had been inspected the same day. No combination of a start with the own record had been scored, apart from the E21 weighted average.

**Records and checks.** Apply the E21 rules. Besides lithium-ion plants and pumped storage, read sodium-based (NAB), nickel-based (NIB), flow (FLB, as filed) and mixed-chemistry battery plants by the dated technology filing, and flywheels by prime mover FW. No compressed-air series files monthly quantities. Home batteries are left out because, in the order of observation, the homes of 2018 had no US source with twelve reported months. Before scoring, verify the checksums of the two E21 plant tables, require the lithium-ion and pumped-storage series to equal the E21 selection, and recalculate `own`, `ratio`, `kin`, `median`, `swap`, `other` and the weighted average row by row. Stop without output if any value differs by more than $10^{-9}$ in relative terms.

**Starting estimates.** Five estimates use no record of the target.

| Code | Estimator |
| --- | --- |
| `pub` | Divide delivery by the fleet-average monthly round-trip efficiency published for 2019, 0.82 for batteries and 0.79 for pumped storage, with no time term. The value appeared in February 2021. It is a reference for earlier months, and the months from March 2021 are also reported separately. |
| `other` | The E21 estimate from the other of the two large technologies. |
| `rest` | Component medians of the eligible sources of all other families pooled, at least three. The mixed-chemistry family may contain lithium-ion equipment. |
| `median`, `kin` | The E21 estimates from all eligible plants of the family and from the 20 matched plants. |

**Adding the own record.** With $n\geq1$ earlier records, combine the E21 local prediction with each start by three rules.

1. *Fixed weight.* Put weight $n/(n+2)$ on the local prediction. This rule uses no past error of the family.
2. *Learned weights.* Apply the E21 weighting rule separately for each start. With the matched plants it is the E21 weighted average.
3. *Shrinkage.* For the sources $S$ of a start, take the medians $(\alpha_0,b_0)$ of $\alpha$ and $b=\beta/P$, the spreads $s_\alpha$ and $s_b$ as 1.4826 times the median absolute deviations across $S$, floored at 0.01 and 0.001, and the noise $\sigma$ as the median over $S$ of the root-mean-square residual $(C-\alpha x-\beta h)/(Ph)$ of each source's own fit, floored at $10^{-4}$. Over the target's latest 12 eligible months minimise

$$
\sum_j\Bigl(\frac{C_j}{Ph_j}-\alpha\frac{x_j}{Ph_j}-b\Bigr)^2+\Bigl(\frac{\sigma}{s_\alpha}\Bigr)^2(\alpha-\alpha_0)^2+\Bigl(\frac{\sigma}{s_b}\Bigr)^2(b-b_0)^2
$$

subject to $1\leq\alpha\leq5$ and $b\geq0$, with $P$ the target's current power, and predict $\alpha x+bPh$. The published efficiency has no sources and takes no shrinkage.

**Scoring.** Use the E21 aggregate error on common site-months, by 0, 1, 2, 1–2, 3–5, 6–11 and at least 12 earlier records, and for the fixed cohort of plants. Resample whole series 2,000 times with seed 20261223. For the small families report counts and pooled errors only.

**Expectations written before scoring.** (1) With one earlier record, pumped storage added by learned weights errs by at most 1.1 percentage points more than the matched plants added the same way, and by at most 0.3 points with three to five records. (2) With at least 12 records, every start added by learned weights lies within 0.05 points of the local prediction. (3) With one earlier record, the published efficiency and the pumped-storage coefficients used alone cannot be told apart. (4) In at least half of the small families with a start of their own kind, lithium-ion coefficients are no less accurate than that start, and at pumped storage a lithium-ion start added by learned weights lies within 0.05 points of the local prediction. (5) Shrinkage and learned weights with the matched plants differ by less than 0.1 points in every band. The protocol also fixed the wording each outcome would permit. Expectations 2 to 4 held, the fourth on a single small family. The first held for one record and failed narrowly for three to five. The fifth failed because shrinkage was more accurate with one and two records. Supplementary Note 1 reports the values and four observations made only after scoring.

`x57_kernel.py` draws Figure 5 from the E26 summary and the E23 water-heater comparison and writes the corresponding numbers and tables. Before writing, it checks every statement of the manuscript that rests on E26 against the summary.

## Earlier experiments and guide to the supplement

The numbering traces how the study developed. Each experiment drew on the information available when its question was posed. Supplementary Note 14 records changes to the early simulation designs and expectations that failed.

| Experiments | Design | Supplementary Notes |
| --- | --- | --- |
| E1–E2 | Describe variation in Australian household records. Compare annual battery decisions under different information sets. E2b introduced causal control and lifetime planning. E2c varied the resolution of the meter record. | 5, 8, 11–15 |
| E3 | E3a estimated standing losses from low-use periods. E3b evaluated simulated tank decisions. E3c evaluated modelled hydrogen storage with assumed ageing. | 8, 10–15 |
| E4–E6 | Compare six directed transfers of an age trend between battery and hydrogen scenarios, vary the size of the borrowed trend, and reduce the number of target homes available for training. Use the tank as a comparison with persistent site-specific losses. | 5, 11, 14–16 |
| E7–E8 | Examine six changes to the base scenario, further changes in ageing, repeated draws of small training fleets and a 100-scenario sensitivity analysis. Scenarios reuse homes. | 17–18 |
| E9–E10 | Re-evaluate decisions under a single import rate and with net-metered household bills. A later sensitivity removed expected losses of an as-new pack before learning. | 19–20 |
| E11 | Compare replacement with a specification-based rule under identical prices and histories. Preserve the first three decision years as the early endpoint. Examine independent ACT, German and Novales records. | 2, 5–6, 10–11 |
| E12 | Use an earlier Oxford cohort to predict repairs within 120 days from day 420. In a separate comparison use German capacity rates to forecast Danish vans. | 2, 8, 11 |
| E13 | Forecast annual efficiency of lithium-ion plants from the second usable year to the last. Compare holding, local extrapolation, an older lithium-ion cohort and pumped storage. Assess retirement separately. | 1, 3, 8 |
| E14 | Screen FERC filings for a financial forecast. Coverage fell below the required 15 projects and three reporting entities. A separate comparison used partial operating cycles at six grid systems. | 8–9, 11 |
| E15 | Vary refunds of remaining in-horizon instalments at 0%, 50% and 100% and recompute purchases under each contract. This followed inspection of the original contract results. | 5, 7, 11 |
| E16–E18 | After E13 and E14, describe losses against intake and elapsed time, test conditional intake forecasts, then examine peer matching and recent history. The original US sample included allocated monthly quantities. E21 addresses that limitation. | 1 |
| E19 | Simulate three years of battery and water-heater operation behind one or two meters. Compare separate and joint planners, a larger battery and a post hoc alternative terminal value. | 4 |
| E20 | Combine an asset's prediction with its peers' prediction by two weighting rules after observing E17 and E18. This earlier sample also included allocated months. | 1 |

### Reading the small capacity comparisons

The planned first-two-years comparison for German batteries lacked eligible targets with a contemporaneous source. After inspecting an example date and before scoring errors, E11 added the final-test comparison. Require at least three distinct test days and anchor forecasts at the penultimate test. Compare persistence, the site's earlier slope and the mean of the other systems' slopes. Each source needs at least two test days strictly before the forecast date. Express capacity in Ah relative to nominal Ah.

For E12, the published fleet trend was known at design time and the individual outcomes were visible when the Danish predictions were generated. Only the first two test columns supplied target history. Anchor all predictions at June 2019 and compare them with May 2021. The ten vans belonged to a single operator. Convert reported measured percentages to kWh using 23.0 kWh of usable energy. For the source rate, fit fractional energy slopes to German systems with at least two distinct test dates before June 2019, weight devices equally and scale by the vans' 24 kWh nameplate capacity. The German data appeared publicly later. This historical comparison assumes access to those earlier measurements.
