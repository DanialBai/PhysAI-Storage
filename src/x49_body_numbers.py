"""Write what the manuscript prints of the port records (E16), the body model (E17) and the bill scale.

    conda run --no-capture-output -n fleet python src/x49_body_numbers.py

Reads outputs/e16/probe.json, outputs/e17/results.json, outputs/e18/results.json and outputs/e20/results.json (brought back
from the cluster and checked against the checksums in analysis/WORLD_SPEC.md sections 21.1, 22.6, 23.5 and 25.7),
data/runs/x48_bill_scale/summary.json, data/runs/x50_two_bodies/summary.json (E19), and the two capacity tests
(outputs/e11/field/de_figgener/last_test_summary.json, outputs/e12/vehicles.json). Writes outputs/e17/body_numbers.tex
(macros for main.tex and supplement.tex), outputs/e17/table_families.tex, outputs/e17/table_curve.tex,
outputs/e20/table_pool.tex and the figures outputs/e17/fig_body.pdf and outputs/e20/fig_pool.pdf. No number of E16 to E20
or of the bill scale is typed in the manuscript.
Protocols and results: analysis/WORLD_SPEC.md sections 21 to 25.
"""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import xplot

ROOT = Path(__file__).resolve().parents[1]
E16, E17 = ROOT / "outputs" / "e16", ROOT / "outputs" / "e17"
E18, E20 = ROOT / "outputs" / "e18", ROOT / "outputs" / "e20"
E19, TWO = ROOT / "outputs" / "e19", ROOT / "data" / "runs" / "x50_two_bodies" / "summary.json"
GERMAN = ROOT / "outputs" / "e11" / "field" / "de_figgener" / "last_test_summary.json"
VANS = ROOT / "outputs" / "e12" / "vehicles.json"
SHA = {E16 / "probe.json": "a4dcff00", E17 / "results.json": "d8caa7c0", E18 / "results.json": "17aa223a", TWO: "d5634c45",
       TWO.parents[1] / "x50_two_bodies_135" / "summary.json": "e0f7d543",
       TWO.parents[1] / "x50_two_bodies_feedin" / "summary.json": "3dd0e891",
       E20 / "results.json": "af10bcea", GERMAN: "9465995d", VANS: "9e9b6cc3", E17 / "series_e17.csv": "4dd747222e0677d3d7f5861ff146d9c201693aac7856004dd447d763f7aca18c"}
RATIO_AXIS, ERROR_AXIS = (0.2, 1.2), (0.1, 300.0)
LITHIUM, HOME, PUMPED = "lithium-ion plant", "home lithium-ion (ACT)", "pumped storage"
POOL, POOL_ALL = f"{LITHIUM} | most similar 20", f"{LITHIUM} | all others"
POOL_BINS = (("0", "0"), ("1-2", "1--2"), ("3-5", "3--5"), ("6-11", "6--11"), ("12-23", "12--23"), ("24-47", "24--47"),
             ("48+", "48 or more"))
ROWS = ((LITHIUM, "Lithium-ion plants"), (HOME, "Home lithium-ion batteries"), (PUMPED, "Pumped storage"),
        ("mixed-chemistry plant", "Mixed-chemistry battery plants"), ("flow-battery plant", "Flow-battery plants, as filed"),
        ("sodium-based plant", "Sodium-based battery plants"), ("nickel-based plant", "Nickel-based battery plants"),
        ("flywheel plant", "Flywheel plants"), ("compressed-air plant", "Compressed-air plant"))
OWN, KIN, OTHER, FLOOR = xplot.BLUE, xplot.COLOUR["household_consumption"], xplot.ORANGE, xplot.MUTED


def load(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if not digest.startswith(SHA[path]):
        raise ValueError(f"{path} is not the file on record ({digest[:8]})")
    return json.loads(path.read_text(encoding="utf-8"))


def spread(res):
    """What Fig. 1 shows of the per-series table of E17: port ratios by family, and for lithium-ion plants the error
    of the fleet's model against that of the plant's own latest ratio on the months for which both exist."""
    path = E17 / "series_e17.csv"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if not digest.startswith(SHA[path]):
        raise ValueError(f"{path} is not the file on record ({digest[:8]})")
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    b = res["test_b"]
    families = [(key, label) for key, label in ROWS if b[key]["predictors"]["own"]["series"] >= 7]
    ratios = {}
    for key, _ in families:
        r = sorted(float(x["delivered"]) / float(x["taken"]) for x in rows if x["family"] == key and float(x["taken"]) > 0)
        if len(r) != b[key]["port_ratio"]["n"]:
            raise ValueError(f"{key}: {len(r)} series in the table, {b[key]['port_ratio']['n']} in the summary")
        ratios[key] = r
    li = [x for x in rows if x["family"] == LITHIUM and x["wape_kin"] and x["diff_kin_hold"]]
    fleet = [100 * float(x["wape_kin"]) for x in li]
    own = [100 * (float(x["wape_kin"]) - float(x["diff_kin_hold"])) for x in li]
    pair = b[LITHIUM]["pairs"]["kin_minus_hold"]
    worse = sum(f > o for f, o in zip(fleet, own))
    if len(li) != pair["n"] or worse != pair["second_better"]:
        raise ValueError("the per-series table and the summary disagree on the paired comparison of fleet and own record")
    return dict(families=families, ratios=ratios, fleet=fleet, own=own, worse=worse, better=sum(f < o for f, o in zip(fleet, own)))


def spread_macros(sp):
    lo, hi = RATIO_AXIS
    beyond = sum(r < lo or r > hi for rs in sp["ratios"].values() for r in rs)
    elo, ehi = ERROR_AXIS
    edge = sum(not (elo <= f <= ehi and elo <= o <= ehi) for f, o in zip(sp["fleet"], sp["own"]))
    return {"spSeries": sum(len(r) for r in sp["ratios"].values()), "spBeyond": beyond,
            "spPairs": len(sp["fleet"]), "spOwnBetter": sp["worse"], "spFleetBetter": sp["better"], "spEdge": edge}


def signed(x, digits=2):
    return f"{x:+.{digits}f}".replace("-", "$-$").replace("+", "$+$") if x < 0 else f"{x:.{digits}f}"


def minus(x, digits=2):
    return f"$-${abs(x):.{digits}f}" if x < 0 else f"{x:.{digits}f}"


def pool_macros(pool, german):
    """E20 (an asset's own record with its kind's added) and the German capacity tests, as macros."""
    pl, pa = pool["families"][POOL], pool["families"][POOL_ALL]
    ph, pp = pool["families"][f"{HOME} | all others"], pool["families"][f"{PUMPED} | all others"]
    bins = {b["past_months"]: b for b in pl["bins"]}
    late, lp = pl["segments"]["late"]["on_common_months"], pl["pairs"]["late"]
    start = pl["pairs"]["months_1_2"]["p1_minus_own"]
    weights = pl["w_chosen_late"]
    k = pl["k_chosen"]["by_calendar_month"]
    v = {
        "poFirstKin": f"{bins['0']['kin_percent']:.1f}", "poFirstSeries": bins["0"]["series"],
        "poFirstKinAll": f"{pa['bins'][0]['kin_percent']:.1f}",
        "poStartSeries": bins["1-2"]["series"], "poStartMonths": f"{bins['1-2']['months']:,}",
        "poKMedian": f"{k['median']:g}", "poKLo": f"{k['q25']:g}", "poKHi": f"{k['q75']:g}",
        "poLateSeries": late["own"]["series"], "poLateMonths": f"{late['own']['months']:,}",
        "poLateOwn": f"{late['own']['pooled_percent']:.2f}", "poLateKin": f"{late['kin']['pooled_percent']:.1f}",
        "poLateBoth": f"{late['p1']['pooled_percent']:.2f}", "poLateAdaptive": f"{late['p2']['pooled_percent']:.2f}",
        "poLatePairSeries": lp["p1_minus_own"]["n"],
        "poStartPairSeries": start["n"], "poStartPairMonths": f"{start['months']:,}",
        "poStartPairBoth": f"{start['pooled_first_percent']:.1f}", "poStartPairOwn": f"{start['pooled_second_percent']:.1f}",
        "poStartBothOwn": minus(start["mean"]), "poStartBothOwnLo": minus(start["lo"]), "poStartBothOwnHi": minus(start["hi"]),
        "poOwnWeightShare": f"{100 * weights['1'] / sum(weights.values()):.0f}",
        "poLowOwn": f"{pl['halves']['low']['own_percent']:.1f}", "poLowAdaptive": f"{pl['halves']['low']['p2_percent']:.1f}",
        "poHighOwn": f"{pl['halves']['high']['own_percent']:.1f}", "poHighAdaptive": f"{pl['halves']['high']['p2_percent']:.1f}",
        "poAllLateKin": f"{pa['segments']['late']['on_common_months']['kin']['pooled_percent']:.1f}",
        "poAllLateBoth": f"{pa['segments']['late']['on_common_months']['p1']['pooled_percent']:.2f}",
        "deSystems": german["fully_paired"], "deHorizon": f"{german['forecast_horizon_days']['median']:.0f}",
        "deHold": f"{german['hold_error_pp']['mean']:.2f}", "deOwn": f"{german['own_error_pp']['mean']:.2f}",
        "deSource": f"{german['donor_error_pp']['mean']:.2f}", "deWinsHold": german["donor_beats_hold"],
        "deWinsOwn": german["donor_beats_own"],
    }
    for name, key in (("Start", "1-2"), ("Early", "3-5"), ("Half", "6-11")):
        v.update({f"po{name}Own": f"{bins[key]['own_percent']:.1f}", f"po{name}Kin": f"{bins[key]['kin_percent']:.1f}",
                  f"po{name}Both": f"{bins[key]['p1_percent']:.1f}", f"po{name}Adaptive": f"{bins[key]['p2_percent']:.1f}"})
    for name, pair in (("Both", "p1_minus_own"), ("Adaptive", "p2_minus_own")):
        d = lp[pair]
        v.update({f"poLate{name}Own": minus(d["mean"]), f"poLate{name}OwnLo": minus(d["lo"]),
                  f"poLate{name}OwnHi": minus(d["hi"]), f"poLate{name}Better": d["first_better"],
                  f"poLate{name}Worse": d["second_better"]})
    for name, fam in (("Home", ph), ("Ps", pp)):
        c, d = fam["segments"]["late"]["on_common_months"], fam["pairs"]["late"]["p1_minus_own"]
        v.update({f"po{name}Own": f"{c['own']['pooled_percent']:.2f}", f"po{name}Kin": f"{c['kin']['pooled_percent']:.1f}",
                  f"po{name}Both": f"{c['p1']['pooled_percent']:.2f}", f"po{name}Months": f"{c['own']['months']:,}",
                  f"po{name}Series": c["own"]["series"], f"po{name}BothOwn": minus(d["mean"]),
                  f"po{name}BothOwnLo": minus(d["lo"]), f"po{name}BothOwnHi": minus(d["hi"])})
    return v


def macros(probe, res, bill, ext, two, big, late, pool, german):
    a, b = res["test_a"], res["test_b"]
    err, pairs = a["error_points"], a["pairs"]
    li, home, ps, mix = b[LITHIUM], b[HOME], b[PUMPED], b["mixed-chemistry plant"]
    curve = {c["past_months"]: c for c in li["curve"]}
    p16 = probe["families"]
    gm, mm = bill["general_meter"], bill["matched_minus_specification"]
    v = {
        # test A: the 62 plants of the earlier field test
        "bdTargets": a["targets"],
        "bdHold": f"{err['hold']['mean']:.1f}", "bdHoldMedian": f"{err['hold']['median']:.1f}",
        "bdOwn": f"{err['own']['mean']:.1f}", "bdOwnMedian": f"{err['own']['median']:.1f}",
        "bdKin": f"{err['kin']['mean']:.1f}", "bdOther": f"{err['other']['mean']:.1f}",
        "bdRatio": f"{err['ratio']['mean']:.1f}",
        "bdFloor": f"{err['hind']['mean']:.1f}", "bdFloorMedian": f"{err['hind']['median']:.1f}",
        "bdOwnHold": minus(pairs["own_minus_hold"]["mean"]), "bdOwnHoldLo": minus(pairs["own_minus_hold"]["lo"]),
        "bdOwnHoldHi": minus(pairs["own_minus_hold"]["hi"]), "bdOwnBetter": pairs["own_minus_hold"]["first_better"],
        "bdKinHold": minus(pairs["kin_minus_hold"]["mean"]), "bdKinHoldLo": minus(pairs["kin_minus_hold"]["lo"]),
        "bdKinHoldHi": minus(pairs["kin_minus_hold"]["hi"]),
        "bdOtherHold": minus(pairs["other_minus_hold"]["mean"]), "bdOtherHoldLo": minus(pairs["other_minus_hold"]["lo"]),
        "bdOtherHoldHi": minus(pairs["other_minus_hold"]["hi"]),
        "bdOwnKin": minus(pairs["own_minus_kin"]["mean"]), "bdOwnKinLo": minus(pairs["own_minus_kin"]["lo"]),
        "bdOwnKinHi": minus(pairs["own_minus_kin"]["hi"]),
        # test B: lithium-ion plants
        "bdLiSeries": li["pairs"]["own_minus_hold"]["n"], "bdLiMonths": f"{li['pairs']['own_minus_hold']['months']:,}",
        "bdLiHold": f"{li['pairs']['own_minus_hold']['pooled_second_percent']:.1f}",
        "bdLiOwn": f"{li['pairs']['own_minus_hold']['pooled_first_percent']:.1f}",
        "bdLiKin": f"{li['predictors']['kin']['pooled_percent']:.1f}",
        "bdLiOther": f"{li['predictors']['other']['pooled_percent']:.1f}",
        "bdLiFloor": f"{li['predictors']['hind']['pooled_percent']:.1f}",
        "bdLiOwnHold": minus(li["pairs"]["own_minus_hold"]["mean"]),
        "bdLiOwnHoldLo": minus(li["pairs"]["own_minus_hold"]["lo"]),
        "bdLiOwnHoldHi": minus(li["pairs"]["own_minus_hold"]["hi"]),
        "bdLiOwnBetter": li["pairs"]["own_minus_hold"]["first_better"],
        "bdLiKinSeries": li["pairs"]["kin_minus_hold"]["n"], "bdLiKinWorse": li["pairs"]["kin_minus_hold"]["second_better"],
        "bdLiEarlyOwn": f"{curve['3-5']['own_percent']:.1f}", "bdLiEarlyKin": f"{curve['3-5']['kin_percent']:.1f}",
        "bdLiEarlyHold": f"{curve['3-5']['hold_percent']:.1f}", "bdLiEarlyMonths": f"{curve['3-5']['months']:,}",
        "bdLiEarlySeries": curve["3-5"]["series"],
        "bdLiRatio": f"{li['port_ratio']['median']:.2f}", "bdLiRatioLo": f"{li['port_ratio']['q25']:.2f}",
        "bdLiRatioHi": f"{li['port_ratio']['q75']:.2f}", "bdLiRatioSeries": li["port_ratio"]["n"],
        "bdLiYearSeries": int(li["year_2025"]["series"]),
        "bdLiTaken": f"{li['year_2025']['taken'] / 1e6:.1f}", "bdLiDelivered": f"{li['year_2025']['delivered'] / 1e6:.1f}",
        "bdLiLoss": f"{(li['year_2025']['taken'] - li['year_2025']['delivered']) / 1e6:.1f}",
        # test B: home batteries
        "bdHomeSeries": home["pairs"]["own_minus_hold"]["n"], "bdHomeMonths": home["pairs"]["own_minus_hold"]["months"],
        "bdHomeHold": f"{home['pairs']['own_minus_hold']['pooled_second_percent']:.1f}",
        "bdHomeOwn": f"{home['pairs']['own_minus_hold']['pooled_first_percent']:.1f}",
        "bdHomeKin": f"{home['predictors']['kin']['pooled_percent']:.1f}",
        "bdHomeOther": f"{home['predictors']['other']['pooled_percent']:.1f}",
        "bdHomeFloor": f"{home['predictors']['hind']['pooled_percent']:.1f}",
        "bdHomeOwnHold": minus(home["pairs"]["own_minus_hold"]["mean"]),
        "bdHomeOwnHoldLo": minus(home["pairs"]["own_minus_hold"]["lo"]),
        "bdHomeOwnHoldHi": minus(home["pairs"]["own_minus_hold"]["hi"]),
        "bdHomeRatio": f"{home['port_ratio']['median']:.2f}", "bdHomeRatioLo": f"{home['port_ratio']['q25']:.2f}",
        "bdHomeRatioHi": f"{home['port_ratio']['q75']:.2f}",
        # test B: pumped storage and the family in which the body model failed
        "bdPsSeries": ps["pairs"]["own_minus_hold"]["n"],
        "bdPsHold": f"{ps['predictors']['hold']['pooled_percent']:.1f}",
        "bdPsOwn": f"{ps['predictors']['own']['pooled_percent']:.1f}",
        "bdPsKin": f"{ps['predictors']['kin']['pooled_percent']:.1f}",
        "bdPsOther": f"{ps['predictors']['other']['pooled_percent']:.1f}",
        "bdPsRatio": f"{ps['port_ratio']['median']:.2f}",
        "bdPsOwnHold": minus(ps["pairs"]["own_minus_hold"]["mean"], 1),
        "bdPsOwnHoldLo": minus(ps["pairs"]["own_minus_hold"]["lo"], 1),
        "bdPsOwnHoldHi": minus(ps["pairs"]["own_minus_hold"]["hi"], 1),
        "bdMixSeries": mix["predictors"]["own"]["series"],
        "bdMixOwn": f"{mix['predictors']['own']['pooled_percent']:.0f}",
        "bdMixHold": f"{mix['predictors']['hold']['pooled_percent']:.0f}",
        "bdMixOwnMedian": f"{mix['predictors']['own']['wape_percent']['median']:.1f}",
        "bdMixHoldMedian": f"{mix['predictors']['hold']['wape_percent']['median']:.1f}",
        # E16: the two-term description fitted to every month of a series
        "ptLiSeries": p16["BA:LIB"]["series"], "ptLiMonths": f"{p16['BA:LIB']['months']:,}",
        "ptLiConversion": f"{100 * p16['BA:LIB']['a']['median']:.0f}",
        "ptLiConversionLo": f"{100 * p16['BA:LIB']['a']['q25']:.0f}",
        "ptLiConversionHi": f"{100 * p16['BA:LIB']['a']['q75']:.0f}",
        "ptLiIdlePooled": f"{100 * p16['BA:LIB']['idle_share_pooled']:.0f}",
        "ptLiIdleUpper": f"{100 * p16['BA:LIB']['idle_share']['q75']:.0f}",
        "ptLiIdleMedian": f"{100 * p16['BA:LIB']['idle_share']['median']:.0f}",
        "ptPsSeries": p16["PS"]["series"], "ptPsOutOfRange": p16["PS"]["out_of_range"],
        "ptHomeConversion": f"{100 * p16['home battery (ACT)']['a']['median']:.0f}",
        "ptPsConversion": f"{100 * p16['PS']['a']['median']:.0f}",
        "ptLiFit": f"{p16['BA:LIB']['r2']['median']:.2f}",
        "ptHomeIdleMedian": f"{100 * p16['home battery (ACT)']['idle_share']['median']:.0f}",
        "ptHomeIdlePooled": f"{100 * p16['home battery (ACT)']['idle_share_pooled']:.0f}",
        "ptHomeOutOfRange": p16["home battery (ACT)"]["out_of_range"],
        "ptHomeIdleWatts": f"{p16['home battery (ACT)']['b_watts']['median']:.0f}",
        # the scale of the simulated replacement decision
        "bsBill": f"{gm['specification_bill']:,.0f}", "bsNoBattery": f"{gm['no_battery_bill']:,.0f}",
        "bsSavings": f"{gm['specification_operating_savings']:,.0f}",
        "bsMatched": f"{mm['net_gain']:.2f}", "bsMatchedPercent": f"{mm['net_percent_of_spec_bill']:.2f}",
        "bsForesight": f"{bill['perfect_foresight_minus_specification']:.2f}",
        "bsForesightPercent": f"{100 * bill['perfect_foresight_minus_specification'] / gm['specification_bill']:.2f}",
        "bsSteep": f"{-bill['steep_minus_specification']['net']:.2f}",
        "bsSteepPercent": f"{-bill['steep_minus_specification']['net_percent_of_spec_bill']:.2f}",
    }
    # E18: the stratified fleet model and the own model that forgets (post hoc to E17)
    fm, fo = ext["fleet_models"], ext["forgetting"]
    fp, li18, mix18 = fm["pairs"], fo[LITHIUM], fo["mixed-chemistry plant"]
    c18 = {c["past_months"]: c for c in fm["curve"]}
    v.update({
        "exKzero": f"{fp['k2_minus_k0']['pooled_second_percent']:.1f}",
        "exKone": f"{fp['k1_minus_k0']['pooled_first_percent']:.1f}",
        "exKtwo": f"{fp['k2_minus_k0']['pooled_first_percent']:.1f}",
        "exKtwoHold": minus(fp["k2_minus_hold"]["mean"]), "exKtwoHoldLo": minus(fp["k2_minus_hold"]["lo"]),
        "exKtwoHoldHi": minus(fp["k2_minus_hold"]["hi"]), "exKtwoWorse": fp["k2_minus_hold"]["second_better"],
        "exKtwoSeries": fp["k2_minus_hold"]["n"],
        "exOwnKtwo": minus(fp["own_minus_k2"]["mean"]), "exOwnKtwoLo": minus(fp["own_minus_k2"]["lo"]),
        "exOwnKtwoHi": minus(fp["own_minus_k2"]["hi"]),
        "exEarlyKtwo": f"{c18['3-5']['k2_percent']:.1f}",
        "exLiTwelve": f"{li18['pairs']['o12_minus_own']['pooled_first_percent']:.1f}",
        "exLiTwelveOwn": minus(li18["pairs"]["o12_minus_own"]["mean"]),
        "exLiTwelveOwnLo": minus(li18["pairs"]["o12_minus_own"]["lo"]),
        "exLiTwelveOwnHi": minus(li18["pairs"]["o12_minus_own"]["hi"]),
        "exLiTwelveHold": minus(li18["pairs"]["o12_minus_hold"]["mean"]),
        "exLiTwelveHoldLo": minus(li18["pairs"]["o12_minus_hold"]["lo"]),
        "exLiTwelveHoldHi": minus(li18["pairs"]["o12_minus_hold"]["hi"]),
        "exMixTwelve": f"{mix18['predictors']['o12']['pooled_percent']:.0f}",
        "exMixChanged": mix18["body_changes"]["series_with_change"],
        "exLiChanged": li18["body_changes"]["series_with_change"],
        "exLiBefore": f"{li18['body_changes']['own_before_first_change_percent']:.1f}",
        "exLiAfter": f"{li18['body_changes']['own_after_first_change_percent']:.1f}",
        "exChanged": ext["counts"]["plant_series_with_change"],
    })
    # E19: one agent, two bodies behind one meter (simulated)
    tb, tc = two["bills"], {k.split(":")[0]: x for k, x in two["contrasts"].items()}
    v.update({
        "tbHomes": two["homes"], "tbHomeYears": two["home_years"],
        "tbBillS": f"{tb['S']['mean']:,.0f}", "tbBillB": f"{tb['B']['mean']:,.0f}", "tbBillJ": f"{tb['Jown']['mean']:,.0f}",
        "tbBillD": f"{tb['D']['mean']:,.0f}",
        "tbStake": f"{tc['stake']['mean']:.0f}", "tbStakeLo": f"{tc['stake']['lo']:.0f}", "tbStakeHi": f"{tc['stake']['hi']:.0f}",
        "tbStakePercent": f"{tc['stake']['percent_of_bill_S']:.1f}", "tbStakeHomes": tc["stake"]["positive"],
        "tbShare": f"{tc['second_body_alone']['mean']:.0f}", "tbSharePercent": f"{tc['second_body_alone']['percent_of_bill_S']:.1f}",
        "tbForesight": f"{tc['foresight']['mean']:.0f}", "tbForesightPercent": f"{tc['foresight']['percent_of_bill_S']:.1f}",
        "tbKin": f"{tc['kin_for_both']['mean']:.1f}", "tbKinLo": f"{tc['kin_for_both']['lo']:.1f}",
        "tbKinHi": f"{tc['kin_for_both']['hi']:.1f}", "tbKinPercent": f"{tc['kin_for_both']['percent_of_bill_S']:.1f}",
        "tbKinHomes": tc["kin_for_both"]["positive"],
        "tbKinBattery": f"{tc['kin_for_battery']['mean']:.1f}", "tbKinBatteryLo": f"{tc['kin_for_battery']['lo']:.1f}",
        "tbKinBatteryHi": f"{tc['kin_for_battery']['hi']:.1f}",
        "tbKinBatteryPercent": f"{tc['kin_for_battery']['percent_of_bill_S']:.1f}",
        "tbTwoAgents": f"{-tc['coordination']['mean']:.1f}", "tbTwoAgentsLo": f"{-tc['coordination']['hi']:.1f}",
        "tbTwoAgentsHi": f"{-tc['coordination']['lo']:.1f}", "tbJointBetterHomes": tc["coordination"]["positive"],
        "tbMeasuredHomes": two["kin_for_both_by_tank_record"]["measured"]["homes"],
        "tbStakeTimes": f"{tc['stake']['percent_of_bill_S'] / (100 * bill['perfect_foresight_minus_specification'] / gm['specification_bill']):.0f}",
    })
    # E19: the larger pack (a sensitivity of the protocol) and the second single planner (post hoc)
    bc = {k.split(":")[0]: z for k, z in big["contrasts"].items()}
    lc = {k.split(":")[0]: z for k, z in late["contrasts"].items()}
    v.update({
        "tbBigStake": f"{bc['stake']['mean']:.0f}", "tbBigStakePercent": f"{bc['stake']['percent_of_bill_S']:.1f}",
        "tbBigKin": f"{bc['kin_for_both']['mean']:.1f}", "tbBigTwoAgents": f"{-bc['coordination']['mean']:.1f}",
        "tbBigForesight": f"{bc['foresight']['mean']:.0f}",
        "tbLateWorse": f"{lc['against_record']['mean']:.0f}", "tbLateWorseLo": f"{lc['against_record']['lo']:.0f}",
        "tbLateWorseHi": f"{lc['against_record']['hi']:.0f}", "tbLateWorseHomes": lc["against_record"]["positive"],
        "tbLateTwoAgents": f"{-lc['coordination']['mean']:.0f}", "tbLateKin": f"{lc['kin_for_both']['mean']:.1f}",
        "tbLateKinLo": f"{lc['kin_for_both']['lo']:.1f}", "tbLateKinHi": f"{lc['kin_for_both']['hi']:.1f}",
        "tbLateStake": f"{lc['stake']['mean']:.0f}", "tbLateStakePercent": f"{lc['stake']['percent_of_bill_S']:.1f}",
    })
    # after scoring, outside the protocol: the 62 plants by the energy delivered in the outcome year
    with (E17 / "targets_e17.csv").open(newline="", encoding="utf-8") as f:
        targets = list(csv.DictReader(f))
    if len(targets) != a["targets"]:
        raise ValueError("the table of targets and the summary disagree on how many targets there are")
    for name, rows in (("Low", [r for r in targets if float(r["delivered_end"]) < 300]),
                       ("High", [r for r in targets if float(r["delivered_end"]) >= 300])):
        v[f"bd{name}Plants"] = len(rows)
        v[f"bd{name}Hold"] = f"{sum(float(r['err_hold']) for r in rows) / len(rows):.1f}"
        v[f"bd{name}Own"] = f"{sum(float(r['err_own']) for r in rows) / len(rows):.1f}"
    v.update(pool_macros(pool, german))
    return "".join(f"\\newcommand{{\\{k}}}{{{x}}}\n" for k, x in v.items())


def cell(x, digits=1):
    return "--" if x is None else f"{x:.{digits}f}"


def table_families(res):
    lines = []
    for key, label in ROWS:
        f = res["test_b"][key]
        p = f["predictors"]
        lines.append(" & ".join([
            label, str(p["own"]["series"]), f"{p['own']['months']:,}", cell(f["port_ratio"].get("median"), 2),
            cell(p["own"]["pooled_percent"]), cell(p["hold"]["pooled_percent"]), cell(p["kin"]["pooled_percent"]),
            cell(p["other"]["pooled_percent"]), cell(p["hind"]["pooled_percent"])]) + r"\\")
    head = (r"\begin{tabular}{@{}lrrrrrrrr@{}}" "\n" r"\toprule" "\n"
            r" & & & & \multicolumn{2}{c}{own record} & fleet of & other & \\" "\n" r"\cmidrule(lr){5-6}" "\n"
            r"family & series & months & ratio & model & latest ratio & its kind & technology & hindsight\\" "\n"
            r"\midrule" "\n")
    return head + "\n".join(lines) + "\n" + r"\bottomrule" + "\n" + r"\end{tabular}" + "\n"


def table_curve(res):
    lines = []
    for c in res["test_b"][LITHIUM]["curve"]:
        label = c["past_months"].replace("-", "--").replace("48+", "48 or more")
        lines.append(f"{label} & {c['series']} & {c['months']:,} & {c['own_percent']:.1f} & {c['kin_percent']:.1f} & "
                     f"{c['hold_percent']:.1f}" + r"\\")
    head = (r"\begin{tabular}{@{}lrrrrr@{}}" "\n" r"\toprule" "\n"
            r"earlier months & series & months & own model & fleet of its kind & own latest ratio\\" "\n"
            r"\midrule" "\n")
    return head + "\n".join(lines) + "\n" + r"\bottomrule" + "\n" + r"\end{tabular}" + "\n"


def table_pool(pool):
    """Lithium-ion plants by the length of their own record: own, kind, and the two ways of using both (E20)."""
    bins = {b["past_months"]: b for b in pool["families"][POOL]["bins"]}
    lines = []
    for key, label in POOL_BINS:
        c = bins[key]
        cells = [cell(c.get(f"{k}_percent")) for k in ("own", "kin", "p1", "p2")]
        lines.append(f"{label} & {c['series']} & {c['months']:,} & " + " & ".join(cells) + r"\\")
    head = (r"\begin{tabular}{@{}lrrrrrr@{}}" "\n" r"\toprule" "\n"
            r" & & & & fleet of & \multicolumn{2}{c}{own record and fleet together}\\" "\n" r"\cmidrule(lr){6-7}" "\n"
            r"earlier months & series & months & own record & its kind & by length of record & by the asset's own results\\"
            "\n" r"\midrule" "\n")
    return head + "\n".join(lines) + "\n" + r"\bottomrule" + "\n" + r"\end{tabular}" + "\n"


def figure_spread(sp):
    """How assets of one technology differ: a, the port ratio of every series; b, fleet against own record, plant by plant."""
    import numpy as np

    rng = np.random.default_rng(20261212)
    xplot.style()
    fig = plt.figure(figsize=(7.15, 3.05))
    ax1 = fig.add_axes([.215, .16, .355, .76])
    ax2 = fig.add_axes([.685, .16, .30, .76])
    lo, hi = RATIO_AXIS
    labels = []
    for y, (key, label) in enumerate(sp["families"]):
        r = np.array(sp["ratios"][key])
        inside = (r >= lo) & (r <= hi)
        many = len(r) > 60
        jitter = rng.uniform(-.27, .27, len(r))
        ax1.plot(r[inside], y + jitter[inside], linestyle="none", marker="o", markersize=2.3 if many else 3.4, mfc=OWN,
                 mec="none", alpha=.30 if many else .75, zorder=2)
        ax1.plot(np.clip(r[~inside], lo, hi), y + jitter[~inside], linestyle="none", marker="o", markersize=3.0, mfc="white",
                 mec=OWN, mew=.7, zorder=3, clip_on=False)
        q25, med, q75 = np.quantile(r, [.25, .5, .75])
        ax1.plot([q25, q75], [y + .41, y + .41], color=xplot.INK, lw=1.6, solid_capstyle="butt", zorder=4)
        ax1.plot([med, med], [y + .33, y + .49], color=xplot.INK, lw=1.6, zorder=5)
        labels.append(label.replace(" battery plants", "").replace(" batteries", "").replace(", as filed", " (as filed)")
                      + f"\nn = {len(r)}")
    ax1.set_xlim(lo, hi)
    ax1.set_ylim(len(labels) - .35, -.55)
    ax1.set_yticks(range(len(labels)), labels)
    ax1.set_xticks([.2, .4, .6, .8, 1.0, 1.2])
    ax1.grid(axis="x", color=xplot.GRID, linewidth=.6)
    ax1.grid(axis="y", visible=False)
    ax1.set_xlabel("Energy delivered over energy taken in, whole record")
    xplot.panel(ax1, "a", x=-.56, y=1.02)
    elo, ehi = ERROR_AXIS
    fleet, own = np.array(sp["fleet"]), np.array(sp["own"])
    inside = (fleet >= elo) & (fleet <= ehi) & (own >= elo) & (own <= ehi)
    ax2.plot([elo, ehi], [elo, ehi], color=xplot.INK2, lw=.9, zorder=1)
    ax2.plot(own[inside], fleet[inside], linestyle="none", marker="o", markersize=2.5, mfc=OWN, mec="none", alpha=.35, zorder=2)
    ax2.plot(np.clip(own[~inside], elo, ehi), np.clip(fleet[~inside], elo, ehi), linestyle="none", marker="o", markersize=3.0,
             mfc="white", mec=OWN, mew=.7, zorder=3, clip_on=False)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(elo, ehi)
    ax2.set_ylim(elo, ehi)
    ticks = [.1, 1, 10, 100]
    ax2.set_xticks(ticks, ["0.1", "1", "10", "100"])
    ax2.set_yticks(ticks, ["0.1", "1", "10", "100"])
    ax2.minorticks_off()
    ax2.grid(axis="both", color=xplot.GRID, linewidth=.6)
    ax2.text(.04, .96, f"own record more accurate\n{sp['worse']} series", transform=ax2.transAxes, ha="left", va="top",
             fontsize=7, color=xplot.INK2)
    ax2.text(.97, .04, f"fleet more accurate\n{sp['better']} series", transform=ax2.transAxes, ha="right", va="bottom",
             fontsize=7, color=xplot.INK2)
    ax2.set_xlabel("Mispredicted from the plant's own latest ratio (%)")
    ax2.set_ylabel("Mispredicted from the fleet of its kind (%)")
    xplot.panel(ax2, "b", x=-.27, y=1.02)
    xplot.save(fig, E17, "fig_spread")


def figure_pool(pool, vans, german):
    """An asset's own record, its kind's and both, by the length of the record; and the two capacity tests."""
    xplot.style()
    fig = plt.figure(figsize=(7.15, 2.75))
    ax1 = fig.add_axes([.07, .17, .50, .66])
    ax2 = fig.add_axes([.745, .60, .24, .23])
    ax3 = fig.add_axes([.745, .17, .24, .23])
    bins = {b["past_months"]: b for b in pool["families"][POOL]["bins"]}
    x = list(range(len(POOL_BINS)))
    series = (("kin", "fleet of its kind", dict(marker="^", color=KIN, mfc=KIN, linestyle="-")),
              ("own", "own record", dict(marker="o", color=OWN, mfc=OWN, linestyle="-")),
              ("p1", "own record and fleet together", dict(marker="D", color=OWN, mfc=KIN, mec=OWN, mew=1.1, linestyle="--")))
    for key, size, order in (("p1", 6.6, 2), ("kin", 5.4, 3), ("own", 4.4, 4)):
        style = next(s for k, _, s in series if k == key)
        pts = [(i, bins[k][f"{key}_percent"]) for i, (k, _) in enumerate(POOL_BINS) if f"{key}_percent" in bins[k]]
        ax1.plot([p[0] for p in pts], [p[1] for p in pts], markersize=size, lw=1.4, zorder=order, **style)
    for i, key, name, dx, dy in ((0, "0", "kin", 0, .45), (1, "1-2", "own", 0, .45), (1, "1-2", "kin", -.30, -.45),
                                 (2, "3-5", "kin", .05, .45), (2, "3-5", "own", 0, -1.55)):
        value = bins[key][f"{name}_percent"]
        ax1.text(i + dx, value + dy, f"{value:.1f}", ha="center", va="bottom", fontsize=7, color=xplot.INK2)
    ax1.set_xticks(x, [key.replace("-", "–") for key, _ in POOL_BINS])
    ax1.set_ylim(0, 11.5)
    ax1.set_xlim(-.4, len(x) - .6)
    ax1.set_xlabel("Months of the plant's own record")
    ax1.set_ylabel("Energy taken in that is mispredicted (%)")
    xplot.panel(ax1, "a", x=-.13, y=1.10)
    handles = [Line2D([], [], markersize=5.4, lw=1.4, label=label, **style)
               for _, label, style in (series[1], series[0], series[2])]
    ax1.legend(handles=handles, loc="upper right", frameon=False, handlelength=2.6, borderaxespad=0.1)
    marks = (("Latest value", dict(marker="o", color=OWN, mfc="white", mec=OWN, mew=1.2)),
             ("Own early trend", dict(marker="D", color=OWN, mfc=OWN)),
             ("Its kind's rate", dict(marker="^", color=KIN, mfc=KIN)))
    panels = ((ax2, "b", [vans["errors_kwh"][k]["mean"] for k in ("hold", "own", "german")], 2.3, "kWh",
               f"{vans['paired_vehicles']} Danish vans"),
              (ax3, "c", [german[f"{k}_error_pp"]["mean"] for k in ("hold", "own", "donor")], 10.0, "percentage points",
               f"{german['fully_paired']} German home batteries"))
    for ax, letter, values, limit, unit, title in panels:
        for y, (value, (_, style)) in enumerate(zip(values, marks)):
            ax.plot(value, y, linestyle="none", markersize=5.6, **style)
            ax.text(value + .035 * limit, y, f"{value:.2f}", va="center", ha="left", fontsize=7, color=xplot.INK2)
        ax.set_yticks(range(3), [name for name, _ in marks])
        ax.set_ylim(2.5, -.5)
        ax.set_xlim(0, limit)
        ax.grid(axis="x", color=xplot.GRID, linewidth=.6)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(f"Mean absolute error ({unit})")
        ax.text(0, 1.06, title, transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5, color=xplot.INK2)
        xplot.panel(ax, letter, x=-.62, y=1.04)
    xplot.save(fig, E20, "fig_pool")


def table_two_bodies(two):
    tb, tc = two["bills"], {k.split(":")[0]: x for k, x in two["contrasts"].items()}

    def diff(name, sign=1.0):
        c = tc[name]
        lo, hi = sorted((sign * c["lo"], sign * c["hi"]))
        return f"{minus(sign * c['mean'], 0)} ({minus(lo, 0)} to {minus(hi, 0)})"

    rows = (("two meters", "the battery alone; the heater on controlled load", "S", diff("stake")),
            ("one meter", "two planners, the battery first", "B", diff("coordination")),
            ("one meter", "one planner, from the home's own record", "Jown", "--"),
            ("one meter", "one planner, from its kind's record", "Jkin", diff("kin_for_both")),
            ("one meter", "one planner, its kind's battery losses only", "Jkb", diff("kin_for_battery")),
            ("one meter", "one planner with perfect foresight", "D", diff("foresight", -1.0)))
    head = (r"\begin{tabular}{@{}llrr@{}}" "\n" r"\toprule" "\n"
            r"meters & who plans, and from what & bill (\aud{} a year) & difference from the third row\\" "\n" r"\midrule" "\n")
    body = "\n".join(f"{a} & {b} & {tb[k]['mean']:,.0f} & {d}" + r"\\" for a, b, k, d in rows)
    return head + body + "\n" + r"\bottomrule" + "\n" + r"\end{tabular}" + "\n"


def figure(res):
    a, b = res["test_a"], res["test_b"]
    xplot.style()
    fig = plt.figure(figsize=(7.15, 4.1))
    ax1 = fig.add_axes([.175, .115, .30, .745])
    ax2 = fig.add_axes([.60, .575, .385, .285])
    ax3 = fig.add_axes([.715, .115, .27, .30])
    marks = dict(own=dict(marker="o", color=OWN, mfc=OWN), hold=dict(marker="o", color=OWN, mfc="white", mew=1.2, mec=OWN),
                 kin=dict(marker="^", color=KIN, mfc=KIN), other=dict(marker="s", color=OTHER, mfc=OTHER))
    # a: whose experience, by family; the families with at least seven scored series
    rows = [(k, n) for k, n in ROWS if b[k]["predictors"]["own"]["series"] >= 7]
    for y, (key, label) in enumerate(rows):
        p = b[key]["predictors"]
        ax1.plot([p["hind"]["pooled_percent"]] * 2, [y - .28, y + .28], color=FLOOR, lw=1.2, zorder=2)
        for k in ("other", "kin", "hold", "own"):
            if p[k]["pooled_percent"] is not None:
                ax1.plot(p[k]["pooled_percent"], y, linestyle="none", markersize=5.6, zorder=3, **marks[k])
    ax1.set_xscale("log")
    ax1.set_xlim(1.3, 90)
    ax1.set_xticks([2, 5, 10, 20, 50], ["2", "5", "10", "20", "50"])
    ax1.minorticks_off()
    ax1.set_yticks(range(len(rows)), [n.replace(" battery plants", "").replace(" batteries", "").replace(", as filed", "\n(as filed)")
                                      for _, n in rows])
    ax1.set_ylim(len(rows) - .5, -.5)
    ax1.grid(axis="x", color=xplot.GRID, linewidth=.6)
    ax1.grid(axis="y", visible=False)
    ax1.set_xlabel("Energy taken in that is mispredicted (%)")
    xplot.panel(ax1, "a", x=-.58, y=1.02)
    # b: the learning curve of lithium-ion plants
    curve = b[LITHIUM]["curve"]
    x = range(len(curve))
    for k in ("kin", "hold", "own"):
        ax2.plot(x, [c[f"{k}_percent"] for c in curve], markersize=5.2, lw=1.4,
                 linestyle="--" if k == "hold" else "-", **marks[k])
    ax2.set_xticks(list(x), [c["past_months"].replace("-", "–") for c in curve])
    ax2.set_ylim(0, 10)
    ax2.set_xlabel("Months of the plant's own record")
    ax2.set_ylabel("Energy mispredicted (%)")
    xplot.panel(ax2, "b", x=-.17, y=1.05)
    # c: the 62 plants, error of the efficiency of a later year
    err = a["error_points"]
    order = (("hold", "Latest value", "hold"), ("trend_own", "Own early trend", "own"),
             ("trend_kin", "Earlier cohort's trend", "kin"), ("own", "Own body model", "own"),
             ("kin", "Earlier cohort's body", "kin"), ("other", "Pumped-storage body", "other"))
    for y, (key, label, who) in enumerate(order):
        style = dict(marks[who])
        if key == "trend_own":
            style = dict(marker="D", color=OWN, mfc=OWN)
        ax3.plot(err[key]["mean"], y, linestyle="none", markersize=5.6, **style)
        ax3.text(err[key]["mean"] + 1.0, y, f"{err[key]['mean']:.1f}", va="center", ha="left", fontsize=7, color=xplot.INK2)
    ax3.axvline(err["hind"]["mean"], color=FLOOR, lw=1.2)
    ax3.axhline(2.5, color=xplot.GRID, lw=.8)
    ax3.set_yticks(range(len(order)), [label for _, label, _ in order])
    ax3.set_ylim(len(order) - .5, -.5)
    ax3.set_xlim(0, 27)
    ax3.grid(axis="x", color=xplot.GRID, linewidth=.6)
    ax3.grid(axis="y", visible=False)
    ax3.set_xlabel("Mean absolute error (percentage points)")
    xplot.panel(ax3, "c", x=-.60, y=1.05)
    handles = [Line2D([], [], linestyle="none", markersize=5.6, label="own record, body model", **marks["own"]),
               Line2D([], [], linestyle="none", markersize=5.6, label="own record, latest ratio", **marks["hold"]),
               Line2D([], [], linestyle="none", markersize=5.6, label="fleet of the same kind", **marks["kin"]),
               Line2D([], [], linestyle="none", markersize=5.6, label="another technology", **marks["other"]),
               Line2D([], [], color=FLOOR, lw=1.2, label="fitted in hindsight")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, 1.0), ncol=5, frameon=False, handletextpad=.4,
               columnspacing=1.4)
    xplot.save(fig, E17, "fig_body")


def main():
    probe, res = load(E16 / "probe.json"), load(E17 / "results.json")
    bill = json.loads((ROOT / "data/runs/x48_bill_scale/summary.json").read_text(encoding="utf-8"))
    two = load(TWO)
    big = load(TWO.parents[1] / "x50_two_bodies_135" / "summary.json")
    late = load(TWO.parents[1] / "x50_two_bodies_feedin" / "summary.json")
    pool, german, vans = load(E20 / "results.json"), load(GERMAN), load(VANS)
    sp = spread(res)
    extra = "".join(f"\\newcommand{{\\{k}}}{{{x}}}\n" for k, x in spread_macros(sp).items())
    (E17 / "body_numbers.tex").write_text(macros(probe, res, bill, load(E18 / "results.json"), two, big, late, pool, german)
                                          + extra, encoding="utf-8")
    figure_spread(sp)
    (E20 / "table_pool.tex").write_text(table_pool(pool), encoding="utf-8")
    figure_pool(pool, vans, german)
    E19.mkdir(parents=True, exist_ok=True)
    (E19 / "table_two_bodies.tex").write_text(table_two_bodies(two), encoding="utf-8")
    (E17 / "table_families.tex").write_text(table_families(res), encoding="utf-8")
    (E17 / "table_curve.tex").write_text(table_curve(res), encoding="utf-8")
    figure(res)
    print((E17 / "body_numbers.tex").read_text(encoding="utf-8"))
    print(table_families(res))
    print(table_curve(res))


if __name__ == "__main__":
    main()
