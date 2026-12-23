"""Put the frozen E11 battery contrast on the scale of its own household bills."""
import argparse
import json
from pathlib import Path

import numpy as np

from x05_world import CRF, PATTERN, PRICES
from x46_specification_sensitivity import battery_rows
from xcommon import DEFAULT_TARIFF, TARIFF
from xladder import oracle


def analyse(package, shared):
    core = shared / "outputs/field_validation/e11/core/base"
    per_home = list(battery_rows(core / "home_metrics.csv.gz", "base"))
    prices = list(battery_rows(core / "by_price.csv.gz", "base"))
    with np.load(package / "data/runs/x05_battery/labels.npz") as f:
        customer, install, bill = (f[key] for key in ("customer", "install", "j0"))
    active = np.arange(bill.shape[1])[None, :] > install[:, None]
    years = int(active.sum())
    if (len(customer), years) != (299, 3446):
        raise ValueError("Unexpected E11 cohort or exposure")
    rates = TARIFF[DEFAULT_TARIFF]
    fixed = 365 * rates["supply_per_day"]
    no_battery = float(bill[active].mean() + fixed)

    def arm(rule):
        rows = sorted((r for r in per_home if r["rule"] == rule), key=lambda r: int(r["customer"]))
        np.testing.assert_array_equal([int(r["customer"]) for r in rows], customer)
        np.testing.assert_array_equal([int(r["life_years"]) for r in rows], active.sum(axis=1))
        columns = {key: np.array([float(r[key]) for r in rows])
                   for key in ("operating", "commitment", "net_total")}
        np.testing.assert_allclose(columns["operating"] - columns["commitment"], columns["net_total"])
        return columns

    spec = arm("sheet")
    matched, steep = arm("borrow_h2"), arm("borrow_h2fast")
    operating = float(spec["operating"].sum() / years)
    spec_bill = no_battery - operating

    def delta(arm_rows, field):
        return float((arm_rows[field] - spec[field]).sum() / years)

    net = delta(matched, "net_total")
    reduced_bill = delta(matched, "operating")
    extra_payments = delta(matched, "commitment")
    np.testing.assert_allclose(net, reduced_bill - extra_payments)
    # E11 by-price rows contain absolute policy values, with the same exposure.
    def by_price(rule, field):
        rows = sorted((r for r in prices if r["rule"] == rule), key=lambda r: float(r["price"]))
        np.testing.assert_array_equal([float(r["price"]) for r in rows], PRICES)
        return np.array([float(r[field]) for r in rows])

    price_effects = by_price("borrow_h2", "net_per_year") - by_price("sheet", "net_per_year")
    np.testing.assert_allclose(price_effects.mean(), net)
    np.testing.assert_allclose(by_price("sheet", "net_per_year").mean(), spec["net_total"].sum() / years)
    np.testing.assert_allclose(by_price("sheet", "operating_per_year").mean(), operating)
    household_net = matched["net_total"] - spec["net_total"]

    # The E11 evaluator starts in the year after commissioning with the same one-year-old pack.
    with np.load(shared / "data/derived/field_validation/e11/prepared/base.npz") as f:
        np.testing.assert_array_equal(f["customer"], customer)
        np.testing.assert_array_equal(f["install"], install)
        truth, cap, initial = (f[key] for key in ("battery_truth", "battery_cap", "battery_b0"))
    oracle_sum = 0.0
    for i, site in enumerate(truth):
        for price in PRICES:
            _, values, _ = oracle(site, price, cap, CRF)
            oracle_sum += values[install[i] + 1, initial[i], 1]
    headroom = float(oracle_sum / (len(PRICES) * years) - spec["net_total"].sum() / years)
    if not np.isfinite(headroom) or headroom <= net:
        raise ValueError("Unexpected full-information value")

    # A separate hot-water meter is outside E11. Replay its observed energy unchanged
    # and price it independently at each published controlled-load rate as a sensitivity.
    with np.load(package / "data/derived/ausgrid_hourly.npz") as f:
        np.testing.assert_array_equal(np.flatnonzero(f["qc_pass"]) + 1, customer)
        has = f["has_cl"][customer - 1]
        annual_kwh = f["cl"][customer - 1].sum(axis=2, dtype=float)
    cl_kwh = np.where(has[:, None], annual_kwh[:, PATTERN], 0.0)
    if not np.isfinite(cl_kwh).all():
        raise ValueError("Nonfinite controlled-load replay")
    controlled_bills = {}
    for rate in ("controlled_load_1", "controlled_load_2"):
        additional = cl_kwh * rates[rate] + 365 * has[:, None] * rates[rate + "_supply_per_day"]
        total = float(spec_bill + additional[active].mean())
        controlled_bills[rate] = {"mean_bill": total, "net_gain_percent": 100 * net / total}

    return {
        "scope": "Post hoc scale comparison, base time-of-use, zero refund, battery, 30 training homes, 200 draws per fold, six equally weighted prices.",
        "homes": len(customer), "decision_home_years": years,
        "unit": "AUD per exposed home-year unless otherwise specified",
        "general_meter": {
            "annual_supply_charge": fixed, "no_battery_bill": no_battery,
            "specification_bill": spec_bill, "matched_bill": spec_bill - reduced_bill,
            "specification_operating_savings": operating,
        },
        "matched_minus_specification": {
            "extra_operating_savings": reduced_bill, "extra_committed_payments": extra_payments,
            "net_gain": net, "net_percent_of_spec_bill": 100 * net / spec_bill,
            "bill_reduction_percent_of_spec_bill": 100 * reduced_bill / spec_bill,
            "net_percent_of_no_battery_bill": 100 * net / no_battery,
            "net_percent_of_spec_operating_savings": 100 * net / operating,
            "median_household_net_per_year": float(np.median(household_net / active.sum(axis=1))),
            "net_per_home_over_observed_horizon": float(household_net.mean()),
            "net_by_equipment_price": {str(p): float(x) for p, x in zip(PRICES, price_effects)},
        },
        "steep_minus_specification": {"net": delta(steep, "net_total"),
                                      "net_percent_of_spec_bill": 100 * delta(steep, "net_total") / spec_bill},
        "perfect_foresight_minus_specification": headroom,
        "matched_gain_as_percent_of_perfect_foresight_gap": 100 * net / headroom,
        "controlled_load_sensitivity": {"homes_with_separate_load": int(has.sum()), **controlled_bills},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path, help="Analysis package with the frozen base labels and metered profiles")
    parser.add_argument("shared", type=Path, help="CREATE project analysis directory containing the E11 archives")
    parser.add_argument("output", type=Path, help="Destination for the aggregate JSON")
    args = parser.parse_args()
    result = json.dumps(analyse(args.package, args.shared), indent=2, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(result, encoding="utf-8")
    print(result, end="")
