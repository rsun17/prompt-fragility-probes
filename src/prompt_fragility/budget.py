"""Planning estimates derived only from measured pilot runtime and quoted rates."""
import math


def recommend_allocation(*, screening_s, panel_s, feature_s, gpu_hourly_usd, runtime_overhead_s=0,
                         main_cap_usd=65, headroom=1.25, choices=(400, 600, 800)):
    args = (screening_s, panel_s, feature_s, gpu_hourly_usd, runtime_overhead_s, main_cap_usd, headroom)
    if not all(math.isfinite(float(v)) and v >= 0 for v in args) or gpu_hourly_usd == 0 or headroom < 1:
        raise ValueError("Measured finite nonnegative costs and a positive quoted rate are required")
    estimates = []
    for n in choices:
        # Candidate cap is 2N; panel_s covers all twelve variants of ONE eligible group.
        seconds = 2 * n * (screening_s + feature_s) + n * panel_s + runtime_overhead_s
        dollars = seconds / 3600 * gpu_hourly_usd
        estimates.append({"eligible_target": n, "max_candidates": 2*n, "estimated_usd": dollars,
                          "with_headroom_usd": headroom*dollars, "fits": headroom*dollars <= main_cap_usd})
    possible = [e["eligible_target"] for e in estimates if e["fits"]]
    return {"recommended_eligible_target": max(possible) if possible else None, "estimates": estimates,
            "gate": "measurement_only" if not possible else "requires_pilot_quality_and_human_review",
            "not_purchase_authorization": True}
