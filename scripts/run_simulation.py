"""
End-to-End Simulation Runner for Live Validation of the Kolkata DRT Decision Engine.

Demonstrates:
1. Generalized multi-corridor evaluation across all 233 routes crossing/starting at Esplanade.
2. Normal Time (1-2% occupancy) vs. Office Time (~95-99% occupancy).
3. Multi-Bus Sizing & Pairwise Split-Route recommendations.
4. Stage-1 Contact Notice -> Operator Final Call -> Stage-2 Allotment -> Adaptive Learning.
"""

from __future__ import annotations

from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from engine.pipeline import TransitDecisionPipeline


def print_banner(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def main() -> None:
    pipe = TransitDecisionPipeline(BASE_DIR)
    print(f"Loaded {len(pipe.ctx.static_by_route)} routes ({len(pipe.ctx.esplanade_routes)} serving Esplanade).")

    scenarios = [
        (
            "SCENARIO 1: Esplanade 20-Pax Office Group (Normal Time 14:15) -> Sealdah / Sodepur / Belgharia",
            [
                {"source_stop": "Esplanade", "destination_stop": "Sealdah", "number_of_passengers": 6, "preferred_detour_time": "14:15", "day_of_week": "Tuesday"},
                {"source_stop": "Esplanade", "destination_stop": "Sodepur", "number_of_passengers": 8, "preferred_detour_time": "14:15", "day_of_week": "Tuesday"},
                {"source_stop": "Esplanade", "destination_stop": "Belgharia", "number_of_passengers": 6, "preferred_detour_time": "14:15", "day_of_week": "Tuesday"},
            ],
            "Modified & Approved",
        ),
        (
            "SCENARIO 2: Esplanade 20-Pax Office Group (Office Time 18:15) -> Near-100% Occupancy Check",
            [
                {"source_stop": "Esplanade", "destination_stop": "Sealdah", "number_of_passengers": 6, "preferred_detour_time": "18:15", "day_of_week": "Wednesday"},
                {"source_stop": "Esplanade", "destination_stop": "Sodepur", "number_of_passengers": 8, "preferred_detour_time": "18:15", "day_of_week": "Wednesday"},
                {"source_stop": "Esplanade", "destination_stop": "Belgharia", "number_of_passengers": 6, "preferred_detour_time": "18:15", "day_of_week": "Wednesday"},
            ],
            "Rejected",
        ),
        (
            "SCENARIO 3: Esplanade 26-Pax Divergent South + West Batch (Normal Time 13:30) -> Jadavpur 8B & Howrah Station",
            [
                {"source_stop": "Esplanade", "destination_stop": "Jadavpur 8B", "number_of_passengers": 12, "preferred_detour_time": "13:30", "day_of_week": "Thursday"},
                {"source_stop": "Esplanade", "destination_stop": "Howrah Station", "number_of_passengers": 14, "preferred_detour_time": "13:30", "day_of_week": "Thursday"},
            ],
            "Modified & Approved",
        ),
        (
            "SCENARIO 4: Alias Input + Invalid Stop Validation Check (B.B.D. Bag -> Karunamoyee, Normal Time 15:10)",
            [
                {"source_stop": "B.B.D. Bag", "destination_stop": "Karunamoyee", "number_of_passengers": 5, "preferred_detour_time": "15:10", "day_of_week": "Friday"},
                {"source_stop": "Unknown Fake Stop", "destination_stop": "Esplanade", "number_of_passengers": 2, "preferred_detour_time": "15:10", "day_of_week": "Friday"},
            ],
            "Approved",
        ),
    ]

    for title, raw_reqs, sim_action in scenarios:
        print_banner(title)
        out = pipe.process_live_batch(raw_reqs)
        print(f"Validated: {len(out['validated_requests'])} | Rejected: {len(out['rejected_requests'])}")
        for r in out["rejected_requests"]:
            print(f"  [REJECTED REQ] {r.request_id}: {r.rejection_reason}")

        for bundle in out["evaluated_clusters"]:
            c = bundle.cluster
            print(f"\nCluster {c.cluster_id}: {c.source_area} -> [{c.destination_breakdown}]")
            print(f"  Time: {c.requested_time_period} ({c.preferred_detour_time}, {c.day_type}) | Pax: {c.total_passengers} | Demand Score: {c.demand_score} ({c.priority_label})")

            feas_cnt = sum(1 for x in bundle.candidates if x.feasible_or_not == "Feasible")
            print(f"  Evaluated {len(bundle.candidates)} candidate routes -> {feas_cnt} Feasible")
            for cand in bundle.candidates[:4]:
                print(
                    f"    - Route {cand.route_name:8s} (dir {cand.direction}) | {cand.feasible_or_not:12s} | "
                    f"Occ={cand.expected_occupancy_percent:2d}% ({cand.available_seats_estimate} free) | "
                    f"Score={cand.feasibility_score:.3f} (ML={cand.ml_feasibility_prob:.3f}) | "
                    f"Detour=+{cand.detour.extra_distance_km}km/{cand.detour.extra_time_min}m (Cost={cand.detour.detour_cost_score})"
                )

            print("\n  Top Recommended Allocation Options (Single-Route vs Split-Route):")
            for idx, opt in enumerate(bundle.recommended_options[:4], 1):
                print(
                    f"    {idx}. [{opt.option_type:12s}] {opt.allocation_summary} | "
                    f"Detour=+{opt.combined_detour_distance_km}km | Cost={opt.combined_detour_cost:.3f} | "
                    f"RankScore={opt.rank_score:.4f} | {opt.destination_assignment}"
                )

            print(f"\n  [Stage-1 Passenger Alert] {bundle.stage_1_notifications['passenger_message']}")
            print(f"  [Stage-1 Operator Alert]  {bundle.stage_1_notifications['operator_message']}")

            # Pick first Split-Route if sim_action is Modified & Approved and one exists
            chosen_idx = 0
            if sim_action == "Modified & Approved":
                for idx, opt in enumerate(bundle.recommended_options):
                    if opt.option_type == "Split-Route":
                        chosen_idx = idx
                        break

            dec = pipe.apply_operator_decision(bundle, action=sim_action, option_index=chosen_idx)
            print(f"  [Operator Final Decision] {dec.action} -> {dec.allocation_summary}")
            print(f"  [Stage-2 Passenger Alert] {dec.stage_2_passenger_message}")


if __name__ == "__main__":
    main()
