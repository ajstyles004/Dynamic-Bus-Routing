# Esplanade 50-Route Kolkata DRT Dataset

This dataset contains **50 outbound bus routes originating from Esplanade (Dharmatala)** to **50 distinct destinations** across Kolkata and Greater Kolkata, structured in compliance with the **Hybrid Adaptive Demand-Driven DRT Methodology**.

## Files

- `esplanade_bus_routes_50.csv` — Flat tabular dataset (50 rows × 33 columns) for pandas, Excel, and simulation ingestion.
- `esplanade_bus_routes_50.json` — Structured JSON dataset with nested arrays/objects for `stop_sequence`, `detour_constraints`, `recovery_rejoin_stops`, `candidate_detour_hubs`, and `demand_profile`.

## Feature Schema & Project Compliance Mapping

| Feature | Type | Project Symbol / Section | Description |
|---|---|---|---|
| `route_id` | string | Sec. 6.4 | Unique route identifier (`RT_001`–`RT_050`). |
| `route_code` | string | Sec. 6.2 | Kolkata bus route code (e.g., `78`, `AC-12`, `S-2`, `L3E`, `E-6`). |
| `operator_type` | enum | Sec. 6.5, 6.8 | `WBTC_AC`, `WBTC_NonAC`, `WBTC_Express`, `Private_Bus`, `Minibus`. |
| `corridor_zone` | enum | Sec. 6.17 | Geographic corridor (`North`, `North-East`, `East`, `South-East`, `South`, `South-West`, `West_Howrah`, `North-West`) for area-level equity tracking $\bar{W}_g$. |
| `origin_stop`, `origin_lat`, `origin_lon` | string / float | Sec. 6.2 | Common origin terminus (`Esplanade`, `22.5646`, `88.3519`). |
| `destination_stop`, `destination_lat`, `destination_lon` | string / float | Sec. 6.2 | 50 unique destination hubs with WGS84 coordinates. |
| `stop_sequence`, `stop_count` | list / int | $o_b, m_b$ (Sec. 6.5.3) | Ordered stop sequence $(s_{b,1}, \dots, s_{b,m_b})$ and stop count. |
| `baseline_distance_km` | float | $D_b^0$ (Sec. 6.5.3) | Baseline fixed-route distance in km. |
| `baseline_travel_time_min` | int | $T_b^0$ (Sec. 6.5.3) | Baseline fixed-route travel time in minutes. |
| `uncertainty_buffer_min` | float | $\sum \kappa_e \sigma_e(t)$ (Sec. 6.5.2) | Conservative travel-time uncertainty allowance (minutes). |
| `headway_min` | int | Sec. 3.1, 6.19 | Scheduled dispatch headway in minutes. |
| `bus_capacity` | int | $C_b$ (Sec. 6.8) | Legal passenger capacity by vehicle class. |
| `avg_occupancy_pct`, `peak_occupancy_pct` | float | $O_b(t)/C_b$ (Sec. 6.8) | Typical daytime and peak-hour load factors for feasibility filtering. |
| `bus_access_class` | enum | $A_e^b$ (Sec. 6.5.1) | Road legality class (`Major_Arterial_Only`, `Standard_City_Corridor`, `Compact_Feeder_Access`). |
| `max_detour_distance_km` | float | $L_b$ (Sec. 6.6.1) | Hard upper bound on additional detour distance (km). |
| `max_detour_time_min` | int | $H_b$ (Sec. 6.6.1) | Hard upper bound on additional detour time (minutes). |
| `max_lateral_deviation_km` | float | $M_b$ (Sec. 6.6.1) | Hard upper bound on lateral distance from original corridor (km). |
| `max_onboard_delay_min` | int | $\bar{\delta}_j$ (Sec. 6.10) | Maximum allowable delay to existing committed passengers (minutes). |
| `recovery_rejoin_stops` | list | $v \in o_b$ (Sec. 6.6.2, 6.16) | Candidate downstream stops where legal return-to-route paths exist. |
| `candidate_detour_hubs` | list | Sec. 1, 6.6 | High-potential off-corridor micro-extension hubs near the route (e.g., `Park Street`, `Camac Street`, `Salt Lake Sector V`). |
| `historical_demand_score` | float | $H_r$ (Sec. 6.22.4.C) | Normalized historical demand prior $[0, 1]$ for Stage I scoring. |
| `connectivity_gap_index` | float | $C_r$ (Sec. 2.3, 6.22.4.C) | Normalized unmet last-mile connectivity gap $[0, 1]$. |
| `avg_wait_tolerance_min` | int | $W_r^{\max}$ (Sec. 2.3, 6.7.1) | Average passenger maximum waiting-time limit (minutes). |
| `avg_extra_ride_tolerance_min` | int | Sec. 2.3 | Average passenger acceptable extra in-vehicle time (minutes). |
| `equity_priority_zone` | enum | Sec. 6.17 | Fairness safeguard tier (`High`, `Medium`, `Standard`). |
| `traffic_congestion_risk` | enum | Sec. 6.5.2, 6.14 | Corridor congestion sensitivity (`Low`, `Medium`, `High`). |
| `est_operating_cost_inr_per_km` | int | $C_{\text{operation}}$ (Sec. 6.12) | Estimated operating cost proxy in INR/km. |

## Notes on Calibration & Assumptions

- Route codes, corridor sequences, and destination hubs reflect real Kolkata/Greater Kolkata corridors connecting to Esplanade, while numerical operational priors (capacity, occupancy ratios, detour limits $L_b, H_b, M_b$, wait tolerances $W_r^{\max}$, and operating cost proxies) are **simulation/preliminary baseline priors** ready to be calibrated via the passenger survey (Section 2) and field/OSM verification (Section 6.19).
