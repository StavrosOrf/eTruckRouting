"""Non-anticipative, route-aware charging and station selection optimizer.

Given a truck's remaining sequence of stops ``[s_1, ..., s_k, depot]``, this
module solves a fast per-truck dynamic program over ``(stop_idx, soc_bin)``
using:

- the simulator's exact nonlinear CCCV charging curve via
  :func:`nominal_charge_hours`,
- observable live station occupancy and FCFS queue lengths via
  :func:`estimate_station_wait_hours`,
- conservative energy safety margins (``energy_safety_factor``) on every leg
  so plans remain robust to realized energy shocks without wasting time
  charging into the slow CV taper tail.

Only information available at decision time (``F_{t_k}``) is read.
"""

from __future__ import annotations

import math
from typing import Iterable

from EVRoutingEnv.baselines.heuristics.canonical_baselines import (
    CandidateAction,
    _energy,
    _nearest_exit_energy,
    _pending_customer_nodes,
    _travel_hours,
    component_action,
    nominal_charge_hours,
)
from EVRoutingEnv.state.feasibility import ActionKind


def estimate_station_wait_hours(
    env,
    charger_node: int,
    battery_capacity: float | None = None,
) -> float:
    """Estimate expected FCFS wait time (h) from observable station state."""
    station = getattr(env, "charging_station", None)
    if station is None:
        return 0.0
    node = int(charger_node)
    capacity = max(1, int(station.charger_capacity.get(node, 1)))
    occupancy = len(station.charger_occupancy.get(node, []))
    queue_len = len(station.charger_waitlist.get(node, []))
    if occupancy < capacity and queue_len == 0:
        return 0.0
    cap_kwh = (
        float(battery_capacity)
        if battery_capacity is not None
        else float(env.config["truck"]["battery_capacity"])
    )
    typical_session = nominal_charge_hours(env, node, 0.35, 0.80, cap_kwh)
    if not math.isfinite(typical_session) or typical_session <= 0.0:
        power = max(1.0, float(station.charger_power_kw.get(node, 150.0)))
        typical_session = 0.45 * cap_kwh / power
    return ((queue_len + 0.5) * typical_session) / capacity


def _charge_levels(env) -> list[float]:
    levels = getattr(env, "charge_action_values", None)
    if not levels:
        levels = env.charging_config.get(
            "target_soc_levels", [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        )
    return sorted(set(float(v) for v in levels if 0.0 < float(v) <= 1.0))


def _prune_pareto(
    states: dict[int, tuple[float, tuple | None]],
) -> dict[int, tuple[float, tuple | None]]:
    """Keep only Pareto-undominated (soc_pct, cost) states.

    A state with higher SoC and lower-or-equal cost strictly dominates any
    state with lower-or-equal SoC and higher-or-equal cost.
    """
    if len(states) <= 1:
        return states
    best_cost = math.inf
    kept: dict[int, tuple[float, tuple | None]] = {}
    for soc_pct in sorted(states.keys(), reverse=True):
        entry = states[soc_pct]
        if entry[0] < best_cost - 1e-9:
            kept[soc_pct] = entry
            best_cost = entry[0]
    return kept


def _top_chargers_for_leg(
    env,
    source: int,
    target: int,
    limit: int,
    include_live_wait: bool,
    battery_capacity: float,
    allowed_chargers: set[int] | None = None,
) -> list[tuple[int, float, float, float]]:
    """Return top ``limit`` chargers as ``(node, t_src_c, wait_c, t_c_tgt)``."""
    scored: list[tuple[float, int, float, float, float]] = []
    for raw_c in env.charging_nodes:
        c = int(raw_c)
        if allowed_chargers is not None and c not in allowed_chargers:
            continue
        if c == source:
            continue
        t1 = _travel_hours(env, source, c)
        t2 = _travel_hours(env, c, target)
        if not math.isfinite(t1) or not math.isfinite(t2):
            continue
        wait = (
            estimate_station_wait_hours(env, c, battery_capacity)
            if include_live_wait
            else 0.0
        )
        scored.append((t1 + wait + t2, c, t1, wait, t2))
    if not scored:
        return []
    scored.sort(key=lambda item: item[0])
    return [(c, t1, wait, t2) for _, c, t1, wait, t2 in scored[:limit]]


def _effective_safety(env, energy_safety_factor: float) -> float:
    """Match the simulator's hard feasibility energy multiplier floor.

    Under energy uncertainty the hard mask rejects any leg whose battery is
    below ``max_energy_multiplier * E_nom``. Planning with a smaller safety
    factor causes a truck to charge just under the mask threshold and then
    ping-pong between chargers.
    """
    safety = max(1.0, float(energy_safety_factor))
    traffic = getattr(env, "traffic_config", None) or {}
    if traffic.get("enable_energy_uncertainty", False):
        safety = max(safety, float(traffic.get("max_energy_multiplier", 1.0)))
    return safety


def _best_charger_detour_cost(
    env,
    source: int,
    target: int,
    current_battery: float,
    capacity: float,
    target_soc: float,
    energy_safety_factor: float = 1.15,
    include_live_wait: bool = False,
    limit: int = 8,
) -> float | None:
    """Best nominal detour time (travel + wait + charge + onward) via one charger."""
    safety = _effective_safety(env, energy_safety_factor)
    top = _top_chargers_for_leg(
        env, source, target, limit, include_live_wait, capacity
    )
    if not top:
        return None
    best = math.inf
    for c, t1, wait, t2 in top:
        e1 = _energy(env, source, c)
        e2 = _energy(env, c, target)
        if not math.isfinite(e1) or not math.isfinite(e2):
            continue
        if current_battery < safety * e1:
            continue
        needed_soc = min(1.0, max(target_soc, safety * e2 / max(capacity, 1e-9)))
        if needed_soc * capacity < safety * e2:
            continue
        arr_soc = max(0.0, (current_battery - e1) / max(capacity, 1e-9))
        chg_h = nominal_charge_hours(env, c, arr_soc, needed_soc, capacity)
        cost = t1 + wait + chg_h + t2
        if cost < best:
            best = cost
    return best if math.isfinite(best) else None


def plan_route_charging_action(
    env,
    truck,
    remaining_stops: Iterable[int],
    candidates: list[CandidateAction],
    by_kind: dict[ActionKind, list[CandidateAction]] | None = None,
    energy_safety_factor: float = 1.15,
    max_chargers_per_leg: int = 12,
    terminal_soc_bonus: float = 0.0,
) -> int | None:
    """Choose the optimal feasible first action along ``remaining_stops``.

    Parameters
    ----------
    remaining_stops:
        Ordered list of customer nodes (and typically trailing ``depot_node``)
        that this truck plans to visit next.
    candidates, by_kind:
        Hard-feasible actions decoded from the canonical snapshot.
    energy_safety_factor:
        Conservative energy multiplier applied to every leg for feasibility
        and DP state progression (default ``1.15`` matching the benchmark).
    max_chargers_per_leg:
        Maximum candidate chargers evaluated per leg (pruned by nominal travel
        detour plus observable wait at leg 0).
    terminal_soc_bonus:
        Optional tiny value per unit remaining SoC (h/SoC) at the end of the
        window (used only if desired; default ``0.0``).

    Returns
    -------
    int | None
        Action index in ``candidates``, or ``None`` if no single-charger-per-leg
        DP plan exists (caller should fall back to safe navigation).
    """
    if getattr(env, "charging_action_mode", None) != "target_soc":
        return None
    stops = [int(node) for node in remaining_stops]
    if not stops:
        return None
    if by_kind is None:
        by_kind = {}
        for action in candidates:
            by_kind.setdefault(action.kind, []).append(action)

    comp = component_action(env, truck, by_kind)
    if comp is not None:
        return comp

    origin = int(truck.current_node)
    capacity = float(truck.battery_capacity)
    if capacity <= 1e-9:
        return None
    current_soc = max(0.0, min(1.0, float(truck.current_battery) / capacity))
    current_soc_pct = int(math.floor(current_soc * 100.0 + 1e-9))
    safety = _effective_safety(env, energy_safety_factor)
    levels = _charge_levels(env)

    # Index hard-feasible actions available right now (at leg 0).
    feasible_direct: dict[int, CandidateAction] = {}
    for act in by_kind.get(ActionKind.CUSTOMER, []) + by_kind.get(ActionKind.DEPOT, []):
        feasible_direct.setdefault(int(act.target_node), act)
    feasible_chargers: dict[int, CandidateAction] = {
        int(act.target_node): act for act in by_kind.get(ActionKind.CHARGER, [])
    }
    feasible_charges: list[CandidateAction] = list(by_kind.get(ActionKind.CHARGE, []))

    # Build initial states at origin before leg 0:
    # (0) leave immediately without charging in-place
    # (1) if already at a charger and CHARGE actions are feasible, charge in-place
    #     once to any feasible target level L before departing.
    # Each entry maps soc_pct -> (cost_hours, first_action_index).
    states: dict[int, tuple[float, int]] = {}
    if feasible_direct or feasible_chargers:
        states[current_soc_pct] = (0.0, -1)  # sentinel: action decided on leg 0

    for act in feasible_charges:
        level = float(act.charge_value)
        if level <= current_soc + 1e-9:
            continue
        lvl_pct = int(math.floor(level * 100.0 + 1e-9))
        chg_h = nominal_charge_hours(env, origin, current_soc, level, capacity)
        if not math.isfinite(chg_h) or chg_h < 0.0:
            continue
        prev = states.get(lvl_pct)
        if prev is None or chg_h < prev[0] - 1e-9:
            states[lvl_pct] = (chg_h, act.index)

    if not states:
        return None

    # Propagate forward across legs: origin -> stops[0] -> stops[1] -> ... -> stops[-1]
    depot_node = int(env.joint_instance.depot_node)
    final_exit_req_pct = 0.0
    if stops[-1] != depot_node:
        exit_e = _nearest_exit_energy(
            env, stops[-1], _pending_customer_nodes(env), exclude=stops[-1]
        )
        final_exit_req_pct = (
            (safety * exit_e / capacity) * 100.0 if math.isfinite(exit_e) else math.inf
        )

    nodes = [origin] + stops
    for leg_idx in range(len(nodes) - 1):
        u = nodes[leg_idx]
        v = nodes[leg_idx + 1]
        is_first_leg = leg_idx == 0
        is_last_leg = leg_idx == len(nodes) - 2
        min_exit_pct = final_exit_req_pct if is_last_leg else 0.0

        e_uv = _energy(env, u, v)
        t_uv = _travel_hours(env, u, v)
        direct_ok = math.isfinite(e_uv) and math.isfinite(t_uv)
        direct_act_idx: int | None = None
        if is_first_leg:
            direct_act = feasible_direct.get(v)
            if direct_act is not None:
                direct_act_idx = direct_act.index

        req_uv_pct = (
            (safety * e_uv / capacity) * 100.0 if direct_ok else math.inf
        )

        # Precompute top chargers for this leg (at leg 0, restrict to feasible chargers
        # when departing immediately; in-place-charged states may also pick any charger
        # in the graph as long as the first action is the CHARGE action itself).
        if is_first_leg:
            top_direct_chargers = _top_chargers_for_leg(
                env,
                u,
                v,
                max_chargers_per_leg,
                include_live_wait=True,
                battery_capacity=capacity,
                allowed_chargers=set(feasible_chargers.keys()),
            )
            top_any_chargers = (
                _top_chargers_for_leg(
                    env,
                    u,
                    v,
                    max_chargers_per_leg,
                    include_live_wait=True,
                    battery_capacity=capacity,
                    allowed_chargers=None,
                )
                if feasible_charges
                else []
            )
        else:
            top_direct_chargers = _top_chargers_for_leg(
                env,
                u,
                v,
                max_chargers_per_leg,
                include_live_wait=False,
                battery_capacity=capacity,
                allowed_chargers=None,
            )
            top_any_chargers = top_direct_chargers

        # Precompute energy/time/required-level for each candidate charger.
        def _prep_chargers(raw_list: list[tuple[int, float, float, float]]):
            prepped = []
            for c, t1, wait, t2 in raw_list:
                e1 = _energy(env, u, c)
                e2 = _energy(env, c, v)
                if not (math.isfinite(e1) and math.isfinite(e2)):
                    continue
                req1 = safety * e1 / capacity
                req2 = safety * e2 / capacity
                if req2 > 1.0 + 1e-9:
                    continue
                usable_levels = [lvl for lvl in levels if lvl >= req2 - 1e-9]
                if not usable_levels:
                    continue
                prepped.append((c, t1, wait, t2, e1, e2, req1, req2, usable_levels))
            return prepped

        prep_direct = _prep_chargers(top_direct_chargers)
        prep_any = (
            _prep_chargers(top_any_chargers)
            if (is_first_leg and feasible_charges)
            else prep_direct
        )

        next_states: dict[int, tuple[float, int]] = {}

        for soc_pct, (cost_so_far, first_act) in states.items():
            soc = soc_pct / 100.0
            leaving_now = is_first_leg and first_act == -1

            # (a) Direct leg u -> v
            if direct_ok and soc_pct + 1e-9 >= req_uv_pct:
                if not leaving_now or direct_act_idx is not None:
                    new_soc = max(0.0, soc - safety * e_uv / capacity)
                    new_pct = int(math.floor(new_soc * 100.0 + 1e-9))
                    if new_pct + 1e-9 < min_exit_pct:
                        pass
                    else:
                        new_cost = cost_so_far + t_uv
                        chosen_first = direct_act_idx if leaving_now else first_act
                        prev = next_states.get(new_pct)
                        if prev is None or new_cost < prev[0] - 1e-9:
                            next_states[new_pct] = (new_cost, chosen_first)

            # (b) One-charger detour u -> c -> v charging to level L
            charger_list = prep_direct if leaving_now else prep_any
            for c, t1, wait, t2, e1, e2, req1, req2, usable_levels in charger_list:
                if soc + 1e-9 < req1:
                    continue
                if leaving_now:
                    c_act = feasible_chargers.get(c)
                    if c_act is None:
                        continue
                    chosen_first = c_act.index
                else:
                    chosen_first = first_act

                # Conservative arrival SoC for feasibility & DP state tracking;
                # note that charging duration is priced on the same curve.
                arr_soc = max(0.0, soc - safety * e1 / capacity)
                base_cost = cost_so_far + t1 + wait + t2
                req2_pct_frac = safety * e2 / capacity
                for lvl in usable_levels:
                    if lvl <= arr_soc + 1e-9:
                        chg_h = 0.0
                        end_soc = arr_soc
                    else:
                        chg_h = nominal_charge_hours(env, c, arr_soc, lvl, capacity)
                        end_soc = lvl
                    new_soc = max(0.0, end_soc - req2_pct_frac)
                    new_pct = int(math.floor(new_soc * 100.0 + 1e-9))
                    if new_pct + 1e-9 < min_exit_pct:
                        continue
                    new_cost = base_cost + chg_h
                    prev = next_states.get(new_pct)
                    if prev is None or new_cost < prev[0] - 1e-9:
                        next_states[new_pct] = (new_cost, chosen_first)

        if not next_states:
            # If we are at leg 0 and couldn't reach stops[0] with 1 charger, try to
            # handle a direct multi-hop cleanly via caller fallback.
            return None

        states = _prune_pareto(next_states)

    if not states:
        return None

    best_entry = min(
        states.items(),
        key=lambda kv: kv[1][0] - terminal_soc_bonus * (kv[0] / 100.0),
    )
    chosen = best_entry[1][1]
    if chosen < 0:
        return None
    valid_indices = {act.index for act in candidates}
    return chosen if chosen in valid_indices else None
