"""Scale-invariant, goal-aware action features and safety mask for GraphPPO.

All computations operate purely on ``CanonicalTensors`` using exact ID
equality predicates and symmetric reductions over valid entity masks.  No
simulator object, external planner, or raw ordinal node identifier is used,
preserving strict non-anticipativity, node-ID invariance, and permutation
equivariance.
"""

from __future__ import annotations

import torch

from algo.canonical_state import CanonicalTensors
from EVRoutingEnv.state.feasibility import ActionKind
from EVRoutingEnv.state.features import (
    ACTION_FEATURES,
    CHARGER_FEATURES,
    CUSTOMER_FEATURES,
    TRUCK_FEATURES,
)


GOAL_ACTION_FEATURE_DIM = 12

_KIND_CUSTOMER = list(ActionKind).index(ActionKind.CUSTOMER)
_KIND_CHARGER = list(ActionKind).index(ActionKind.CHARGER)
_KIND_DEPOT = list(ActionKind).index(ActionKind.DEPOT)
_KIND_CHARGE = list(ActionKind).index(ActionKind.CHARGE)

_T_CURR = TRUCK_FEATURES.index("current_node")
_T_BATT = TRUCK_FEATURES.index("battery_kwh")
_T_CAP = TRUCK_FEATURES.index("battery_capacity_kwh")
_T_REM_PAY = TRUCK_FEATURES.index("remaining_payload")
_T_DEST = TRUCK_FEATURES.index("route_destination")
_T_ACTIVE = TRUCK_FEATURES.index("is_active")
_T_COMPLETE = TRUCK_FEATURES.index("is_complete")
_T_FAILED = TRUCK_FEATURES.index("failed")
_T_RET_DEPOT = TRUCK_FEATURES.index("return_to_depot_pending")
_T_DEPOT_E = TRUCK_FEATURES.index("depot_energy_kwh")
_T_DEPOT_H = TRUCK_FEATURES.index("depot_travel_hours")
_T_DEPOT_R = TRUCK_FEATURES.index("depot_reachable")

_C_NODE = CUSTOMER_FEATURES.index("node_id")
_C_DEMAND = CUSTOMER_FEATURES.index("demand")
_C_STATUS = CUSTOMER_FEATURES.index("status_code")
_C_CLAIMED_BY = CUSTOMER_FEATURES.index("claimed_by")
_C_PREASSIGN = CUSTOMER_FEATURES.index("preassigned_to")
_C_SEQ_POS = CUSTOMER_FEATURES.index("sequence_position")
_C_DEPOT_E = CUSTOMER_FEATURES.index("depot_energy_kwh")
_C_DEPOT_R = CUSTOMER_FEATURES.index("depot_reachable")

_S_NODE = CHARGER_FEATURES.index("node_id")
_S_AVAIL = CHARGER_FEATURES.index("available")
_S_POWER = CHARGER_FEATURES.index("power_kw")
_S_PORTS = CHARGER_FEATURES.index("port_capacity")
_S_OCC = CHARGER_FEATURES.index("occupancy")
_S_WAIT = CHARGER_FEATURES.index("waitlist_length")
_S_DEPOT_E = CHARGER_FEATURES.index("depot_energy_kwh")
_S_DEPOT_H = CHARGER_FEATURES.index("depot_travel_hours")
_S_DEPOT_R = CHARGER_FEATURES.index("depot_reachable")

_A_KIND = ACTION_FEATURES.index("kind_code")
_A_TARGET = ACTION_FEATURES.index("target_node")
_A_CHARGE = ACTION_FEATURES.index("charge_value")
_A_DEMAND = ACTION_FEATURES.index("customer_demand")
_A_REQ_E = ACTION_FEATURES.index("required_energy")
_A_LEG_H = ACTION_FEATURES.index("leg_travel_hours")
_A_DEPOT_H = ACTION_FEATURES.index("target_depot_hours")
_A_PEND_MIN_H = ACTION_FEATURES.index("target_pending_min_hours")

# GLOBAL_FEATURES index 1 is active_truck_id.
_G_ACTIVE_TRUCK = 1


def _active_truck_context(tensors: CanonicalTensors) -> dict[str, torch.Tensor]:
    """Extract active-truck state, eligible work, and escape/goal bounds."""
    trucks = tensors.nodes["truck"]
    customers = tensors.nodes["customer"]
    chargers = tensors.nodes["charger"]
    t_mask = tensors.node_masks["truck"]
    c_mask = tensors.node_masks["customer"]
    s_mask = tensors.node_masks["charger"]

    active = (trucks[..., _T_ACTIVE] > 0.5) & t_mask
    active_f = active.to(trucks.dtype)

    battery = (trucks[..., _T_BATT] * active_f).sum(dim=1)
    capacity = (trucks[..., _T_CAP] * active_f).sum(dim=1).clamp_min(1.0)
    rem_payload = (trucks[..., _T_REM_PAY] * active_f).sum(dim=1)
    has_payload_limit = rem_payload >= -0.5
    curr_node = (trucks[..., _T_CURR] * active_f).sum(dim=1)

    active_id = tensors.global_features[:, _G_ACTIVE_TRUCK]
    cust_status = customers[..., _C_STATUS]
    unassigned = (cust_status < 0.5) & c_mask
    preassign = customers[..., _C_PREASSIGN]
    owned = unassigned & (preassign >= -0.5) & ((preassign - active_id.unsqueeze(-1)).abs() < 0.25)
    has_owned = owned.any(dim=1)

    # Mode II sequential preassignment: only the lowest sequence_position owned
    # unassigned customer is eligible next.
    seq_pos = customers[..., _C_SEQ_POS]
    has_seq = owned & (seq_pos >= -0.5)
    min_seq = torch.where(has_seq, seq_pos, torch.full_like(seq_pos, 1e9)).amin(dim=1, keepdim=True)
    is_next_owned = owned & (~has_seq | (seq_pos <= min_seq + 0.25))

    unowned_elig = unassigned & (preassign < -0.5)
    elig = torch.where(has_owned.unsqueeze(-1), is_next_owned, unowned_elig)
    demand = customers[..., _C_DEMAND]
    elig = elig & (~has_payload_limit.unsqueeze(-1) | (demand <= rem_payload.unsqueeze(-1) + 1e-6))
    has_work = elig.any(dim=1)

    avail_chg = (chargers[..., _S_AVAIL] > 0.5) & s_mask

    # Infer conservative safety multiplier from feasible navigation actions
    # (1.0 in deterministic curriculum stages, ~1.20 in full stochastic runs).
    act = tensors.action
    legal = tensors.feasible_action_mask()
    kinds = act[..., _A_KIND].long()
    is_nav = (kinds == _KIND_CUSTOMER) | (kinds == _KIND_CHARGER) | (kinds == _KIND_DEPOT)
    req_e = act[..., _A_REQ_E]

    # Match navigation actions to pairwise energy from active truck or depot column.
    t_cust_e = (tensors.pairwise[("truck", "customer")][..., 0] * active_f[:, :, None]).sum(dim=1)
    t_chg_e = (tensors.pairwise[("truck", "charger")][..., 0] * active_f[:, :, None]).sum(dim=1)
    t_depot_e = (trucks[..., _T_DEPOT_E] * active_f).sum(dim=1)

    targets = act[..., _A_TARGET]
    c_match = (targets.unsqueeze(-1) == customers[..., _C_NODE].unsqueeze(1)) & c_mask.unsqueeze(1)
    s_match = (targets.unsqueeze(-1) == chargers[..., _S_NODE].unsqueeze(1)) & s_mask.unsqueeze(1)

    nom_e = torch.zeros_like(req_e)
    nom_e = torch.where(kinds == _KIND_CUSTOMER, torch.bmm(c_match.to(nom_e.dtype), t_cust_e.unsqueeze(-1)).squeeze(-1), nom_e)
    nom_e = torch.where(kinds == _KIND_CHARGER, torch.bmm(s_match.to(nom_e.dtype), t_chg_e.unsqueeze(-1)).squeeze(-1), nom_e)
    nom_e = torch.where(kinds == _KIND_DEPOT, t_depot_e.unsqueeze(-1).expand_as(nom_e), nom_e)

    ratio_valid = legal & is_nav & (nom_e > 1e-3) & (req_e >= 0.0)
    ratios = torch.where(ratio_valid, req_e / nom_e.clamp_min(1e-3), torch.ones_like(req_e))
    has_ratio = ratio_valid.any(dim=1)
    inferred_alpha = ratios.amax(dim=1).clamp(1.0, 1.25)
    alpha_safe = torch.where(has_ratio, inferred_alpha, torch.full_like(inferred_alpha, 1.20))

    # Customer escape energies: to nearest available charger, and to charger-or-depot.
    cs_pair = tensors.pairwise[("customer", "charger")]
    cs_mask = tensors.pairwise_mask[("customer", "charger")]
    cs_reach = (cs_pair[..., 2] > 0.5) & cs_mask & avail_chg.unsqueeze(1)
    escape_chg_e = cs_pair[..., 0].masked_fill(~cs_reach, torch.inf).amin(dim=-1)

    c_dep_r = customers[..., _C_DEPOT_R] > 0.5
    c_dep_e = customers[..., _C_DEPOT_E].masked_fill(~c_dep_r, torch.inf)
    escape_any_e = torch.minimum(escape_chg_e, c_dep_e)

    # Customer -> next eligible customer -> escape energy (for multi-stop survival).
    cc_pair = tensors.pairwise[("customer", "customer")]
    cc_mask = tensors.pairwise_mask[("customer", "customer")]
    eye_c = torch.eye(customers.shape[1], dtype=torch.bool, device=customers.device).unsqueeze(0)
    cont_targets = torch.where(has_owned.unsqueeze(-1), owned, elig)
    cc_valid = (cc_pair[..., 2] > 0.5) & cc_mask & cont_targets.unsqueeze(1) & (~eye_c)
    cc_cont_e = (cc_pair[..., 0] + escape_any_e.unsqueeze(1)).masked_fill(~cc_valid, torch.inf).amin(dim=-1)
    escape_continue_e = torch.minimum(escape_chg_e, cc_cont_e)

    # Origin -> goal and charger -> goal travel hours and energies.
    tc_pair = tensors.pairwise[("truck", "customer")]
    tc_reach = ((tc_pair[..., 2] > 0.5) & active.unsqueeze(-1)).any(dim=1)
    tc_h = (tc_pair[..., 1] * active_f[:, :, None]).sum(dim=1)
    tc_e = (tc_pair[..., 0] * active_f[:, :, None]).sum(dim=1)
    tc_valid = elig & tc_reach
    origin_cust_h = tc_h.masked_fill(~tc_valid, torch.inf).amin(dim=-1)
    origin_cust_e = (tc_e + escape_any_e).masked_fill(~tc_valid, torch.inf).amin(dim=-1)
    origin_cont_cust_e = (tc_e + escape_continue_e).masked_fill(~tc_valid, torch.inf).amin(dim=-1)

    sc_pair = tensors.pairwise[("charger", "customer")]
    sc_mask = tensors.pairwise_mask[("charger", "customer")]
    sc_valid = (sc_pair[..., 2] > 0.5) & sc_mask & elig.unsqueeze(1)
    chg_cust_h = sc_pair[..., 1].masked_fill(~sc_valid, torch.inf).amin(dim=-1)
    chg_cust_e = (sc_pair[..., 0] + escape_any_e.unsqueeze(1)).masked_fill(~sc_valid, torch.inf).amin(dim=-1)

    t_dep_r = (trucks[..., _T_DEPOT_R] * active_f).sum(dim=1) > 0.5
    origin_dep_h = torch.where(t_dep_r, (trucks[..., _T_DEPOT_H] * active_f).sum(dim=1), torch.full_like(battery, torch.inf))
    origin_dep_e = torch.where(t_dep_r, t_depot_e, torch.full_like(battery, torch.inf))

    s_dep_r = (chargers[..., _S_DEPOT_R] > 0.5) & s_mask
    chg_dep_h = chargers[..., _S_DEPOT_H].masked_fill(~s_dep_r, torch.inf)
    chg_dep_e = chargers[..., _S_DEPOT_E].masked_fill(~s_dep_r, torch.inf)

    origin_goal_h = torch.where(has_work, origin_cust_h, origin_dep_h)
    origin_goal_e = torch.where(has_work, origin_cust_e, origin_dep_e)
    owned_count = owned.sum(dim=1)
    origin_cont_goal_e = torch.where(
        has_work,
        torch.where(owned_count > 1, origin_cont_cust_e, origin_cust_e),
        origin_dep_e,
    )
    chg_goal_h = torch.where(has_work.unsqueeze(-1), chg_cust_h, chg_dep_h)
    chg_goal_e = torch.where(has_work.unsqueeze(-1), chg_cust_e, chg_dep_e)

    at_charger_vec = (curr_node.unsqueeze(-1) == chargers[..., _S_NODE]) & avail_chg
    at_charger = at_charger_vec.any(dim=1)

    # Battery-feasible multi-hop charger-to-goal distance (5-step Bellman-Ford).
    direct_ok = (
        avail_chg
        & torch.isfinite(chg_goal_h)
        & (alpha_safe.unsqueeze(-1) * chg_goal_e <= capacity.unsqueeze(-1) + 1e-5)
    )
    d_chg = torch.where(direct_ok, chg_goal_h, torch.full_like(chg_goal_h, torch.inf))
    direct_relax = (
        avail_chg
        & torch.isfinite(chg_goal_h)
        & (chg_goal_e <= capacity.unsqueeze(-1) + 1e-5)
    )
    d_relax = torch.where(direct_relax, chg_goal_h, torch.full_like(chg_goal_h, torch.inf))
    ss_pair = tensors.pairwise[("charger", "charger")]
    ss_mask = tensors.pairwise_mask[("charger", "charger")]
    ss_base = (
        (ss_pair[..., 2] > 0.5)
        & ss_mask
        & avail_chg.unsqueeze(1)
        & avail_chg.unsqueeze(2)
    )
    ss_feas = ss_base & (alpha_safe[:, None, None] * ss_pair[..., 0] <= capacity[:, None, None] + 1e-5)
    ss_relax = ss_base & (ss_pair[..., 0] <= capacity[:, None, None] + 1e-5)
    ss_h = ss_pair[..., 1]
    for _ in range(5):
        cand = (ss_h + d_chg.unsqueeze(1)).masked_fill(~ss_feas, torch.inf).amin(dim=-1)
        d_chg = torch.minimum(d_chg, cand)
        cand_rel = (ss_h + d_relax.unsqueeze(1)).masked_fill(~ss_relax, torch.inf).amin(dim=-1)
        d_relax = torch.minimum(d_relax, cand_rel)
    has_feas_d = torch.isfinite(d_chg).any(dim=1, keepdim=True)
    chg_feas_h = torch.where(has_feas_d, d_chg, chg_goal_h)
    chg_rank_h = torch.where(
        torch.isfinite(d_chg),
        d_chg,
        torch.where(
            torch.isfinite(d_relax),
            1e3 + d_relax,
            torch.where(torch.isfinite(chg_goal_h), 1e6 + chg_goal_h, torch.full_like(chg_goal_h, torch.inf)),
        ),
    )
    origin_rank_h = chg_rank_h.masked_fill(~at_charger_vec, torch.inf).amin(dim=-1)

    ts_pair = tensors.pairwise[("truck", "charger")]
    ts_e = (ts_pair[..., 0] * active_f[:, :, None]).sum(dim=1)
    ts_h = (ts_pair[..., 1] * active_f[:, :, None]).sum(dim=1)
    ts_r = ((ts_pair[..., 2] > 0.5) & active.unsqueeze(-1)).any(dim=1)
    ts_feas = ts_r & avail_chg & (alpha_safe.unsqueeze(-1) * ts_e <= capacity.unsqueeze(-1) + 1e-5)
    via_chg_h = (ts_h + chg_feas_h).masked_fill(~ts_feas, torch.inf).amin(dim=-1)
    direct_orig_ok = torch.isfinite(origin_goal_h) & (alpha_safe * origin_goal_e <= capacity + 1e-5)
    non_chg_feas_h = torch.where(
        direct_orig_ok,
        origin_goal_h,
        torch.where(torch.isfinite(via_chg_h), via_chg_h, origin_goal_h),
    )
    at_chg_feas_h = chg_feas_h.masked_fill(~at_charger_vec, torch.inf).amin(dim=-1)
    origin_feas_h = torch.where(at_charger, at_chg_feas_h, non_chg_feas_h)

    # Other active/idle fleet payload analysis (for Rule 1 & Rule 2).
    n_trucks = trucks.shape[1]
    truck_slots = torch.arange(n_trucks, device=trucks.device, dtype=trucks.dtype).view(1, n_trucks, 1)
    claimed = ((cust_status > 0.5) & (cust_status < 2.5)) & c_mask
    claimed_by = customers[..., _C_CLAIMED_BY].unsqueeze(1)
    claimed_match = claimed.unsqueeze(1) & (claimed_by >= -0.5) & ((claimed_by - truck_slots).abs() < 0.25)
    committed_demand = (demand.unsqueeze(1) * claimed_match.to(demand.dtype)).sum(dim=-1)

    depot_node_vals = torch.where(
        kinds == _KIND_DEPOT,
        targets,
        torch.full_like(targets, -2.0),
    ).amax(dim=1, keepdim=True)
    going_to_depot = (trucks[..., _T_DEST] >= -0.5) & ((trucks[..., _T_DEST] - depot_node_vals).abs() < 0.25)
    other_eligible = (
        t_mask
        & (~active)
        & (trucks[..., _T_COMPLETE] < 0.5)
        & (trucks[..., _T_FAILED] < 0.5)
        & (trucks[..., _T_RET_DEPOT] < 0.5)
        & (~going_to_depot)
    )
    other_rem_pay = trucks[..., _T_REM_PAY]
    other_unlimited = other_eligible & (other_rem_pay < -0.5)
    other_net_cap = torch.where(
        other_eligible,
        torch.where(other_unlimited, torch.full_like(other_rem_pay, 1e9), (other_rem_pay - committed_demand).clamp_min(0.0)),
        torch.zeros_like(other_rem_pay),
    )

    return {
        "battery": battery,
        "capacity": capacity,
        "rem_payload": rem_payload,
        "has_payload_limit": has_payload_limit,
        "alpha_safe": alpha_safe,
        "unassigned": unassigned,
        "unowned_unassigned": unowned_elig,
        "owned": owned,
        "has_owned": has_owned,
        "elig": elig,
        "has_work": has_work,
        "avail_chg": avail_chg,
        "at_charger": at_charger,
        "c_match": c_match,
        "s_match": s_match,
        "escape_chg_e": escape_chg_e,
        "escape_any_e": escape_any_e,
        "escape_continue_e": escape_continue_e,
        "origin_goal_h": origin_goal_h,
        "origin_goal_e": origin_goal_e,
        "origin_cont_goal_e": origin_cont_goal_e,
        "chg_goal_h": chg_goal_h,
        "chg_goal_e": chg_goal_e,
        "origin_feas_h": origin_feas_h,
        "chg_feas_h": chg_feas_h,
        "origin_rank_h": origin_rank_h,
        "chg_rank_h": chg_rank_h,
        "tc_e": tc_e,
        "ts_e": ts_e,
        "ts_r": ts_r,
        "origin_dep_h": origin_dep_h,
        "chg_dep_h": chg_dep_h,
        "other_net_cap": other_net_cap,
        "other_unlimited": other_unlimited,
        "demand": demand,
        "owned_count": owned_count,
    }


@torch.no_grad()
def _payload_can_fit(
    caps: torch.Tensor,
    demands: torch.Tensor,
    valid_demands: torch.Tensor,
    any_unlimited: torch.Tensor,
) -> torch.Tensor:
    """Vectorized Best-Fit Decreasing (BFD) bin-packing check over unassigned demands."""
    eff_valid = valid_demands & (~any_unlimited.unsqueeze(-1))
    ok = torch.ones_like(valid_demands[..., 0], dtype=torch.bool)
    max_k = int(eff_valid.sum(dim=-1).amax().item())
    if max_k == 0:
        return ok
    d = torch.where(eff_valid, demands.clamp_min(0.0), torch.zeros_like(demands))
    d_sorted, _ = torch.sort(d, dim=-1, descending=True)
    rem = caps.clamp_min(0.0).clone()
    for j in range(max_k):
        dj = d_sorted[..., j]
        active = dj > 1e-5
        fits = rem + 1e-5 >= dj.unsqueeze(-1)
        any_fit = fits.any(dim=-1)
        ok = ok & (~active | any_fit)
        score = torch.where(fits, rem, torch.full_like(rem, torch.inf))
        best_bin = score.argmin(dim=-1, keepdim=True)
        delta = torch.where(active & any_fit, -dj, torch.zeros_like(dj)).unsqueeze(-1)
        rem.scatter_add_(-1, best_bin, delta)
    return any_unlimited | ok


@torch.no_grad()
def apply_graphppo_safety_mask(
    tensors: CanonicalTensors,
    legal_mask: torch.Tensor,
) -> torch.Tensor:
    """Narrow ``legal_mask`` with tensor-level escape, capacity, and loop guards.

    Never enables an illegal action and falls back cleanly so every state with
    at least one legal action keeps at least one allowed action.
    """
    if not bool(legal_mask.any().item()):
        return legal_mask

    ctx = _active_truck_context(tensors)
    act = tensors.action
    kinds = act[..., _A_KIND].long()
    req_e = act[..., _A_REQ_E]

    is_cust = kinds == _KIND_CUSTOMER
    is_chg = kinds == _KIND_CHARGER
    is_depot = kinds == _KIND_DEPOT
    is_charge = kinds == _KIND_CHARGE

    battery = ctx["battery"].unsqueeze(-1)
    alpha = ctx["alpha_safe"].unsqueeze(-1)

    # Rule 1: Customer single-station / continuation escape energy + residual packing check.
    # Determine if the active truck must still serve another customer after picking d.
    total_unassigned_demand = (ctx["demand"] * ctx["unowned_unassigned"].to(ctx["demand"].dtype)).sum(dim=1, keepdim=True)
    other_total_cap = ctx["other_net_cap"].sum(dim=1, keepdim=True)
    other_max_cap = ctx["other_net_cap"].amax(dim=1, keepdim=True)
    any_other_unlimited = ctx["other_unlimited"].any(dim=1, keepdim=True)

    # Other fleet cannot absorb remaining unassigned demand if total demand minus d exceeds other_total_cap,
    # or if another unassigned customer exceeds other_max_cap.
    rem_demand_after_d = total_unassigned_demand - act[..., _A_DEMAND]
    other_short_on_demand = (~any_other_unlimited) & (rem_demand_after_d > other_total_cap + 1e-5)

    # Check if there is any unassigned customer other than target d whose demand > other_max_cap.
    c_match_f = ctx["c_match"].to(ctx["demand"].dtype)
    other_unassigned_dem = torch.where(
        ctx["unowned_unassigned"].unsqueeze(1) & (~ctx["c_match"]),
        ctx["demand"].unsqueeze(1),
        torch.zeros_like(c_match_f),
    )
    max_other_unassigned = other_unassigned_dem.amax(dim=-1)
    other_cant_fit_some = (~any_other_unlimited) & (max_other_unassigned > other_max_cap + 1e-5)

    must_continue = (ctx["owned_count"].unsqueeze(-1) > 1) | other_short_on_demand | other_cant_fit_some
    esc_any = torch.bmm(c_match_f, ctx["escape_any_e"].unsqueeze(-1)).squeeze(-1)
    esc_cont = torch.bmm(c_match_f, ctx["escape_continue_e"].unsqueeze(-1)).squeeze(-1)
    req_escape = torch.where(must_continue, esc_cont, esc_any)

    A = act.shape[1]
    active_rem_after = torch.where(
        ctx["has_payload_limit"].unsqueeze(-1),
        (ctx["rem_payload"].unsqueeze(-1) - act[..., _A_DEMAND]).clamp_min(0.0),
        torch.full_like(act[..., _A_DEMAND], 1e9),
    )
    caps_after_d = torch.cat(
        (active_rem_after.unsqueeze(-1), ctx["other_net_cap"].unsqueeze(1).expand(-1, A, -1)),
        dim=-1,
    )
    rem_unassigned = ctx["unowned_unassigned"].unsqueeze(1) & (~ctx["c_match"])
    any_unl = (~ctx["has_payload_limit"]).unsqueeze(-1) | any_other_unlimited | ctx["has_owned"].unsqueeze(-1)
    pack_ok = _payload_can_fit(
        caps_after_d,
        ctx["demand"].unsqueeze(1).expand(-1, A, -1),
        rem_unassigned,
        any_unl,
    )
    pack_guard = ctx["has_owned"].unsqueeze(-1) | pack_ok

    capacity = ctx["capacity"].unsqueeze(-1)
    post_batt = battery - req_e
    prog_chg_mask = (
        ctx["avail_chg"]
        & ctx["ts_r"]
        & (ctx["chg_rank_h"] < 1e5)
        & (ctx["chg_rank_h"] < ctx["origin_rank_h"].unsqueeze(-1) - 1e-4)
    )
    nom_leg_e = torch.where(
        ctx["c_match"].any(dim=-1),
        torch.bmm(c_match_f, ctx["tc_e"].unsqueeze(-1)).squeeze(-1),
        req_e / alpha.clamp_min(1.0),
    )
    tight_cap_ok = (
        ctx["at_charger"].unsqueeze(-1)
        & ((req_e + alpha * req_escape) > capacity + 1e-5)
        & (battery >= 0.99 * capacity - 1e-5)
        & (battery - 1.05 * nom_leg_e + 1e-5 >= alpha * req_escape)
    )
    safe_cust_strict = ((post_batt + 1e-5 >= alpha * req_escape) | tight_cap_ok) & pack_guard
    safe_cust_rel_pack = (post_batt + 1e-5 >= req_escape) & pack_guard
    safe_cust_relaxed = post_batt + 1e-5 >= req_escape

    mask_r1 = legal_mask & (~is_cust | safe_cust_strict)
    empty_r1 = (mask_r1.sum(dim=1) == 0) & (legal_mask.sum(dim=1) > 0)
    if bool(empty_r1.any().item()):
        mask_r1_rp = legal_mask & (~is_cust | safe_cust_rel_pack)
        mask_r1 = torch.where(empty_r1.unsqueeze(-1), mask_r1_rp, mask_r1)
        still_empty = (mask_r1.sum(dim=1) == 0) & (legal_mask.sum(dim=1) > 0)
        if bool(still_empty.any().item()):
            mask_r1_rel = legal_mask & (~is_cust | safe_cust_relaxed)
            mask_r1 = torch.where(still_empty.unsqueeze(-1), mask_r1_rel, mask_r1)
            still_empty2 = (mask_r1.sum(dim=1) == 0) & (legal_mask.sum(dim=1) > 0)
            mask_r1 = torch.where(still_empty2.unsqueeze(-1), legal_mask, mask_r1)

    # Rule 2: Prevent premature depot retirement when active truck owns customers
    # or remaining fleet cannot pack remaining unassigned demand.
    forbid_depot = ctx["has_owned"].unsqueeze(-1) | (
        ~_payload_can_fit(
            ctx["other_net_cap"],
            ctx["demand"],
            ctx["unowned_unassigned"],
            any_other_unlimited.squeeze(-1) | ctx["has_owned"],
        ).unsqueeze(-1)
    )
    mask_r2 = mask_r1 & (~is_depot | ~forbid_depot)
    empty_r2 = (mask_r2.sum(dim=1) == 0) & (mask_r1.sum(dim=1) > 0)
    mask_r2 = torch.where(empty_r2.unsqueeze(-1), mask_r1, mask_r2)

    # Rule 3: When active truck has no eligible work left and DEPOT is allowed, go straight home.
    depot_avail = (mask_r2 & is_depot).any(dim=1, keepdim=True)
    no_work = ~ctx["has_work"].unsqueeze(-1)
    mask_r3 = torch.where(no_work & depot_avail, mask_r2 & is_depot, mask_r2)
    empty_r3 = (mask_r3.sum(dim=1) == 0) & (mask_r2.sum(dim=1) > 0)
    mask_r3 = torch.where(empty_r3.unsqueeze(-1), mask_r2, mask_r3)

    # Rule 4: Anti-oscillation strict progress on tiered battery-feasible charger-to-charger hops.
    s_match_f = ctx["s_match"].to(ctx["chg_rank_h"].dtype)
    chg_h = torch.bmm(s_match_f, ctx["chg_rank_h"].unsqueeze(-1)).squeeze(-1)
    orig_h = ctx["origin_rank_h"].unsqueeze(-1)
    progresses = torch.isfinite(chg_h) & (chg_h < orig_h - 1e-4)
    enforce_prog = ctx["at_charger"].unsqueeze(-1) & torch.isfinite(orig_h)
    mask_r4 = mask_r3 & (~(enforce_prog & is_chg) | progresses)
    empty_r4 = (mask_r4.sum(dim=1) == 0) & (mask_r3.sum(dim=1) > 0)
    mask_r4 = torch.where(empty_r4.unsqueeze(-1), mask_r3, mask_r4)

    # Rule 4b: Prevent dead-end under-charging at a charger when no customer/depot
    # or progressing charger is reachable yet.
    no_nav_goal = ~((mask_r4 & (is_cust | is_depot)).any(dim=1, keepdim=True))
    no_prog_chg = ~((mask_r4 & is_chg).any(dim=1, keepdim=True))
    has_charge = (mask_r4 & is_charge).any(dim=1, keepdim=True)
    u_target = act[..., _A_CHARGE].clamp(0.0, 1.0)
    orig_eff_e = torch.where(
        ctx["origin_cont_goal_e"] <= ctx["capacity"] + 1e-5,
        ctx["origin_cont_goal_e"],
        ctx["origin_goal_e"],
    ).unsqueeze(-1)
    min_prog_e = ctx["ts_e"].masked_fill(~prog_chg_mask, torch.inf).amin(dim=-1, keepdim=True)
    eff_orig_req = torch.minimum(alpha * orig_eff_e, 0.995 * capacity)
    multi_hop = orig_eff_e > capacity + 1e-5
    multi_req_ok = torch.isfinite(min_prog_e) & (alpha * min_prog_e <= capacity + 1e-5)
    multi_suff = torch.where(
        multi_req_ok,
        u_target * capacity + 1e-5 >= alpha * min_prog_e,
        u_target >= 0.99,
    )
    charge_suff = torch.where(
        multi_hop,
        multi_suff,
        u_target * capacity + 1e-5 >= eff_orig_req,
    )
    enforce_chg_suff = ctx["at_charger"].unsqueeze(-1) & no_nav_goal & no_prog_chg & has_charge
    mask_r4b = mask_r4 & (~(enforce_chg_suff & is_charge) | charge_suff)
    empty_r4b = (mask_r4b.sum(dim=1) == 0) & (mask_r4.sum(dim=1) > 0)
    mask_r4b = torch.where(empty_r4b.unsqueeze(-1), mask_r4, mask_r4b)

    return mask_r4b


@torch.no_grad()
def compute_goal_aware_action_features(
    tensors: CanonicalTensors,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Compute 12 dimensionless goal-progress and energy-margin features for masked actions."""
    ctx = _active_truck_context(tensors)
    act = tensors.action
    trucks = tensors.nodes["truck"]
    chargers = tensors.nodes["charger"]
    t_mask = tensors.node_masks["truck"]
    s_mask = tensors.node_masks["charger"]

    kinds = act[..., _A_KIND].long()
    is_cust = (kinds == _KIND_CUSTOMER).to(act.dtype)
    is_chg = (kinds == _KIND_CHARGER).to(act.dtype)
    is_depot = (kinds == _KIND_DEPOT).to(act.dtype)
    is_charge = (kinds == _KIND_CHARGE).to(act.dtype)

    battery = ctx["battery"].unsqueeze(-1)
    capacity = ctx["capacity"].unsqueeze(-1)
    current_soc = (battery / capacity).clamp(0.0, 1.0)
    alpha = ctx["alpha_safe"].unsqueeze(-1)
    req_e = act[..., _A_REQ_E].clamp_min(0.0)
    charge_val = act[..., _A_CHARGE]
    leg_h = act[..., _A_LEG_H].clamp_min(0.0)

    # Current charger power (for CHARGE actions where active truck is at a charger).
    active_f = ((trucks[..., _T_ACTIVE] > 0.5) & t_mask).to(act.dtype)
    curr_node = (trucks[..., _T_CURR] * active_f).sum(dim=1, keepdim=True)
    at_s_match = (curr_node.unsqueeze(-1) == chargers[..., _S_NODE].unsqueeze(1)) & s_mask.unsqueeze(1)
    curr_power_kw = torch.bmm(at_s_match.to(act.dtype), chargers[..., _S_POWER].unsqueeze(-1)).squeeze(-1).clamp_min(150.0)

    s_match_f = ctx["s_match"].to(act.dtype)
    target_power_kw = torch.bmm(s_match_f, chargers[..., _S_POWER].unsqueeze(-1)).squeeze(-1)
    action_power_kw = torch.where(kinds == _KIND_CHARGE, curr_power_kw, target_power_kw)
    power_norm = torch.where(
        (kinds == _KIND_CHARGER) | (kinds == _KIND_CHARGE),
        (action_power_kw / 350.0).clamp(0.0, 2.5),
        torch.zeros_like(action_power_kw),
    )

    # Charger congestion score (waitlist + excess occupancy) / ports.
    ports = chargers[..., _S_PORTS].clamp_min(1.0)
    occ = chargers[..., _S_OCC]
    wait = chargers[..., _S_WAIT]
    queue_load = (wait + (occ - ports + 1.0).clamp_min(0.0)) / ports
    target_wait = torch.bmm(s_match_f, queue_load.unsqueeze(-1)).squeeze(-1)
    wait_norm = torch.where(kinds == _KIND_CHARGER, (target_wait / 4.0).clamp(0.0, 2.0), torch.zeros_like(target_wait))

    # Closed-form CCCV charging time approximation (hours) for CHARGE actions.
    eff = 0.90
    taper_soc = 0.80
    u_target = charge_val.clamp(0.0, 1.0)
    cc_delta = (torch.minimum(u_target, torch.full_like(u_target, taper_soc)) - current_soc).clamp_min(0.0)
    cv_delta = (u_target - torch.maximum(current_soc, torch.full_like(current_soc, taper_soc))).clamp_min(0.0)
    taper_min = torch.minimum(action_power_kw, torch.full_like(action_power_kw, 150.0))
    cv_avg_kw = 0.5 * (action_power_kw + taper_min)
    est_charge_h = (cc_delta * capacity / (action_power_kw * eff).clamp_min(1e-3)) + (
        cv_delta * capacity / (cv_avg_kw * eff).clamp_min(1e-3)
    )
    est_charge_h = torch.where(kinds == _KIND_CHARGE, est_charge_h, torch.zeros_like(est_charge_h))

    # Post-action SoC.
    nav_post_soc = ((battery - req_e) / capacity).clamp(-1.0, 1.0)
    post_soc = torch.where(kinds == _KIND_CHARGE, u_target, nav_post_soc)

    # Escape / goal energy margin.
    c_match_f = ctx["c_match"].to(act.dtype)
    esc_any = torch.bmm(c_match_f, ctx["escape_any_e"].unsqueeze(-1)).squeeze(-1)
    chg_goal_e = torch.bmm(s_match_f, ctx["chg_goal_e"].unsqueeze(-1)).squeeze(-1)
    orig_goal_e = ctx["origin_goal_e"].unsqueeze(-1)

    cust_margin = (battery - req_e - alpha * esc_any) / capacity
    chg_margin = (capacity - alpha * chg_goal_e) / capacity
    charge_margin = (u_target * capacity - alpha * orig_goal_e) / capacity

    escape_margin = nav_post_soc.clone()
    escape_margin = torch.where(kinds == _KIND_CUSTOMER, cust_margin, escape_margin)
    escape_margin = torch.where(kinds == _KIND_CHARGER, chg_margin, escape_margin)
    escape_margin = torch.where(kinds == _KIND_CHARGE, charge_margin, escape_margin)
    escape_margin = torch.nan_to_num(escape_margin, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)

    # Binary sufficiency flag.
    multi_hop_needed = alpha * orig_goal_e > capacity
    suff_charge = torch.where(multi_hop_needed, u_target >= 0.99, charge_margin >= 0.0)
    sufficient = (escape_margin >= 0.0).to(act.dtype)
    sufficient = torch.where(kinds == _KIND_DEPOT, (~ctx["has_work"]).unsqueeze(-1).to(act.dtype), sufficient)
    sufficient = torch.where(kinds == _KIND_CHARGE, suff_charge.to(act.dtype), sufficient)

    # Onward hours and detour / progress relative to battery-feasible origin->goal.
    orig_h = ctx["origin_feas_h"].unsqueeze(-1)
    orig_h_finite = torch.where(torch.isfinite(orig_h), orig_h, torch.zeros_like(orig_h))

    cust_onward_h = torch.where(ctx["owned_count"].unsqueeze(-1) > 1, act[..., _A_PEND_MIN_H], act[..., _A_DEPOT_H])
    chg_onward_h = torch.bmm(s_match_f, ctx["chg_feas_h"].unsqueeze(-1)).squeeze(-1)
    chg_onward_h = torch.where(torch.isfinite(chg_onward_h), chg_onward_h, orig_h_finite)

    onward_h = torch.zeros_like(leg_h)
    onward_h = torch.where(kinds == _KIND_CUSTOMER, cust_onward_h, onward_h)
    onward_h = torch.where(kinds == _KIND_CHARGER, chg_onward_h, onward_h)

    nav_detour = ((leg_h + onward_h - orig_h_finite) / 10.0).clamp(-2.0, 2.0)
    nav_prog = ((orig_h_finite - onward_h) / 10.0).clamp(-2.0, 2.0)

    detour_norm = torch.where(kinds == _KIND_CHARGE, (est_charge_h / 10.0).clamp(0.0, 2.0), nav_detour)
    prog_norm = torch.where(kinds == _KIND_CHARGE, (u_target - current_soc).clamp(-1.0, 1.0), nav_prog)
    leg_norm = torch.where(kinds == _KIND_CHARGE, est_charge_h / 10.0, leg_h / 10.0).clamp(0.0, 2.0)

    stacked = torch.stack(
        (
            is_cust,
            is_chg,
            is_depot,
            is_charge,
            post_soc,
            escape_margin,
            sufficient,
            detour_norm,
            prog_norm,
            wait_norm,
            power_norm,
            leg_norm,
        ),
        dim=-1,
    )
    stacked = torch.nan_to_num(stacked, nan=0.0, posinf=2.0, neginf=-2.0)
    stacked = stacked * tensors.action_padding_mask.unsqueeze(-1)
    return stacked[mask]
