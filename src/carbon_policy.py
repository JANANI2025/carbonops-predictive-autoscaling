from __future__ import annotations
from dataclasses import dataclass, asdict

@dataclass
class PolicyResult:
    predicted_demand: float
    recommended_capacity: float
    effective_target_utilization: float
    estimated_utilization: float
    action: str
    sla_risk: str
    baseline_emissions_g: float
    shifted_emissions_g: float
    estimated_emissions_reduction_percent: float
    assumptions: str

def recommend(predicted_demand, current_capacity=100.0, demand_to_capacity_scale=1.0,
              carbon_intensity_g_per_kwh=400.0, alternative_intensity_g_per_kwh=250.0,
              energy_kwh_per_capacity_unit=0.01, headroom=0.20, sla_limit=0.85,
              shiftable=False, target_utilization=None):
    target_utilization = (1.0 - float(headroom)) if target_utilization is None else float(target_utilization)
    vals=[predicted_demand,current_capacity,demand_to_capacity_scale,carbon_intensity_g_per_kwh,
          alternative_intensity_g_per_kwh,energy_kwh_per_capacity_unit,headroom,sla_limit,target_utilization]
    if any(float(v)<0 for v in vals) or current_capacity<=0 or demand_to_capacity_scale<=0:
        raise ValueError("Inputs must be non-negative; capacity and demand-to-capacity scale must be positive.")
    if not 0 < headroom < 1 or not 0 < sla_limit <= 1 or not 0 < target_utilization <= 1:
        raise ValueError("headroom must be in (0,1); target utilization and SLA limit must be in (0,1].")
    demand_capacity=float(predicted_demand)*float(demand_to_capacity_scale)
    effective_target=min(target_utilization, 1.0-headroom)
    recommended=max(1.0,demand_capacity/effective_target)
    utilization=demand_capacity/current_capacity
    if utilization>sla_limit: action="scale_up"
    elif utilization<0.35 and current_capacity>recommended: action="scale_down"
    else: action="hold"
    risk="high" if utilization>sla_limit else ("moderate" if utilization>0.75 else "low")
    base_energy=current_capacity*energy_kwh_per_capacity_unit
    proposed_energy=recommended*energy_kwh_per_capacity_unit
    base_em=base_energy*carbon_intensity_g_per_kwh
    alt=alternative_intensity_g_per_kwh if shiftable else carbon_intensity_g_per_kwh
    shifted_em=proposed_energy*alt
    reduction=(base_em-shifted_em)/base_em*100 if base_em>0 else 0.0
    return asdict(PolicyResult(float(predicted_demand),round(recommended,4),
        round(effective_target,4),round(demand_capacity/recommended,4),action,risk,round(base_em,4),round(shifted_em,4),
        round(reduction,2),"Illustrative simulation only; channel-to-capacity mapping, energy, carbon intensity, and shiftability are assumptions."))
