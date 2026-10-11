import pytest
from src.carbon_policy import recommend

def test_scale_up_at_high_demand():
    r=recommend(95,current_capacity=100)
    assert r["action"]=="scale_up"
    assert r["recommended_capacity"]>95

def test_cleaner_shift_scenario_reduces_modeled_emissions():
    r=recommend(60,current_capacity=100,carbon_intensity_g_per_kwh=400,alternative_intensity_g_per_kwh=200,shiftable=True)
    assert r["estimated_emissions_reduction_percent"]>0

def test_invalid_capacity_rejected():
    with pytest.raises(ValueError): recommend(10,current_capacity=0)
