"""Tests for ``stats.temporal_effects_summed`` and its use in the effects plot."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import flixopt as fx


@pytest.fixture(scope='module')
def solved_system():
    """Solved system with periods, scenarios, an investment-only contributor and an effect-to-effect share."""
    timesteps = pd.date_range('2024-01-01', periods=24, freq='h')
    fs = fx.FlowSystem(
        timesteps,
        periods=pd.Index([2024, 2025], name='period'),
        scenarios=pd.Index(['high', 'low'], name='scenario'),
    )
    demand = 20 + 10 * np.sin(np.arange(24) / 24 * 2 * np.pi)
    price = np.linspace(0.04, 0.08, 24)
    fs.add_elements(
        fx.Bus('heat'),
        fx.Bus('gas'),
        fx.Effect('costs', unit='EUR', is_objective=True, is_standard=True),
        fx.Effect('CO2', unit='kg', share_from_temporal={'costs': 0.1}),
        fx.Sink('demand', inputs=[fx.Flow('in', bus='heat', fixed_relative_profile=demand, size=1)]),
        fx.Source('gas_grid', outputs=[fx.Flow('gas', bus='gas', effects_per_flow_hour={'costs': price, 'CO2': 0.2})]),
        fx.linear_converters.Boiler(
            'boiler',
            thermal_efficiency=0.9,
            thermal_flow=fx.Flow(
                'heat', bus='heat', size=fx.InvestParameters(maximum_size=100, effects_of_investment_per_size=1)
            ),
            fuel_flow=fx.Flow('fuel', bus='gas'),
        ),
    )
    fs.optimize(fx.solvers.HighsSolver(mip_gap=0, time_limit_seconds=60, log_to_console=False))
    return fs


def test_summed_equals_time_sum_of_temporal_effects(solved_system):
    stats = fx.FlowSystem.from_dataset(solved_system.to_dataset()).stats
    summed = stats.temporal_effects_summed
    temporal = stats.temporal_effects

    assert set(summed.data_vars) == set(temporal.data_vars)
    assert list(summed.contributor.values) == list(temporal.contributor.values)
    assert 'time' not in summed.dims
    for effect in summed.data_vars:
        expected = temporal[effect].sum('time')
        xr.testing.assert_allclose(summed[effect].fillna(0).transpose(*expected.dims), expected)
        assert summed[effect].attrs['unit'] == temporal[effect].attrs['unit']
    xr.testing.assert_equal(summed.coords['component'], temporal.coords['component'])


def test_summed_matches_solution_totals(solved_system):
    summed = solved_system.stats.temporal_effects_summed
    for effect in ['costs', 'CO2']:
        found = solved_system.solution[f'{effect}(temporal)']
        computed = summed[effect].sum('contributor')
        np.testing.assert_allclose(computed.transpose(*found.dims).values, found.values)


def test_summed_is_cached(solved_system):
    stats = solved_system.stats
    assert stats.temporal_effects_summed is stats.temporal_effects_summed


@pytest.mark.parametrize('by', [None, 'component', 'contributor'])
def test_effects_plot_does_not_build_time_resolved_effects(solved_system, by):
    fs = fx.FlowSystem.from_dataset(solved_system.to_dataset())
    fs.stats.plot.effects('temporal', by=by, show=False)
    fs.stats.plot.effects('total', by=by, show=False)
    assert fs.stats._temporal_effects is None


@pytest.mark.parametrize('by', [None, 'component', 'contributor'])
@pytest.mark.parametrize('effect', [None, 'CO2'])
def test_effects_plot_data_unchanged(solved_system, by, effect):
    """Plot data from the summed path equals summing the time-resolved data over time."""
    stats = fx.FlowSystem.from_dataset(solved_system.to_dataset()).stats
    result = stats.plot.effects('temporal', by=by, effect=effect, show=False, data_only=True).data

    ds = stats.temporal_effects
    if effect is not None:
        ds = ds[[effect]]
    if by != 'contributor':
        ds = ds.groupby('component').sum()
    ds = ds.sum('time')
    if by is None:
        ds = ds.sum('component')
    for var in result.data_vars:
        expected = ds[var].sel({d: result[var][d] for d in result[var].dims if d in ds[var].dims})
        np.testing.assert_allclose(result[var].values, expected.transpose(*result[var].dims).values)


def test_effects_plot_by_time_uses_time_resolved_data(solved_system):
    fs = fx.FlowSystem.from_dataset(solved_system.to_dataset())
    result = fs.stats.plot.effects('temporal', by='time', show=False, data_only=True)
    assert 'time' in result.data.dims
    assert fs.stats._temporal_effects is not None


def test_comparison_temporal_effects_summed(solved_system):
    other = fx.FlowSystem.from_dataset(solved_system.to_dataset())
    comp = fx.Comparison([solved_system, other], names=['a', 'b'])
    summed = comp.stats.temporal_effects_summed
    assert list(summed.case.values) == ['a', 'b']
    xr.testing.assert_allclose(summed.sel(case='a', drop=True), solved_system.stats.temporal_effects_summed)
    assert comp.stats.temporal_effects_summed is summed
