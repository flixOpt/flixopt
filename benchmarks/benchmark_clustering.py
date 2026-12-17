"""Benchmark script for clustering performance.

Times ``transform.cluster()`` and ``transform.apply_clustering()`` on a
FlowSystem with a full year of hourly data, many periods and 100+ time series,
of which only a few are used to find the clustering (``cluster_on``).

Usage:
    python benchmarks/benchmark_clustering.py
    python benchmarks/benchmark_clustering.py --periods 16 --demands 40 --converters 30 --prices 20
"""

import argparse
import time
import warnings

import numpy as np
import pandas as pd
import xarray as xr

import flixopt as fx


def create_flow_system(
    n_periods: int = 16,
    n_demands: int = 40,
    n_converters: int = 30,
    n_prices: int = 20,
    seed: int = 0,
) -> fx.FlowSystem:
    """Create a FlowSystem with 8760 hourly timesteps and many time series.

    Every time series varies along ``time`` and ``period``. The number of
    time-varying inputs is ``n_demands + 2 * n_converters + n_prices``.

    Args:
        n_periods: Number of periods.
        n_demands: Sinks with a fixed relative profile.
        n_converters: Heat pumps with a time-varying COP and relative maximum.
        n_prices: Sources with a time-varying price.
        seed: Random seed.
    """
    rng = np.random.default_rng(seed)
    timesteps = pd.date_range('2030-01-01', periods=8760, freq='h')
    periods = pd.Index(range(2030, 2030 + n_periods), name='period')
    hours = np.arange(len(timesteps))

    def profile(lower: float = 0.2, upper: float = 1.0) -> xr.DataArray:
        daily = 0.3 * np.sin(2 * np.pi * hours / 24 + rng.uniform(0, 2 * np.pi))
        yearly = 0.2 * np.sin(2 * np.pi * hours / 8760 + rng.uniform(0, 2 * np.pi))
        values = (0.5 + daily + yearly)[:, None] * rng.uniform(0.8, 1.2, n_periods)[None, :]
        values = values + rng.normal(0, 0.05, (len(timesteps), n_periods))
        return xr.DataArray(
            np.clip(values, lower, upper),
            dims=['time', 'period'],
            coords={'time': timesteps, 'period': periods},
        )

    # Periods are consecutive years, so the last one weighs 1 (explicit for --periods 1)
    fs = fx.FlowSystem(timesteps, periods=periods, weight_of_last_period=1)
    elements = [
        fx.Bus('Heat'),
        fx.Bus('Elec'),
        fx.Bus('Gas'),
        fx.Effect('costs', '€', is_standard=True, is_objective=True),
    ]
    for i in range(n_demands):
        bus = ['Heat', 'Elec'][i % 2]
        elements.append(
            fx.Sink(f'Demand{i}', inputs=[fx.Flow('Q', bus=bus, fixed_relative_profile=profile(), size=10)])
        )
    for i in range(n_prices):
        bus = ['Gas', 'Elec'][i % 2]
        elements.append(
            fx.Source(f'Grid{i}', outputs=[fx.Flow('P', bus=bus, effects_per_flow_hour=profile(0.1, 1.0) * 100)])
        )
    for i in range(n_converters):
        elements.append(
            fx.linear_converters.HeatPump(
                f'HP{i}',
                cop=profile(0.3, 1.0) * 4,
                electrical_flow=fx.Flow('P', bus='Elec', size=100),
                thermal_flow=fx.Flow('Q', bus='Heat', size=100, relative_maximum=profile(0.5, 1.0)),
            )
        )
    fs.add_elements(*elements)
    return fs


def best_of(func, repeats: int) -> float:
    """Return the fastest of ``repeats`` runs, in seconds."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        func()
        times.append(time.perf_counter() - start)
    return min(times)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--periods', type=int, default=16)
    parser.add_argument('--demands', type=int, default=40)
    parser.add_argument('--converters', type=int, default=30)
    parser.add_argument('--prices', type=int, default=20)
    parser.add_argument('--cluster-on', type=int, default=15, help='Number of profiles to cluster on.')
    parser.add_argument('--n-clusters', type=int, default=12)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()

    warnings.filterwarnings('ignore', category=UserWarning)

    fs = create_flow_system(args.periods, args.demands, args.converters, args.prices)
    ds = fs.to_dataset(include_solution=False)
    time_varying = [name for name in ds.data_vars if 'time' in ds[name].dims]
    cluster_on = [name for name in time_varying if 'fixed_relative_profile' in name][: args.cluster_on]
    print(
        f'8760 h x {args.periods} periods, {len(time_varying)} time series '
        f'({len(ds.data_vars)} variables), cluster_on={len(cluster_on)}, n_clusters={args.n_clusters}'
    )

    def cluster() -> fx.FlowSystem:
        return fs.transform.cluster(n_clusters=args.n_clusters, cluster_duration='1D', cluster_on=cluster_on)

    clustering = cluster().clustering  # also warms up imports and caches
    fs.transform.apply_clustering(clustering)

    t_cluster = best_of(cluster, args.repeats)
    t_apply = best_of(lambda: fs.transform.apply_clustering(clustering), args.repeats)
    print(f'  transform.cluster(cluster_on=...)  {t_cluster:7.2f} s')
    print(f'  transform.apply_clustering(...)    {t_apply:7.2f} s')


if __name__ == '__main__':
    main()
