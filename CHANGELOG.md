# Changelog

This project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Formatting is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/) & [Conventional Commits](https://www.conventionalcommits.org/).
For more details regarding the individual PRs and contributors, please refer to our [GitHub releases](https://github.com/flixOpt/flixopt/releases).

!!! tip

    If upgrading from v5.x, see the [Migration Guide v6](https://flixopt.github.io/flixopt/latest/user-guide/migration-guide-v6/).
    If upgrading from v2.x, see the [v3.0.0 release notes](https://github.com/flixOpt/flixOpt/releases/tag/v3.0.0) and [Migration Guide v3](https://flixopt.github.io/flixopt/latest/user-guide/migration-guide-v3/).

---

## [9.1.2](https://github.com/flixOpt/flixopt/compare/v9.1.1...v9.1.2) (2026-12-17)


### Performance Improvements

* aggregate only time-varying data in apply_clustering ([#793](https://github.com/flixOpt/flixopt/issues/793)) ([8b1ac76](https://github.com/flixOpt/flixopt/commit/8b1ac767704acfc52dbc5e9eb520801bb07f24ed))

## [9.1.1](https://github.com/flixOpt/flixopt/compare/v9.1.0...v9.1.1) (2026-12-09)


### Performance Improvements

* reduce memory held by statistics caches ([#790](https://github.com/flixOpt/flixopt/issues/790)) ([e5f0252](https://github.com/flixOpt/flixopt/commit/e5f0252cc20e6f09d4e9629c059890bcfd750f68))

## [9.1.0](https://github.com/flixOpt/flixopt/compare/v9.0.0...v9.1.0) (2026-10-19)


### Features

* add XpressSolver; fix HighsSolver threads ([#788](https://github.com/flixOpt/flixopt/issues/788)) ([470c9e9](https://github.com/flixOpt/flixopt/commit/470c9e9de3108262b92d3b2b096d7242e552acfc))

## [9.0.0](https://github.com/flixOpt/flixopt/compare/v8.1.0...v9.0.0) (2026-09-08)


### ⚠ BREAKING CHANGES

* clustering weights move from `ClusterConfig(weights={...})` to `transform.cluster(weights={...})`, and `cluster()` arguments after `cluster_duration` are now keyword-only so a positional argument cannot silently bind to the wrong parameter. tsam requirement is now `>= 4.0.0, < 5`.

### Features

* accept a tsam_xarray ClusteringResult in apply_clustering() ([#777](https://github.com/flixOpt/flixopt/issues/777)) ([e33918a](https://github.com/flixOpt/flixopt/commit/e33918adfc37450836d2fd3527c90df14e197fe3))
* bump tsam to 4.0.0 and move clustering weights to a top-level argument ([#766](https://github.com/flixOpt/flixopt/issues/766)) ([83bfdc6](https://github.com/flixOpt/flixopt/commit/83bfdc6511a90921de9c694fa3d8728377f12b68))

## [8.1.0](https://github.com/flixOpt/flixopt/compare/v8.0.1...v8.1.0) (2026-09-03)


### Features

* per-period mandatory investment, fixing transform.fix_sizes() ([#772](https://github.com/flixOpt/flixopt/issues/772)) ([57a7c25](https://github.com/flixOpt/flixopt/commit/57a7c250f43800ef3262dbb74e42acc8622068cc))

## [8.0.1](https://github.com/flixOpt/flixopt/compare/v8.0.0...v8.0.1) (2026-07-27)


### Bug Fixes

* support tsam_xarray 0.6.5 by using cluster_counts ([#761](https://github.com/flixOpt/flixopt/issues/761)) ([21efda9](https://github.com/flixOpt/flixopt/commit/21efda9215527666ec50c3b9b4bd84d6781787f5))

## [8.0.0](https://github.com/flixOpt/flixopt/compare/v7.2.1...v8.0.0) (2026-07-27)

!!! note

    Despite the major version, this release contains **no breaking changes**.
    The clustering format change that justified the bump ([#739](https://github.com/flixOpt/flixopt/issues/739))
    was reverted before release ([#746](https://github.com/flixOpt/flixopt/issues/746)),
    but its `BREAKING CHANGE` footer still drove the version number.
    Serialized clustering is unchanged from 7.2.1, and files written by 6.x -
    which stopped loading under 7.0 - load again as of
    [#757](https://github.com/flixOpt/flixopt/issues/757).

### Bug Fixes

* dimension-aware effect-total consistency check ([#745](https://github.com/flixOpt/flixopt/issues/745)) ([2b2720c](https://github.com/flixOpt/flixopt/commit/2b2720c20b5d19f3935759904f2b9199e466493a))
* load clustered NetCDF files written before flixopt 7.0 ([#757](https://github.com/flixOpt/flixopt/issues/757)) ([f8e53bd](https://github.com/flixOpt/flixopt/commit/f8e53bddcc2c844178ee557ad19568f8886e22af))
* load pre-7.0 clustered NetCDF files with legacy original_data refs ([#742](https://github.com/flixOpt/flixopt/issues/742)) ([6962e5e](https://github.com/flixOpt/flixopt/commit/6962e5e066c2f251ed5768a4804b5fe5185aa689))
* support linopy 0.9.0 ([#758](https://github.com/flixOpt/flixopt/issues/758)) ([051480b](https://github.com/flixOpt/flixopt/commit/051480b9af70933edf6afb24bfeef8e0aa7e0c10))


### Reverts

* drop clustering dim-rename layer via tsam-xarray DimNames ([#739](https://github.com/flixOpt/flixopt/issues/739)) was merged and then reverted ([#746](https://github.com/flixOpt/flixopt/issues/746)) before release, so the serialized clustering format is unchanged from 7.2.1.

## [7.2.1](https://github.com/flixOpt/flixopt/compare/v7.2.0...v7.2.1) (2026-07-21)


### Bug Fixes

* **stats:** threshold not applied along breakdown dimension in plot.effects ([#719](https://github.com/flixOpt/flixopt/issues/719)) ([#720](https://github.com/flixOpt/flixopt/issues/720)) ([49ed538](https://github.com/flixOpt/flixopt/commit/49ed5385d988c6b5e6c11a5550f84fabd9efd3f5))

## [7.2.0](https://github.com/flixOpt/flixopt/compare/v7.1.0...v7.2.0) (2026-07-21)


### Features

* **cluster:** add original-vs-clustered comparison accessors ([#734](https://github.com/flixOpt/flixopt/issues/734)) ([82f2be1](https://github.com/flixOpt/flixopt/commit/82f2be1e85a11009c8460d0b3f3b430d3ed2060d))

## [7.1.0](https://github.com/flixOpt/flixopt/compare/v7.0.0...v7.1.0) (2026-07-13)


### Features

* **cluster:** add cluster_on for true subset clustering ([#724](https://github.com/flixOpt/flixopt/issues/724)) ([8b0c409](https://github.com/flixOpt/flixopt/commit/8b0c409270a6e6fcb409de1959e777e28348d1c1))

## [7.0.0](https://github.com/flixOpt/flixopt/compare/v6.2.1...v7.0.0) (2026-07-07)


### ⚠ BREAKING CHANGES

* migrate clustering from tsam to tsam_xarray ([#654](https://github.com/flixOpt/flixopt/issues/654))

### Code Refactoring

* migrate clustering from tsam to tsam_xarray ([#654](https://github.com/flixOpt/flixopt/issues/654)) ([8c2e3ce](https://github.com/flixOpt/flixopt/commit/8c2e3ce4e53b87fd3eb110da12e84ca774513cc9))

## [6.2.1](https://github.com/flixOpt/flixopt/compare/v6.2.0...v6.2.1) (2026-07-07)


### Bug Fixes

* **transform:** don't force investment when fixing a size of 0 ([#721](https://github.com/flixOpt/flixopt/issues/721)) ([88e2203](https://github.com/flixOpt/flixopt/commit/88e2203660ac28772d7aa49f9470aa86f3ce0a8c))

## [6.2.0](https://github.com/flixOpt/flixopt/compare/v6.1.6...v6.2.0) (2026-06-16)


### Features

* **tutorials:** ship tutorial data + downloadable example systems ([#706](https://github.com/flixOpt/flixopt/issues/706)) ([c9652bc](https://github.com/flixOpt/flixopt/commit/c9652bc12be75cf6cca91cb2324914f69e3f199d))

## [6.1.6](https://github.com/flixOpt/flixopt/compare/v6.1.5...v6.1.6) (2026-06-14)


### Bug Fixes

* normalize clustered solution dim order to (cluster, time) ([#704](https://github.com/flixOpt/flixopt/issues/704)) ([792bb4d](https://github.com/flixOpt/flixopt/commit/792bb4d5e8a26fc5ca7c545157a93e345e2ea0ce))

## [6.1.5](https://github.com/flixOpt/flixopt/compare/v6.1.4...v6.1.5) (2026-06-01)


### Bug Fixes

* **docs:** remove malicious polyfill.io script reference ([#693](https://github.com/flixOpt/flixopt/issues/693)) ([a825371](https://github.com/flixOpt/flixopt/commit/a82537115059c5d16fef8cbc35d3ce33e9feb391))
* preserve per-period sizes in transform.fix_sizes() for multi-period models ([#696](https://github.com/flixOpt/flixopt/issues/696)) ([54cc04a](https://github.com/flixOpt/flixopt/commit/54cc04a5c0eb48c7472f8850b94249209177e8d7)), closes [#695](https://github.com/flixOpt/flixopt/issues/695)

## [6.1.4](https://github.com/flixOpt/flixopt/compare/v6.1.3...v6.1.4) (2026-05-29)


### Bug Fixes

* stop using deprecated tsam ClusterConfig(weights=) API ([#689](https://github.com/flixOpt/flixopt/issues/689)) ([54ff8e6](https://github.com/flixOpt/flixopt/commit/54ff8e63a97ea617638c40392f00ba816c4aca39))

## [6.1.3](https://github.com/flixOpt/flixopt/compare/v6.1.2...v6.1.3) (2026-05-27)


### Bug Fixes

* exclude highspy 1.14.0 (closes [#685](https://github.com/flixOpt/flixopt/issues/685)) ([#686](https://github.com/flixOpt/flixopt/issues/686)) ([251e5d4](https://github.com/flixOpt/flixopt/commit/251e5d49f3eb4e93c46b8d9461c00ad369864f6b))

## [6.1.2](https://github.com/flixOpt/flixopt/compare/v6.1.1...v6.1.2) (2026-03-30)


### Bug Fixes

* allow expand() on clustered FlowSystem without a solution ([#646](https://github.com/flixOpt/flixopt/issues/646)) ([2d4a507](https://github.com/flixOpt/flixopt/commit/2d4a507265413f5a10c917fb67fab650e8b97132))

## [6.1.1](https://github.com/flixOpt/flixopt/compare/v6.1.0...v6.1.1) (2026-03-24)


### Bug Fixes

* filter user-provided clustering weights to available columns ([#625](https://github.com/flixOpt/flixopt/issues/625)) ([ae6b099](https://github.com/flixOpt/flixopt/commit/ae6b099dcbc579656525548c96a6110bd9cda477))
* validate user-provided clustering weight keys ([#627](https://github.com/flixOpt/flixopt/issues/627)) ([4cba143](https://github.com/flixOpt/flixopt/commit/4cba1438b58b8b0e89b11b0ca5120f4484686983))

---

## [6.1.0](https://github.com/flixOpt/flixopt/compare/v6.0.2...v6.1.0) - 2026-03-17

**Summary**: Adds solver log capture through the Python logging system, exposes `progress` and `log_fn` parameters on solve/optimize, and fixes `cluster_weight` loss during NetCDF roundtrip.

### Added

- **Solver log capture**: New `CONFIG.Solving.capture_solver_log` option routes solver output (HiGHS, Gurobi, etc.) through the `flixopt.solver` Python logger at INFO level. This allows capturing solver output in any Python log handler (console, file, or both) and filtering it independently from flixopt application logs. Enabled automatically by `CONFIG.debug()`, `CONFIG.exploring()`, `CONFIG.production()`, and `CONFIG.notebook()` presets. ([#606](https://github.com/flixOpt/flixopt/pull/606))
- **`progress` parameter**: `solve()`, `optimize()`, and `rolling_horizon()` now accept a `progress` parameter (default `True`) to control the tqdm progress bar independently of CONFIG settings.
- **`log_fn` parameter**: `solve()` now accepts a `log_fn` parameter to persist the solver log to a file.

### Changed

- **Presets**: `CONFIG.debug()` and `CONFIG.exploring()` now set `log_to_console=False` (solver output is routed through the Python logger instead of native console output).
- **`CONFIG.Solving.log_to_console`** now exclusively controls the solver's native console output. It no longer affects the tqdm progress bar (use the `progress` parameter instead).

### Bug Fixes

- **Clustering IO**: `cluster_weight` is now preserved during NetCDF roundtrip for manually constructed clustered FlowSystems (i.e. `FlowSystem(..., clusters=..., cluster_weight=...)`). Previously, `cluster_weight` was silently dropped to `None` during `save->reload->solve`, causing incorrect objective values. Systems created via `.transform.cluster()` were not affected.

### Dependencies

- **tsam**: Updated bounds to `>= 3.1.2, < 4` (was `>= 3.0.0, < 4, != 3.1.0`). tsam 3.0.0 and 3.1.0 were yanked from PyPI. Dev pin updated from `3.0.0` to `3.1.2`.

### Development

- **New `test_math/` test suite**: Comprehensive mathematical correctness tests with exact, hand-calculated assertions. Each test runs in 3 IO modes (solve, save→reload→solve, solve→save→reload) via the `optimize` fixture:
    - `test_flow.py` — flow bounds, merit order, relative min/max, on/off hours
    - `test_flow_invest.py` — investment sizing, fixed-size, optional invest, piecewise invest
    - `test_flow_status.py` — startup costs, switch-on/off constraints, status penalties
    - `test_bus.py` — bus balance, excess/shortage penalties
    - `test_effects.py` — effect aggregation, periodic/temporal effects, multi-effect objectives
    - `test_components.py` — SourceAndSink, converters, links, combined heat-and-power
    - `test_conversion.py` — linear converter balance, multi-input/output, efficiency
    - `test_piecewise.py` — piecewise-linear efficiency, segment selection
    - `test_storage.py` — charge/discharge, SOC tracking, final charge state, losses
    - `test_multi_period.py` — period weights, invest across periods
    - `test_scenarios.py` — scenario weights, scenario-independent flows
    - `test_clustering.py` — exact per-timestep flow_rates, effects, and charge_state in clustered systems (incl. non-equal cluster weights to cover IO roundtrip)
    - `test_validation.py` — plausibility checks and error messages

---

## [6.0.2](https://github.com/flixOpt/flixopt/compare/v6.0.1...v6.0.2) - 2026-02-05

**Summary**: Patch release which improves `Comparison` coordinate handling.

### Bug Fixes

- **Comparison Coordinates**: Fixed `component` coordinate becoming `(case, contributor)` shaped after concatenation in `Comparison` class. Non-index coordinates are now properly merged before concat in `solution`, `inputs`, and all statistics properties. Added warning when coordinate mappings conflict (#599)

### Documentation

- **Docs Workflow**: Added `workflow_dispatch` inputs for manual docs deployment with version selection (#599)

### Development

- Updated dev dependencies to newer versions
---

## [6.0.1](https://github.com/flixOpt/flixopt/compare/v6.0.0...v6.0.1) - 2026-02-04

**Summary**: Bugfix release addressing clustering issues with multi-period systems and ExtremeConfig.

### Bug Fixes

- **Multi-period clustering with ExtremeConfig** - Fixed `ValueError: cannot reshape array` when clustering multi-period or multi-scenario systems with `ExtremeConfig`. The fix uses pandas `.unstack()` instead of manual reshape for robustness.
- **Consistent cluster count validation** - Added validation to detect inconsistent cluster counts across periods/scenarios, providing clear error messages.

### Breaking Changes

- **ExtremeConfig method restriction for multi-period systems** - When using `ExtremeConfig` with multi-period or multi-scenario systems, only `method='replace'` is now allowed. Using `method='new_cluster'` or `method='append'` will raise a `ValueError`. This works around a tsam bug where these methods can produce inconsistent cluster counts across slices.

### Dependencies

- Excluded tsam 3.1.0 from compatible versions due to clustering bug.

---

## [6.0.0](https://github.com/flixOpt/flixopt/compare/v5.0.4...v6.0.0) - 2026-02-03

**Summary**: Major release featuring tsam v3 migration, complete rewrite of the clustering/aggregation system, 2-3x faster I/O for large systems, new `plotly` plotting accessor, FlowSystem comparison tools, and removal of deprecated v5.0 classes.

!!! warning "Breaking Changes"
    This release removes `ClusteredOptimization` and `ClusteringParameters` which were deprecated in v5.0.0. Use `flow_system.transform.cluster()` instead. See [Migration](#migration-from-clusteredoptimization) below.

    The clustering API now uses tsam v3's configuration objects (`ClusterConfig`, `ExtremeConfig`) instead of individual parameters. See [tsam v3 Migration](#tsam-v3-migration) below.

### Key Features

- **tsam v3 Migration** (#584) - Updated to tsam 3.0+ with new configuration-based API
- **Clustering/Aggregation Rework** (#549, #552, #584) - Complete rewrite with tsam integration, inter-cluster storage linking, segmentation support, and 4 storage modes
- **I/O Performance** (#584) - 2-3x faster NetCDF I/O for large systems via variable stacking
- **plotly Plotting Accessor** (#548) - Universal xarray plotting with automatic faceting
- **Comparison Module** (#550) - Compare multiple FlowSystems side-by-side
- **Improved Notebooks** (#542, #551) - Better tutorial data and faster CI execution

### Added

#### Time-Series Clustering (#549, #552, #584)

Reduce large time series to representative typical periods for faster investment optimization, then expand results back to full resolution.

```python
from tsam import ClusterConfig, ExtremeConfig

# Stage 1: Cluster and optimize (fast sizing)
fs_clustered = flow_system.transform.cluster(
    n_clusters=12,                    # 12 typical days from a year
    cluster_duration='1D',            # Each cluster represents one day
    cluster=ClusterConfig(method='hierarchical'),
    extremes=ExtremeConfig(method='new_cluster', max_value=['HeatDemand(Q)|fixed_relative_profile']),
)
fs_clustered.optimize(solver)

# Stage 2: Expand back to full resolution
fs_expanded = fs_clustered.transform.expand()
```

**Storage Modes for Clustering**: Control how storage behaves across clustered periods via `Storage(cluster_mode=...)`:

| Mode | Description | Use Case |
|------|-------------|----------|
| `'intercluster_cyclic'` | Links storage across clusters + yearly cyclic (default) | Seasonal storage with yearly optimization |
| `'intercluster'` | Links storage across clusters, free start/end | Multi-year optimization without cyclic constraint |
| `'cyclic'` | Each cluster independent, but cyclic (start = end) | Daily storage only, ignores seasonal patterns |
| `'independent'` | Each cluster fully independent, free start/end | Fastest solve, no long-term storage value |

**Clustering Parameters**:

| Parameter | Description |
|-----------|-------------|
| `n_clusters` | Number of representative periods to create |
| `cluster_duration` | Duration of each cluster (e.g., `'1D'`, `'24h'`, or hours as float) |
| `weights` | Dict mapping variable names to importance weights for clustering |
| `cluster` | `ClusterConfig` object for clustering algorithm settings (method, representation, etc.) |
| `extremes` | `ExtremeConfig` object for peak/valley preservation settings |
| `predef_cluster_assignments` | Predefined cluster assignment for reproducibility |
| `**tsam_kwargs` | Additional arguments passed to tsam |

See [tsam documentation](https://tsam.readthedocs.io/) for `ClusterConfig` and `ExtremeConfig` options.

**Key Features**:

- **Inter-cluster storage linking**: For `'intercluster'` and `'intercluster_cyclic'` modes, a `SOC_boundary` variable tracks absolute state-of-charge at period boundaries, enabling accurate seasonal storage modeling
- **Self-discharge decay**: Storage losses are correctly applied during solution expansion using the formula: `actual_SOC(t) = SOC_boundary × (1 - loss)^t + ΔE(t)`
- **Multi-dimensional support**: Works with periods, scenarios, and clusters dimensions simultaneously
- **Solution expansion**: `transform.expand()` maps clustered results back to original timesteps with proper storage state reconstruction
- **Clustering IO**: Save and load clustered FlowSystems with full state preservation via `to_netcdf()` / `from_netcdf()`

**Example: Seasonal Storage with Clustering**:

```python
# Configure storage for seasonal behavior
storage = fx.Storage(
    'SeasonalPit',
    capacity_in_flow_hours=5000,
    cluster_mode='intercluster_cyclic',  # Enable seasonal storage in clustering
    relative_loss_per_hour=0.0001,       # Small self-discharge
    ...
)

# Cluster, optimize, and expand
fs_clustered = flow_system.transform.cluster(n_clusters=12, cluster_duration='1D')
fs_clustered.optimize(solver)
fs_expanded = fs_clustered.transform.expand()

# Full-resolution charge state now available
charge_state = fs_expanded.solution['SeasonalPit|charge_state']
```

!!! tip "Choosing the Right Storage Mode"
    Use `'intercluster_cyclic'` (default) for seasonal storage like pit storage or underground thermal storage.
    Use `'cyclic'` for short-term storage like batteries or hot water tanks where only daily patterns matter.
    Use `'independent'` for quick estimates when storage behavior isn't critical.

#### Time-Series Segmentation (#584)

New `transform.segment()` method for piecewise-constant time-series approximation. Useful for reducing problem size while preserving temporal structure:

```python
# Segment time series into 24 segments per day
fs_segmented = flow_system.transform.segment(
    segment_duration='1D',
    n_segments=24,
)
fs_segmented.optimize(solver)
fs_expanded = fs_segmented.transform.expand()
```

#### I/O Performance Improvements (#584)

- **Variable stacking**: 2-3x faster NetCDF I/O for large systems by grouping variables with same dimensions
- **Fast DataArray construction**: Bypasses slow xarray internals (~15x faster per variable)
- **Version tracking**: Datasets now include `flixopt_version` attribute for compatibility checking

```python
# Version is automatically stored
ds = flow_system.to_dataset()
print(ds.attrs['flixopt_version'])  # e.g., '6.0.0'
```

#### Plotly Accessor (#548)

New global xarray accessors for universal plotting with automatic faceting and smart dimension handling. Works on any xarray Dataset, not just flixopt results.

```python
import flixopt as fx  # Registers accessors automatically

# Plot any xarray Dataset with automatic faceting
dataset.plotly.bar(x='component')
dataset.plotly.area(x='time')
dataset.plotly.imshow(x='time', y='component')
dataset.plotly.line(x='time', facet_col='scenario')

# DataArray support
data_array.plotly.line()

# Statistics transformations
dataset.fxstats.to_duration_curve()
```

**Available Plot Methods**:

| Method | Description |
|--------|-------------|
| `.plotly.bar()` | Bar charts (use `barmode='group'` or `'relative'` for stacked) |
| `.plotly.line()` | Line charts with faceting |
| `.plotly.area()` | Stacked area charts |
| `.plotly.imshow()` | Heatmap visualizations |
| `.plotly.scatter()` | Scatter plots |
| `.plotly.pie()` | Pie charts with faceting |
| `.fxstats.to_duration_curve()` | Transform to duration curve format |

**Key Features**:

- **Auto-faceting**: Automatically assigns extra dimensions (period, scenario, cluster) to `facet_col`, `facet_row`, or `animation_frame`
- **Smart x-axis**: Intelligently selects x dimension based on priority (time > duration > period > scenario)
- **Universal**: Works on any xarray Dataset/DataArray, not limited to flixopt
- **Configurable**: Customize via `CONFIG.Plotting` (colorscales, facet columns, line shapes)

#### FlowSystem Comparison (#550)

New `Comparison` class for comparing multiple FlowSystems side-by-side:

```python
# Compare systems (uses FlowSystem.name by default)
comp = fx.Comparison([fs_base, fs_modified])

# Or with custom names
comp = fx.Comparison([fs1, fs2, fs3], names=['baseline', 'low_cost', 'high_eff'])

# Side-by-side plots (auto-facets by 'case' dimension)
comp.stats.plot.balance('Heat')
comp.stats.flow_rates.plotly.line()

# Access combined data with 'case' dimension
comp.solution  # xr.Dataset
comp.stats.flow_rates  # xr.Dataset

# Compute differences relative to a reference case
comp.diff()  # vs first case
comp.diff('baseline')  # vs named case
```

- Concatenates solutions and statistics from multiple FlowSystems with a `'case'` dimension
- Mirrors all `StatisticsAccessor` properties (`flow_rates`, `flow_hours`, `sizes`, `charge_states`, `temporal_effects`, `periodic_effects`, `total_effects`)
- Mirrors all `StatisticsPlotAccessor` methods (`balance`, `carrier_balance`, `flows`, `sizes`, `duration_curve`, `effects`, `charge_states`, `heatmap`, `storage`)
- Existing plotting infrastructure automatically handles faceting by `'case'`

#### Component Color Parameter (#585)

All component classes now accept a `color` parameter for visualization customization:

```python
# Set color at instantiation
boiler = fx.Boiler('Boiler', ..., color='#D35400')
storage = fx.Storage('Battery', ..., color='green')

# Bulk assignment via topology accessor
flow_system.topology.set_component_colors({'Boiler': 'red', 'CHP': 'blue'})
flow_system.topology.set_component_colors({'Oranges': ['Solar1', 'Solar2']})  # Colorscale
flow_system.topology.set_component_colors('turbo', overwrite=False)  # Only unset colors
```

#### FlowContainer for Component Flows (#587)

`Component.inputs`, `Component.outputs`, and `Component.flows` now use `FlowContainer` (dict-like) with dual access by index or label: `inputs[0]` or `inputs['Q_th']`.

#### `before_solve` Callback

New callback parameter for `optimize()` and `rolling_horizon()` allows adding custom constraints before solving:

```python
def add_constraints(fs):
    model = fs.model
    boiler = model.variables['Boiler(Q_th)|flow_rate']
    model.add_constraints(boiler >= 10, name='min_boiler')

flow_system.optimize(solver, before_solve=add_constraints)

# Works with rolling_horizon too
flow_system.optimize.rolling_horizon(
    solver,
    horizon=168,
    before_solve=add_constraints
)
```

#### `cluster_mode` for StatusParameters

New parameter to control status behavior at cluster boundaries:

```python
fx.StatusParameters(
    ...,
    cluster_mode='relaxed',  # Default: no constraint at boundaries, prevents phantom startups
    # cluster_mode='cyclic',  # Each cluster's final status equals its initial status
)
```

#### Comparison Class Enhancements

- **`Comparison.inputs`**: Compare inputs across FlowSystems for easy side-by-side input parameter comparison
- **`data_only` parameter**: Get data without generating plots in Comparison methods
- **`threshold` parameter**: Filter small values when comparing

#### Plotting Enhancements

- **`threshold` parameter**: Added to all plotting methods to filter values below a threshold (default: `1e-5`)
- **`round_decimals` parameter**: Control decimal precision in `balance()`, `carrier_balance()`, and `storage()` plots
- **`flow_colors` property**: Map flows to their component's colors for consistent visualization

#### `FlowSystem.from_old_dataset()`

New method for loading datasets saved with older flixopt versions:

```python
fs = fx.FlowSystem.from_old_dataset(old_dataset)
```

### Breaking Changes

#### tsam v3 Migration

The clustering API now uses tsam v3's configuration objects instead of individual parameters:

```python
# Old API (v5.x with tsam 2.x)
fs.transform.cluster(
    n_clusters=8,
    cluster_method='hierarchical',
    time_series_for_high_peaks=['demand'],
)

# New API (v6.x with tsam 3.x)
from tsam import ClusterConfig, ExtremeConfig

fs.transform.cluster(
    n_clusters=8,
    cluster=ClusterConfig(method='hierarchical'),
    extremes=ExtremeConfig(method='new_cluster', max_value=['demand']),
)
```

**Parameter mapping:**

| Old Parameter | New Parameter |
|--------------|---------------|
| `cluster_method` | `cluster=ClusterConfig(method=...)` |
| `representation_method` | `cluster=ClusterConfig(representation=...)` |
| `time_series_for_high_peaks` | `extremes=ExtremeConfig(max_value=[...])` |
| `time_series_for_low_peaks` | `extremes=ExtremeConfig(min_value=[...])` |
| `extreme_period_method` | `extremes=ExtremeConfig(method=...)` |
| `predef_cluster_order` | `predef_cluster_assignments` |

#### Other Breaking Changes

- `FlowSystem.scenario_weights` are now always normalized to sum to 1 when set (including after `.sel()` subsetting)
- `Component.inputs`/`outputs` and `Bus.inputs`/`outputs` are now `FlowContainer` (dict-like). Use `.values()` to iterate flows.

### Changed

- `FlowSystem.weights` returns `dict[str, xr.DataArray]` (unit weights instead of `1.0` float fallback)
- `FlowSystemDimensions` type now includes `'cluster'`
- `stats.plot.balance()`, `carrier_balance()`, and `storage()` now use `xarray_plotly.fast_bar()` internally (styled stacked areas for better performance)
- `stats.plot.carrier_balance()` now combines inputs and outputs to show net flow per component, and aggregates per component by default

### Deprecated

The following items are deprecated and will be removed in **v7.0.0**:

**Accessor renamed:**

- `flow_system.statistics` → Use `flow_system.stats` (shorter, more convenient)

**Classes** (use FlowSystem methods instead):

- `Optimization` class → Use `flow_system.optimize(solver)`
- `SegmentedOptimization` class → Use `flow_system.optimize.rolling_horizon()`
- `Results` class → Use `flow_system.solution` and `flow_system.stats`
- `SegmentedResults` class → Use segment FlowSystems directly

**FlowSystem methods** (use `transform` or `topology` accessor instead):

- `flow_system.sel()` → Use `flow_system.transform.sel()`
- `flow_system.isel()` → Use `flow_system.transform.isel()`
- `flow_system.resample()` → Use `flow_system.transform.resample()`
- `flow_system.plot_network()` → Use `flow_system.topology.plot()`
- `flow_system.start_network_app()` → Use `flow_system.topology.start_app()`
- `flow_system.stop_network_app()` → Use `flow_system.topology.stop_app()`
- `flow_system.network_infos()` → Use `flow_system.topology.infos()`

**Parameters:**

- `normalize_weights` parameter in `create_model()`, `build_model()`, `optimize()`

**Topology method name simplifications** (old names still work with deprecation warnings, removal in v7.0.0):

| Old (v5.x) | New (v6.0.0) |
|------------|--------------|
| `topology.plot_network()` | `topology.plot()` |
| `topology.start_network_app()` | `topology.start_app()` |
| `topology.stop_network_app()` | `topology.stop_app()` |
| `topology.network_infos()` | `topology.infos()` |

Note: `topology.plot()` now renders a Sankey diagram. The old PyVis visualization is available via `topology.plot_legacy()`.

### Removed

**Clustering classes removed** (deprecated in v5.0.0):

- `ClusteredOptimization` class - Use `flow_system.transform.cluster()` then `optimize()`
- `ClusteringParameters` class - Parameters are now passed directly to `transform.cluster()`
- `flixopt/clustering.py` module - Restructured to `flixopt/clustering/` package with new classes

#### Migration from ClusteredOptimization

=== "v5.x (Old - No longer works)"
    ```python
    from flixopt import ClusteredOptimization, ClusteringParameters

    params = ClusteringParameters(hours_per_period=24, nr_of_periods=8)
    calc = ClusteredOptimization('model', flow_system, params)
    calc.do_modeling_and_solve(solver)
    results = calc.results
    ```

=== "v6.0.0 (New)"
    ```python
    # Cluster using transform accessor
    fs_clustered = flow_system.transform.cluster(
        n_clusters=8,           # was: nr_of_periods
        cluster_duration='1D',  # was: hours_per_period=24
    )
    fs_clustered.optimize(solver)

    # Results on the clustered FlowSystem
    costs = fs_clustered.solution['costs'].item()

    # Expand back to full resolution if needed
    fs_expanded = fs_clustered.transform.expand()
    ```

### Bug Fixes

- `temporal_weight` and `sum_temporal()` now use consistent implementation
- `FlowSystem.from_old_results()` now sets `previous_flow_rate=0` for flows of components with `status_parameters`, fixing startup cost calculation mismatch when re-optimizing migrated v4 results

### Documentation

**New Documentation Pages:**

- [Time-Series Clustering Guide](https://flixopt.github.io/flixopt/latest/user-guide/optimization/clustering/) - Comprehensive guide to clustering workflows
- Cluster architecture design documentation (`docs/design/cluster_architecture.md`)

**New Jupyter Notebooks** (#542):

- **08c-clustering.ipynb** - Introduction to time-series clustering
- **08c2-clustering-storage-modes.ipynb** - Comparison of all 4 storage cluster modes
- **08d-clustering-multiperiod.ipynb** - Clustering with periods and scenarios
- **08e-clustering-internals.ipynb** - Understanding clustering internals

**Improved Tutorials:**

- Added `tutorial_data.py` helper module for cleaner notebook examples
- Updated all existing notebooks to use new clustering and plotting APIs

### Development

**CI Improvements** (#551):

- Speedup notebook execution in documentation builds

**New Test Suites for Clustering**:

- `TestStorageClusterModes`: Tests for all 4 storage `cluster_mode` options
- `TestInterclusterStorageLinking`: Tests for `SOC_boundary` variable and expansion logic
- `TestMultiPeriodClustering`: Tests for clustering with periods and scenarios dimensions
- `TestPeakSelection`: Tests for `time_series_for_high_peaks` and `time_series_for_low_peaks` parameters

**New Test Suites for Other Features**:

- `test_clustering_io.py` - Tests for clustering serialization roundtrip
- `test_sel_isel_single_selection.py` - Tests for transform selection methods

---

## [5.0.4] - 2026-01-05

**Summary**: Dependency updates.

### Bug Fixes

- Fixed netcdf dependency

### Dependencies

- **tsam**: Updated from `>= 2.3.1, < 3` to `>= 3.0.0, < 4` (#584)
- Updated `mkdocs-material` to v9.7.1
- Updated `mkdocstrings-python` to v1.19.0
- Updated `ruff` to v0.14.10
- Updated `pymdown-extensions` to v10.19.1
- Updated `werkzeug` to v3.1.4

### Development

- Updated `actions/checkout` action to v6

---

## [5.0.3] - 2025-12-18

**Summary**: Cleaner notebook outputs and improved `CONFIG.notebook()` preset.

### Changed

- `CONFIG.notebook()` now suppresses linopy progress bars via `progress=False` in solve calls
- Downgraded "FlowSystem not connected" message from WARNING to INFO (auto-connects anyway)

### Bug Fixes

- Fixed notebooks triggering unnecessary warnings (removed `relative_minimum` without `status_parameters`)

### Documentation

- Consolidated verbose print statements into concise single-line summaries across all tutorial notebooks
- Added output suppression (`;`) to `optimize()` calls for cleaner cell output
- Fixed notebook 07 parameters so CHP investment produces interesting results (was 0 kW, now 100 kW)

---

## [5.0.2] - 2025-12-17

### Changed

- `statistics.plot.effects()` now defaults to `by=None` for aggregated totals; use `by='component'` for the previous behavior

---

## [5.0.1] - 2025-12-17

### Development

- Fixed docs deployment in CI workflow

---

## [5.0.0] - 2025-12-16

**Summary**: This is a major release that introduces the new **FlowSystem-centric API**, dramatically simplifying workflows by integrating optimization, results access, and visualization directly into the FlowSystem object. This release also completes the terminology standardization (OnOff → Status) and **deprecates the old Optimization/Results workflow** (to be removed in v6.0.0).

!!! tip "Migration Guide"

    See the [Migration Guide v5](https://flixopt.github.io/flixopt/latest/user-guide/migration-guide-v5/) for step-by-step upgrade instructions.

### Added

**FlowSystem-Centric Architecture**: The FlowSystem is now the central hub for all operations:

```python
import flixopt as fx

# Create and configure your system
flow_system = fx.FlowSystem(timesteps)
flow_system.add_elements(boiler, heat_bus, costs)

# Optimize directly on FlowSystem
flow_system.optimize(fx.solvers.HighsSolver())

# Access results via solution Dataset
total_costs = flow_system.solution['costs'].item()
flow_rate = flow_system.solution['Boiler(Q_th)|flow_rate'].values

# Plot with new accessor API
flow_system.statistics.plot.balance('HeatBus')
flow_system.statistics.plot.sankey.flows()
```

**New Accessor-Based API**: Four accessor patterns provide organized, discoverable interfaces:

| Accessor | Purpose | Example |
|----------|---------|---------|
| `flow_system.statistics` | Data access (flow rates, sizes, effects) | `flow_system.statistics.flow_rates` |
| `flow_system.statistics.plot` | Visualization methods | `flow_system.statistics.plot.balance('Bus')` |
| `flow_system.transform` | FlowSystem transformations | `flow_system.transform.cluster(params)` |
| `flow_system.topology` | Network structure & visualization | `flow_system.topology.plot_network()` |

**Statistics Accessor**: Access aggregated results data with clean, consistent naming:

```python
stats = flow_system.statistics

# Flow data (clean labels, no |flow_rate suffix needed)
stats.flow_rates['Boiler(Q_th)']
stats.flow_hours['Boiler(Q_th)']
stats.sizes['Boiler(Q_th)']
stats.charge_states['Battery']

# Effect breakdown by contributor
stats.temporal_effects['costs']   # Per timestep, per contributor
stats.periodic_effects['costs']   # Investment costs per contributor
stats.total_effects['costs']      # Total per contributor
```

**Comprehensive Plotting API**: All plots return `PlotResult` objects with chainable methods:

```python
# Balance plots for buses and components
flow_system.statistics.plot.balance('ElectricityBus')
flow_system.statistics.plot.balance('Boiler', mode='area')

# Storage visualization with charge state
flow_system.statistics.plot.storage('Battery')

# Heatmaps with automatic time reshaping
flow_system.statistics.plot.heatmap('Boiler(Q_th)|flow_rate', reshape=('D', 'h'))

# Flow-based Sankey diagrams
flow_system.statistics.plot.sankey.flows()
flow_system.statistics.plot.sankey.flows(select={'bus': 'ElectricityBus'})

# Effect contribution Sankey
flow_system.statistics.plot.sankey.effects('costs')

# Method chaining for customization and export
flow_system.statistics.plot.balance('Bus') \
    .update(title='Custom Title', height=600) \
    .to_html('plot.html') \
    .to_csv('data.csv') \
    .show()
```

**Carrier Management**: New `Carrier` class for consistent styling across visualizations:

```python
# Define custom carriers
electricity = fx.Carrier('electricity', '#FFD700', 'kW', 'Electrical power')
district_heat = fx.Carrier('district_heat', '#FF6B6B', 'kW_th')

# Register with FlowSystem
flow_system.add_carrier(electricity)

# Use with buses (reference by name)
elec_bus = fx.Bus('MainGrid', carrier='electricity')

# Or use predefined carriers from CONFIG
fx.CONFIG.Carriers.electricity
fx.CONFIG.Carriers.heat
```

**Transform Accessor**: Transformations that create new FlowSystem instances:

```python
# Time selection and resampling
fs_subset = flow_system.transform.sel(time=slice('2023-01-01', '2023-06-30'))
fs_resampled = flow_system.transform.resample(time='4h', method='mean')

# Clustered optimization
params = fx.ClusteringParameters(hours_per_period=24, nr_of_periods=8)
clustered_fs = flow_system.transform.cluster(params)
clustered_fs.optimize(solver)
```

**Rolling Horizon Optimization**: Decompose large operational problems into sequential segments:

```python
# Solve with rolling horizon
segments = flow_system.optimize.rolling_horizon(
    solver,
    horizon=192,    # Timesteps per segment
    overlap=48,     # Lookahead for storage optimization
)

# Combined solution available on original FlowSystem
total_cost = flow_system.solution['costs'].item()

# Individual segments also available
for seg in segments:
    print(seg.solution['costs'].item())
```

**Solution Persistence**: FlowSystem now stores and persists solutions:

```python
# Optimize and save with solution
flow_system.optimize(solver)
flow_system.to_netcdf('results/my_model.nc4')

# Load FlowSystem with solution intact
loaded_fs = fx.FlowSystem.from_netcdf('results/my_model.nc4')
print(loaded_fs.solution['costs'].item())  # Solution is available!
```

**Migration Helper for Old Results** (deprecated, temporary):

```python
# Migrate old result files to new FlowSystem format
fs = fx.FlowSystem.from_old_results('results_folder', 'my_model')
# Or convert Results object directly
fs = results.convert_to_flow_system()
```

**FlowSystem Locking**: FlowSystem automatically locks after optimization to prevent accidental modifications:

```python
flow_system.optimize(solver)

# This would raise an error:
# flow_system.add_elements(new_component)  # Locked!

# Call reset() to unlock for modifications
flow_system.reset()
flow_system.add_elements(new_component)  # Now works
```

**NetCDF Improvements**:
- Default compression level 5 for smaller files
- `overwrite=False` parameter to prevent accidental overwrites
- Solution data included in FlowSystem NetCDF files
- Automatic name assignment from filename

**PlotResult Class**: All plotting methods return a `PlotResult` object containing both:
- `data`: An xarray Dataset with the prepared data
- `figure`: A Plotly Figure object

**Component color parameter**: Components now accept a `color` parameter for consistent visualization styling.

### Breaking Changes

**Renamed `OnOffParameters` → `StatusParameters`**: Complete terminology update to align with industry standards (PyPSA, unit commitment). Old NetCDF files with `OnOffParameters` are automatically converted on load.

| Old Term | New Term |
|----------|----------|
| `OnOffParameters` | `StatusParameters` |
| `on_off_parameters` | `status_parameters` |
| `on` variable | `status` |
| `switch_on` | `startup` |
| `switch_off` | `shutdown` |
| `switch_on_nr` | `startup_count` |
| `on_hours_total` | `active_hours` |
| `consecutive_on_hours` | `uptime` |
| `consecutive_off_hours` | `downtime` |
| `effects_per_switch_on` | `effects_per_startup` |
| `effects_per_running_hour` | `effects_per_active_hour` |
| `consecutive_on_hours_min` | `min_uptime` |
| `consecutive_on_hours_max` | `max_uptime` |
| `consecutive_off_hours_min` | `min_downtime` |
| `consecutive_off_hours_max` | `max_downtime` |
| `switch_on_total_max` | `startup_limit` |
| `force_switch_on` | `force_startup_tracking` |
| `on_hours_min` | `active_hours_min` |
| `on_hours_max` | `active_hours_max` |

**Bus imbalance terminology and default changed**:
- `excess_penalty_per_flow_hour` → `imbalance_penalty_per_flow_hour`
- Default changed from `1e5` to `None` (strict balance)
- `with_excess` → `allows_imbalance`
- `excess_input` → `virtual_supply`
- `excess_output` → `virtual_demand`

**Storage charge_state changes**:
- `charge_state` no longer has an extra timestep
- Final charge state is now a separate variable: `charge_state|final`

**Effect.description** now defaults to `''` (empty string) instead of `None`.

**Stricter I/O**: NetCDF loading is stricter to prevent silent errors. Missing or corrupted data now raises explicit errors.

**Validation**: Component with `status_parameters` now validates that all flows have sizes (required for big-M constraints).

### Changed

- Renamed `BusModel.excess_input` → `virtual_supply` and `BusModel.excess_output` → `virtual_demand` for clearer semantics
- Renamed `Bus.excess_penalty_per_flow_hour` → `imbalance_penalty_per_flow_hour`
- Renamed `Bus.with_excess` → `allows_imbalance`

### Deprecated

All deprecated items will be removed in v6.0.0.

**Old Optimization Workflow** - Use FlowSystem methods instead:

```python
# Old (deprecated, still works with warning)
optimization = fx.Optimization('model', flow_system)
optimization.do_modeling()
optimization.solve(solver)
results = optimization.results
costs = results.model['costs'].solution.item()

# New (recommended)
flow_system.optimize(solver)
costs = flow_system.solution['costs'].item()
```

**Classes deprecated:**
- `Optimization` → Use `flow_system.optimize(solver)`
- `ClusteredOptimization` → Use `flow_system.transform.cluster()` then `optimize()`
- `SegmentedOptimization` → Use `flow_system.optimize.rolling_horizon()`
- `Results` → Use `flow_system.solution` and `flow_system.statistics`
- `SegmentedResults` → Use segment FlowSystems directly

**FlowSystem methods deprecated:**
- `flow_system.sel()` → Use `flow_system.transform.sel()`
- `flow_system.isel()` → Use `flow_system.transform.isel()`
- `flow_system.resample()` → Use `flow_system.transform.resample()`
- `flow_system.plot_network()` → Use `flow_system.topology.plot_network()`
- `flow_system.start_network_app()` → Use `flow_system.topology.start_network_app()`
- `flow_system.stop_network_app()` → Use `flow_system.topology.stop_network_app()`
- `flow_system.network_infos()` → Use `flow_system.topology.network_infos()`

**Results methods deprecated:**
- `results.flow_rates()` → Use `flow_system.statistics.flow_rates`
- `results.flow_hours()` → Use `flow_system.statistics.flow_hours`

**Migration helpers (temporary, also deprecated):**
- `FlowSystem.from_old_results()` → For migrating old result files
- `Results.convert_to_flow_system()` → For converting Results objects

**Plotting parameters deprecated:**
- `indexer` parameter → Use `select` instead
- `heatmap_timeframes` parameter → Use `reshape_time=(timeframes, timesteps_per_frame)` instead
- `heatmap_timesteps_per_frame` parameter → Use `reshape_time=(timeframes, timesteps_per_frame)` instead
- `color_map` parameter → Use `colors` instead

### Removed

**Python version changes:**
- Dropped Python 3.10 support
- Added Python 3.14 support

**Classes removed** (already renamed/deprecated in v4.x):
- `OnOffParameters` → Use `StatusParameters`
- `Calculation` → Use `Optimization` (deprecated) or `flow_system.optimize()` (recommended)
- `FullCalculation` → Use `Optimization` (deprecated) or `flow_system.optimize()` (recommended)
- `AggregatedCalculation` → Use `ClusteredOptimization` (deprecated) or `flow_system.transform.cluster()` (recommended)
- `SegmentedCalculation` → Use `SegmentedOptimization` (deprecated) or `flow_system.optimize.rolling_horizon()` (recommended)
- `Aggregation` → Use `Clustering`
- `AggregationParameters` → Use `ClusteringParameters`
- `AggregationModel` → Use `ClusteringModel`
- `CalculationResults` → Use `Results` (deprecated) or `flow_system.solution` (recommended)
- `SegmentedCalculationResults` → Use `SegmentedResults` (deprecated)

**Modules removed:**
- `calculation.py` module → Use `optimization.py` (deprecated) or FlowSystem methods (recommended)

**Functions removed:**
- `change_logging_level()` → Use `CONFIG.Logging.enable_console()`

**Properties removed:**
- `FlowSystem.all_elements` → Use dict-like interface (`flow_system['label']`, `.keys()`, `.values()`, `.items()`)
- `FlowSystem.weights` → Use `scenario_weights`

### Documentation

**Comprehensive Tutorial Notebooks** - 12 new Jupyter notebooks covering all major use cases:

1. **01-Quickstart** - Minimal working example
2. **02-Heat System** - District heating with storage
3. **03-Investment Optimization** - Optimal equipment sizing
4. **04-Operational Constraints** - Startup costs, uptime/downtime
5. **05-Multi-Carrier System** - CHP producing electricity and heat
6. **06a-Time-Varying Parameters** - Temperature-dependent COP
7. **06b-Piecewise Conversion** - Load-dependent efficiency
8. **06c-Piecewise Effects** - Economies of scale
9. **07-Scenarios and Periods** - Multi-year planning
10. **08-Large-Scale Optimization** - Resampling and two-stage
11. **09-Plotting and Data Access** - Visualization guide
12. **10-Transmission** - Connecting sites with pipelines/cables

**New Documentation Pages:**
- Migration Guide v5 - Step-by-step upgrade instructions
- Results & Plotting Guide - Comprehensive plotting documentation
- Building Models Guide - Component selection and modeling patterns
- FAQ - Common questions and answers
- Troubleshooting - Problem diagnosis and solutions

### Development

**New Test Suites:**
- `test_flow_system_locking.py` - FlowSystem locking behavior
- `test_solution_and_plotting.py` - Statistics accessor and plotting
- `test_solution_persistence.py` - Solution save/load
- `test_io_conversion.py` - Old file format conversion
- `test_topology_accessor.py` - Network visualization

**CI Improvements:**
- Separate docs build and deploy workflow
- Improved test organization with deprecated tests in separate folder

### Migration Checklist

The old `Optimization`/`Results` workflow still works with deprecation warnings. Migrate at your own pace before v6.0.0.

| Task | Action |
|------|--------|
| Update `OnOffParameters` | Rename to `StatusParameters` with new parameter names (breaking) |
| Update `on_off_parameters` | Rename to `status_parameters` (breaking) |
| Update Bus excess parameters | Use `imbalance_penalty_per_flow_hour` (breaking) |
| Replace `Optimization` class | Use `flow_system.optimize(solver)` (deprecated) |
| Replace `SegmentedOptimization` | Use `flow_system.optimize.rolling_horizon(solver, ...)` (deprecated) |
| Replace `Results` access | Use `flow_system.solution['var_name']` (deprecated) |
| Update transform methods | Use `flow_system.transform.sel/isel/resample()` (deprecated) |
| Update I/O code | Use `to_netcdf()` / `from_netcdf()` on FlowSystem |
| Migrate old result files | Use `FlowSystem.from_old_results(folder, name)` (temporary helper) |

---

## [4.3.5] - 2025-11-29

**Summary**: Fix zenodo again

If upgrading from v2.x, see the [v3.0.0 release notes](https://github.com/flixOpt/flixOpt/releases/tag/v3.0.0) and [Migration Guide](https://flixopt.github.io/flixopt/latest/user-guide/migration-guide-v3/).

---

## [4.3.4] - 2025-11-27

**Summary**: Fix zenodo again

If upgrading from v2.x, see the [v3.0.0 release notes](https://github.com/flixOpt/flixOpt/releases/tag/v3.0.0) and [Migration Guide](https://flixopt.github.io/flixopt/latest/user-guide/migration-guide-v3/).

---

## [4.3.3] - 2025-11-27

**Summary**: Fix zenodo again

If upgrading from v2.x, see the [v3.0.0 release notes](https://github.com/flixOpt/flixOpt/releases/tag/v3.0.0) and [Migration Guide](https://flixopt.github.io/flixopt/latest/user-guide/migration-guide-v3/).

---

## [4.3.2] - 2025-11-27

**Summary**: Fix zenodo

If upgrading from v2.x, see the [v3.0.0 release notes](https://github.com/flixOpt/flixOpt/releases/tag/v3.0.0) and [Migration Guide](https://flixopt.github.io/flixopt/latest/user-guide/migration-guide-v3/).

---

## [4.3.1] - 2025-11-26

**Summary**: Add zenodo for better citations and archiving.

If upgrading from v2.x, see the [v3.0.0 release notes](https://github.com/flixOpt/flixOpt/releases/tag/v3.0.0) and [Migration Guide](https://flixopt.github.io/flixopt/latest/user-guide/migration-guide-v3/).

### Documentation
- Added Zenodo DOI badge to README.md (placeholder, to be updated after first Zenodo release)

### Development
- Added Zenodo integration for automatic archival and citation
  - Created `.zenodo.json` file for Zenodo metadata configuration
  - Repository now ready for DOI assignment upon next release

---

## [4.3.0] - 2025-11-25

**Summary**: Penalty is now a first-class Effect - add penalty contributions anywhere (e.g., `effects_per_flow_hour={'Penalty': 2.5}`) and optionally define bounds as with any other effect.

If upgrading from v2.x, see the [v3.0.0 release notes](https://github.com/flixOpt/flixOpt/releases/tag/v3.0.0) and [Migration Guide](https://flixopt.github.io/flixopt/latest/user-guide/migration-guide-v3/).

### Added

- **Penalty as first-class Effect**: Users can now add Penalty contributions anywhere effects are used:
  ```python
  fx.Flow('Q', 'Bus', effects_per_flow_hour={'Penalty': 2.5})
  fx.InvestParameters(..., effects_of_investment={'Penalty': 100})
  ```
- **User-definable Penalty**: Optionally define custom Penalty with constraints (auto-created if not defined):
  ```python
  penalty = fx.Effect(fx.PENALTY_EFFECT_LABEL, unit='€', maximum_total=1e6)
  flow_system.add_elements(penalty)
  ```

### Changed

- Penalty is now a standard Effect with temporal/periodic dimensions, and periodic weights in the objective
- **Results structure**: Penalty now has same structure as other effects in solution Dataset
  - Use `results.solution['Penalty']` for total penalty value (same as before, but now it's an effect variable)
  - Access components via `results.solution['Penalty(temporal)']` and `results.solution['Penalty(periodic)']` if needed

### Documentation

- Updated mathematical notation for Penalty as Effect

### Development

- Unified interface: Penalty uses same `add_share_to_effects()` as other effects (internal only)

---

## [4.2.0] - 2025-11-25

**Summary**: Renamed classes and parameters related to `Calculation`, `Aggregation` and `Results`. Fully backwards compatible

If upgrading from v2.x, see the [v3.0.0 release notes](https://github.com/flixOpt/flixOpt/releases/tag/v3.0.0) and [Migration Guide](https://flixopt.github.io/flixopt/latest/user-guide/migration-guide-v3/).

### Added
- `overwrite` parameter when saving results to file. If True, overwrite existing files.

### Changed

- Now creates the Results folder even if parents didnt exist

### Deprecated

**Class and module renaming:**
- `FullCalculation` → `Optimization`
- `AggregatedCalculation` → `ClusteredOptimization`
- `SegmentedCalculation` → `SegmentedOptimization`
- `CalculationResults` → `Results`
- `SegmentedCalculationResults` → `SegmentedResults`
- `Aggregation` → `Clustering`
- `AggregationParameters` → `ClusteringParameters`
- `AggregationModel` → `ClusteringModel`
- Module: `calculation.py` → `optimization.py`
- Module: `aggregation.py` → `clustering.py`

Old names remain available with deprecation warnings (removed in v5.0.0).

### Bug Fixes

- Fixed `fix_sizes()` docstring/implementation inconsistency for optional `ds` parameter

### Development
- Fixed `active_timesteps` type annotation to include `None`
- Fixed xarray truth-value ambiguity in `main_results` buses with excess filter
- Added validation for `nr_of_previous_values` in `SegmentedOptimization` to prevent silent indexing bugs

---

## [4.1.4] - 2025-11-25

**Summary**: Added file logging encoding to prevent issues

If upgrading from v2.x, see the [v3.0.0 release notes](https://github.com/flixOpt/flixOpt/releases/tag/v3.0.0) and [Migration Guide](https://flixopt.github.io/flixopt/latest/user-guide/migration-guide-v3/).

### Bug Fixes
- Issues with windows file system when logging to file due to non ASCII characters

---

## [4.1.3] - 2025-11-25

**Summary**: Re-add mistakenly removed method for loading a config from file

If upgrading from v2.x, see the [v3.0.0 release notes](https://github.com/flixOpt/flixOpt/releases/tag/v3.0.0) and [Migration Guide](https://flixopt.github.io/flixopt/latest/user-guide/migration-guide-v3/).

### Bug Fixes
- Re-added `CONFIG.load_from_file()` method that was accidentally removed

---

## [4.1.2] - 2025-11-24

**Summary**:

If upgrading from v2.x, see the [v3.0.0 release notes](https://github.com/flixOpt/flixOpt/releases/tag/v3.0.0) and [Migration Guide](https://flixopt.github.io/flixopt/latest/user-guide/migration-guide-v3/).

### Added
- Exported SUCCESS log level (`SUCCESS_LEVEL`) for use with `logger.log(SUCCESS_LEVEL, ...)`
- Added proper deprecation tests

### Changed
- logger coloring improved

### Development
- Fixed Deprecation warnings in tests

---

## [4.1.1] - 2025-11-23

**Summary**: Finalize preparations for removal of all deprecated parameters in v5.0.0

### Added

- Added missing infos about removal to remaining deprecated parameters and methods

### Bug Fixes

- Missing release notes of v4.1.0

---

## [4.1.0] - 2025-11-21

**Summary**: Logging migrated from loguru to standard Python logging for stability and security. Simpler API with convenient presets.

!!! info "Migration Required?"
    **Most users**: No action needed (silent by default). Methods like `CONFIG.exploring()`, `CONFIG.debug()`, etc. continue to work exactly as before.
    **If you customized logging**: Simple API update (see migration below).
    **If you used loguru directly**: Breaking change (loguru only in v3.6.0-v4.0.0, ~4 days).

If upgrading from v2.x, see the [v3.0.0 release notes](https://github.com/flixOpt/flixOpt/releases/tag/v3.0.0) and [Migration Guide](https://flixopt.github.io/flixopt/latest/user-guide/migration-guide-v3/).

### Added

**New logging presets**:
```python
CONFIG.production('app.log')    # File-only, no console/plots
```

**New logging methods**:
- `CONFIG.Logging.enable_console(level, colored, stream)` - Console output with colors
- `CONFIG.Logging.enable_file(level, path, max_bytes, backup_count)` - File logging with rotation
- `CONFIG.Logging.disable()` - Disable all logging
- `CONFIG.Logging.set_colors(log_colors)` - Customize colors

**Enhanced formatting**:
- Multi-line messages with box borders (┌─, │, └─)
- Exception tracebacks with proper indentation
- Timestamps: `2025-11-21 14:30:45.123`

### Breaking Changes

**Logging migration** (edge cases only):

| Old (v3.6.0-v4.0.0) | New (v4.1.0+) |
|---------------------|---------------|
| `CONFIG.Logging.level = 'INFO'`<br>`CONFIG.Logging.console = True`<br>`CONFIG.apply()` | `CONFIG.Logging.enable_console('INFO')`<br>or `CONFIG.exploring()` |
| `CONFIG.Logging.file = 'app.log'` | `CONFIG.Logging.enable_file('INFO', 'app.log')` |
| `logger.opt(lazy=True)` | Built-in (automatic) |

**Migration**:
```python
# Before (v3.6.0-v4.0.0)
CONFIG.Logging.level = 'INFO'
CONFIG.Logging.console = True
CONFIG.apply()

# After (v4.1.0+)
CONFIG.Logging.enable_console('INFO')  # or CONFIG.exploring()
```

### Changed

- Replaced loguru with Python `logging` + optional `colorlog` for colors
- Configuration immediate (no `CONFIG.apply()` needed)
- Log format: `[dimmed timestamp] [colored level] │ message`
- Logs to `stdout` by default (configurable)
- SUCCESS level preserved (green, level 25)
- Performance: Expensive operations guarded with `logger.isEnabledFor()` checks

### Deprecated

- `change_logging_level(level)` → Use `CONFIG.Logging.enable_console(level)`. Removal in v5.0.0.

### Removed

**CONFIG methods/attributes**:
- `CONFIG.apply()` → Use helper methods directly
- `CONFIG.Logging.level`, `.console`, `.file` → Use `enable_console()`/`enable_file()`
- `CONFIG.Logging.verbose_tracebacks`, `.rich`, `.Colors`, `.date_format`, `.format`, `.console_width`, `.show_path`, `.show_logger_name` → Use standard logging
- loguru features (`logger.opt()`, etc.)

### Bug Fixes

- `TypeError` in `check_bounds()` with loguru-style formatting
- Exception tracebacks not appearing in custom formatters
- Inconsistent formatting between console and file logs

### Security

- Removed loguru dependency for reduced supply chain risk

### Dependencies

- **Removed:** `loguru >= 0.7.0`
- **Added:** `colorlog >= 6.8.0, < 7` (optional)

### Documentation

- Preset comparison table in `CONFIG.Logging` docstring
- Color customization examples
- Migration guide with before/after code

---

## [4.0.0] - 2025-11-19

**Summary**: This release introduces clearer parameter naming for linear converters and constraints, enhanced period handling with automatic weight computation, and new sum-over-all-periods constraints for multi-period optimization. All deprecated parameter names continue to work with warnings.

If upgrading from v2.x, see the [v3.0.0 release notes](https://github.com/flixOpt/flixOpt/releases/tag/v3.0.0) and [Migration Guide](https://flixopt.github.io/flixopt/latest/user-guide/migration-guide-v3/).

### Key Features

**Sum-over-all-periods constraints:**
New constraint parameters enable limiting weighted totals across all periods:
- `Effect`: `minimum_over_periods` and `maximum_over_periods`
- `Flow`: `flow_hours_max_over_periods` and `flow_hours_min_over_periods`

```python
# Per-period: limits apply to EACH period individually
effect = fx.Effect('costs', maximum_total=1000)  # ≤1000 per period

# Over-periods: limits apply to WEIGHTED SUM across ALL periods
# With periods=[2020, 2030, 2040] (weights: [10, 10, 10] from 10-year intervals)
effect = fx.Effect('costs', maximum_over_periods=25000)  # 10×costs₂₀₂₀ + 10×costs₂₀₃₀ + 10×costs₂₀₄₀ ≤ 25000
```

**Improved period weight handling:**
- Period weights now computed automatically from period index (like `hours_per_timestep` for time)
- Weights correctly recalculate when using `.sel()` or `.isel()` on periods
- Separate tracking of `period_weights`, `scenario_weights`, and combined `weights`

**Simplified workflow:**
- `Calculation.solve()` now automatically calls `do_modeling()` if needed

### Breaking Changes

**FlowSystem weights parameter renamed:**
```python
# Old (v3.x)
fs = FlowSystem(..., weights=np.array([0.3, 0.5, 0.2]))

# New (v4.0)
fs = FlowSystem(..., scenario_weights=np.array([0.3, 0.5, 0.2]))
```
Period weights are now always computed from the period index.

  **Note**: If you were previously passing period × scenario weights to `weights`, you now need to:
  1. Pass only scenario weights to `scenario_weights`
  2. Period weights will be computed automatically from your `periods` index

### Deprecated Parameters

**Linear converters** (`Boiler`, `CHP`, `HeatPump`, etc.) - descriptive names replace abbreviations:
- Flow: `Q_fu` → `fuel_flow`, `P_el` → `electrical_flow`, `Q_th` → `thermal_flow`, `Q_ab` → `heat_source_flow`
- Efficiency: `eta` → `thermal_efficiency`, `eta_th` → `thermal_efficiency`, `eta_el` → `electrical_efficiency`, `COP` → `cop` (lowercase)

**Constraint parameters** - removed redundant `_total` suffix:
- `Flow`: `flow_hours_total_max` → `flow_hours_max`, `flow_hours_total_min` → `flow_hours_min`
- `OnOffParameters`: `on_hours_total_max` → `on_hours_max`, `on_hours_total_min` → `on_hours_min`, `switch_on_total_max` → `switch_on_max`

**Storage**:
- `initial_charge_state="lastValueOfSim"` → `initial_charge_state="equals_final"`

All deprecated names continue working with warnings. **They will be removed in v5.0.0.**

**Additional property deprecations now include removal version:**
- `InvestParameters`: `fix_effects`, `specific_effects`, `divest_effects`, `piecewise_effects`
- `OnOffParameters`: `on_hours_total_min`, `on_hours_total_max`, `switch_on_total_max`
- `Flow`: `flow_hours_total_min`, `flow_hours_total_max`

### Bug Fixes
- Fixed inconsistent boundary checks in linear converters with array-like inputs

### Development
- Eliminated circular dependencies with two-phase modeling pattern
- Enhanced validation for cross-element references and FlowSystem assignment
- Added helper methods for cleaner data transformation code
- Improved logging and cache invalidation
- Improved argument consistency in internal effect coordinate fitting

---

## [3.6.1] - 2025-11-17

**Summary**: Documentation improvements and dependency updates.

If upgrading from v2.x, see the [v3.0.0 release notes](https://github.com/flixOpt/flixOpt/releases/tag/v3.0.0) and [Migration Guide](https://flixopt.github.io/flixopt/latest/user-guide/migration-guide-v3/).

### Dependencies
- Updated `astral-sh/uv` to v0.9.8
- Updated `mkdocs-git-revision-date-localized-plugin` to v1.5.0

### Documentation
- Improved type specifications in `flixopt/types.py` for better documentation generation
- Fixed minor mkdocs warnings in `flixopt/io.py` and `mkdocs.yml`

---

## [3.6.0] - 2025-11-15

**Summary**: Type system overhaul and migration to loguru for logging. If you are heavily using our logs, this might be breaking!

If upgrading from v2.x, see the [v3.0.0 release notes](https://github.com/flixOpt/flixOpt/releases/tag/v3.0.0) and [Migration Guide](https://flixopt.github.io/flixopt/latest/user-guide/migration-guide-v3/).

### Added
- **New type system** (`flixopt/types.py`):
    - Introduced dimension-aware type aliases using suffix notation (`_TPS`, `_PS`, `_S`) to clearly indicate which dimensions data can have
    - Added `Numeric_TPS`, `Numeric_PS`, `Numeric_S` for numeric data with Time/Period/Scenario dimensions
    - Added `Bool_TPS`, `Bool_PS`, `Bool_S` for boolean data with dimension support
    - Added `Effect_TPS`, `Effect_PS`, `Effect_S` for effect dictionaries with dimension support
    - Added `Scalar` type for scalar-only numeric values
    - Added `NumericOrBool` utility type for internal use
    - Type system supports scalars, numpy arrays, pandas Series/DataFrames, and xarray DataArrays
- Lazy logging evaluation - expensive log operations only execute when log level is active
- `CONFIG.Logging.verbose_tracebacks` option for detailed debugging with variable values

### Breaking Changes
- **Logging framework**: Migrated to [loguru](https://loguru.readthedocs.io/)
    - Removed `CONFIG.Logging` parameters: `rich`, `Colors`, `date_format`, `format`, `console_width`, `show_path`, `show_logger_name`
    - For advanced formatting, use loguru's API directly after `CONFIG.apply()`

### Changed
- **Code structure**: Removed `commons.py` module and moved all imports directly to `__init__.py` for cleaner code organization (no public API changes)
- **Type handling improvements**: Updated internal data handling to work seamlessly with the new type system

### Bug Fixes
- Fixed `ShareAllocationModel` inconsistency where None/inf conversion happened in `__init__` instead of during modeling, which could cause issues with parameter validation
- Fixed numerous type hint inconsistencies across the codebase

### Dependencies
- Updated `mkdocs-material` to v9.6.23
- Replaced `rich >= 13.0.0` with `loguru >= 0.7.0` for logging

### Documentation
- Enhanced documentation in `flixopt/types.py` with comprehensive examples and dimension explanation table
- Clarified Effect type docstrings - Effect types are dicts, but single numeric values work through union types
- Added clarifying comments in `effects.py` explaining parameter handling and transformation
- Improved OnOffParameters attribute documentation
- Updated getting-started guide with loguru examples
- Updated `config.py` docstrings for loguru integration

### Development
- Added test for FlowSystem resampling

---

## [3.5.0] - 2025-11-06

**Summary**: Improve representations and improve resampling

If upgrading from v2.x, see the [v3.0.0 release notes](https://github.com/flixOpt/flixOpt/releases/tag/v3.0.0) and [Migration Guide](https://flixopt.github.io/flixopt/latest/user-guide/migration-guide-v3/).

### Added
- Added options to resample and select subsets of flowsystems without converting to and from Dataset each time. Use the new methods `FlowSystem.__dataset_resample()`, `FlowSystem.__dataset_sel()` and `FlowSystem.__dataset_isel()`. All of them expect and return a dataset.

### Breaking Changes

### Changed
- Truncate repr of FlowSystem and CalculationResults to only show the first 10 items of each category
- Greatly sped up the resampling of a FlowSystem again

---

## [3.4.1] - 2025-11-04

**Summary**: Speed up resampling by 20-40 times.

If upgrading from v2.x, see the [v3.0.0 release notes](https://github.com/flixOpt/flixOpt/releases/tag/v3.0.0) and [Migration Guide](https://flixopt.github.io/flixopt/latest/user-guide/migration-guide-v3/).

### Changed
- Greatly sped up the resampling of a FlowSystem (x20 - x40) by converting to dataarray internally

---

## [3.4.0] - 2025-11-01

**Summary**: Enhanced solver configuration with new CONFIG.Solving section for centralized solver parameter management.

If upgrading from v2.x, see the [v3.0.0 release notes](https://github.com/flixOpt/flixOpt/releases/tag/v3.0.0) and [Migration Guide](https://flixopt.github.io/flixopt/latest/user-guide/migration-guide-v3/).

### Added

**Solver configuration:**
- **New `CONFIG.Solving` configuration section** for centralized solver parameter management:
    - `mip_gap`: Default MIP gap tolerance for solver convergence (default: 0.01)
    - `time_limit_seconds`: Default time limit in seconds for solver runs (default: 300)
    - `log_to_console`: Whether solver should output to console (default: True)
    - `log_main_results`: Whether to log main results after solving (default: True)
- Solvers (`HighsSolver`, `GurobiSolver`) now use `CONFIG.Solving` defaults for parameters, allowing global configuration
- Solver parameters can still be explicitly overridden when creating solver instances
- New `log_to_console` parameter in all Solver classes

### Changed
- Individual solver output is now hidden in **SegmentedCalculation**. To return to the prior behaviour, set `show_individual_solves=True` in `do_modeling_and_solve()`.

### Bug Fixes
-  New compacted list representation for periods and scenarios also in results log and console print

### Documentation
- Unified contributing guides in docs and on github

### Development
- Added type hints for submodel in all Interface classes

---

## [3.3.1] - 2025-10-30

**Summary**: Small Bugfix and improving readability

If upgrading from v2.x, see the [v3.0.0 release notes](https://github.com/flixOpt/flixOpt/releases/tag/v3.0.0) and [Migration Guide](https://flixopt.github.io/flixopt/latest/user-guide/migration-guide-v3/).

### Changed
- Improved `summary.yaml` to use a compacted list representation for periods and scenarios

### Bug Fixes
- Using `switch_on_total_max` with periods or scenarios failed

### Documentation
- Add more comprehensive `CONTRIBUTE.md`
- Improve logical structure in User Guide

---

## [3.3.0] - 2025-10-30

**Summary**: Better access to Elements stored in the FLowSystem and better representations (repr)

If upgrading from v2.x, see the [v3.0.0 release notes](https://github.com/flixOpt/flixOpt/releases/tag/v3.0.0) and [Migration Guide](https://flixopt.github.io/flixopt/latest/user-guide/migration-guide-v3/).

### Changed
**Improved repr methods:**
- **Results classes** (`ComponentResults`, `BusResults`, `FlowResults`, `EffectResults`) now show concise header with key metadata followed by xarray Dataset repr
- **Element classes** (`Component`, `Bus`, `Flow`, `Effect`, `Storage`) now show one-line summaries with essential information (connections, sizes, capacities, constraints)

**Container-based access:**
- **FlowSystem** now provides dict-like access patterns for all elements
- Use `flow_system['element_label']`, `flow_system.keys()`, `flow_system.values()`, and `flow_system.items()` for unified element access
- Specialized containers (`components`, `buses`, `effects`, `flows`) offer type-specific access with helpful error messages

### Deprecated
- **`FlowSystem.all_elements`** property is deprecated in favor of dict-like interface (`flow_system['label']`, `.keys()`, `.values()`, `.items()`). Will be removed in v4.0.0.

---

## [3.2.1] - 2025-10-29

**Summary**:

If upgrading from v2.x, see the [v3.0.0 release notes](https://github.com/flixOpt/flixOpt/releases/tag/v3.0.0) and [Migration Guide](https://flixopt.github.io/flixopt/latest/user-guide/migration-guide-v3/).

### Bug Fixes
- Fixed resampling of FlowSystem to reset `hours_of_last_timestep` and `hours_of_previous_timesteps` properly

### Development
- Improved issue templates

---

## [3.2.0] - 2025-10-26

**Summary**: Enhanced plotting capabilities with consistent color management, custom plotting kwargs support, and centralized I/O handling.

If upgrading from v2.x, see the [v3.0.0 release notes](https://github.com/flixOpt/flixOpt/releases/tag/v3.0.0) and [Migration Guide](https://flixopt.github.io/flixopt/latest/user-guide/migration-guide-v3/).

### Added

**Color management:**
- **`setup_colors()` method** for `CalculationResults` and `SegmentedCalculationResults` to configure consistent colors across all plots
    - Group components by colorscales: `results.setup_colors({'CHP': 'reds', 'Storage': 'blues', 'Greys': ['Grid', 'Demand']})`
    - Automatically propagates to all segments in segmented calculations
    - Colors persist across all plot calls unless explicitly overridden
- **Flexible color inputs**: Supports colorscale names (e.g., 'turbo', 'plasma'), color lists, or label-to-color dictionaries
- **Cross-backend compatibility**: Seamless color handling for both Plotly and Matplotlib

**Plotting customization:**
- **Plotting kwargs support**: Pass additional arguments to plotting backends via `px_kwargs`, `plot_kwargs`, and `backend_kwargs` parameters
- **New `CONFIG.Plotting` configuration section**:
    - `default_show`: Control default plot visibility
    - `default_engine`: Choose 'plotly' or 'matplotlib'
    - `default_dpi`: Set resolution for saved plots
    - `default_facet_cols`: Configure default faceting columns
    - `default_sequential_colorscale`: Default for heatmaps (now 'turbo')
    - `default_qualitative_colorscale`: Default for categorical plots (now 'plotly')

**I/O improvements:**
- Centralized JSON/YAML I/O with auto-format detection
- Enhanced NetCDF handling with consistent engine usage
- Better numeric formatting in YAML exports

### Changed
- **Default colorscale**: Changed from 'viridis' to 'turbo' for better perceptual uniformity
- **Color terminology**: Standardized from "colormap" to "colorscale" throughout for Plotly consistency
- **Plotting internals**: Now use `xr.Dataset` as primary data type (DataFrames automatically converted)
- **NetCDF engine**: Switched back to netcdf4 engine following xarray updates and performance benchmarks

### Removed
- Removed unused `plotting.pie_with_plotly()` method

### Bug Fixes
- Improved error messages when using `engine='matplotlib'` with multidimensional data
- Better dimension validation in `results.plot_heatmap()`

### Documentation
- Enhanced examples demonstrating `setup_colors()` usage
- Updated terminology from "colormap" to "colorscale" in docstrings

### Development
- Fixed concurrency issue in CI
- Centralized color processing logic into dedicated module
- Refactored to function-based color handling for simpler API

---

## [3.1.1] - 2025-10-20
**Summary**: Fixed a bug when accessing the `effects_per_component` dataset in results without periodic effects.

If upgrading from v2.x, see the [v3.0.0 release notes](https://github.com/flixOpt/flixOpt/releases/tag/v3.0.0) and [Migration Guide](https://flixopt.github.io/flixopt/latest/user-guide/migration-guide-v3/).

### Bug Fixes
- Fixed ValueError in effects_per_component when all periodic effects are scalars/NaN by explicitly creating mode-specific templates (via _create_template_for_mode) with correct dimensions

### Development
- Converted all remaining numpy style docstrings to google style

---

## [3.1.0] - 2025-10-19

**Summary**: This release adds faceting and animation support for multidimensional plots and redesigns the documentation website. Plotting results across scenarios or periods is now significantly simpler (Plotly only).

If upgrading from v2.x, see the [Migration Guide](https://flixopt.github.io/flixopt/latest/user-guide/migration-guide-v3/) and [v3.0.0 release notes](https://github.com/flixOpt/flixOpt/releases/tag/v3.0.0).

### Added
- **Faceting and animation for multidimensional plots**: All plotting methods now support `facet_by` and `animate_by` parameters to create subplot grids and animations from multidimensional data (scenarios, periods, etc.). *Plotly only.*
- **Flexible data selection with `select` parameter**: Select data using single values, lists, slices, or index arrays for precise control over what gets plotted
- **Heatmap fill control**: New `fill` parameter in heatmap methods controls how missing values are filled after reshaping (`'ffill'` or `'bfill'`)
- **Smart line styling for mixed variables**: Area plots now automatically style variables containing both positive and negative values with dashed lines, while stacking purely positive or negative variables

### Changed
- **Breaking: Selection behavior**: Plotting methods no longer automatically select the first value for non-time dimensions. Use the `select` parameter for explicit selection of scenarios, periods, or other dimensions
- **Better error messages**: Enhanced error messages when using Matplotlib with multidimensional data, with clearer guidance on dimension requirements and suggestions to use Plotly
- **Improved examples**: Enhanced `scenario_example.py` with better demonstration of new features
- **Robust validation**: Improved dimension validation in `plot_heatmap()` with clearer error messages

### Deprecated
- **`indexer` parameter**: Use the new `select` parameter instead. The `indexer` parameter will be removed in v4.0.0
- **`heatmap_timeframes` and `heatmap_timesteps_per_frame` parameters**: Use the new `reshape_time=(timeframes, timesteps_per_frame)` parameter instead in heatmap plotting methods
- **`color_map` parameter**: Use the new `colors` parameter instead in heatmap plotting methods

### Bug Fixes
- Fixed cryptic errors when working with empty buses by adding proper validation
- Added early validation for non-existent periods when using linked periods with tuples

### Documentation
- **Redesigned documentation website** with custom css

### Development
- Renamed internal `_apply_indexer_to_data()` to `_apply_selection_to_data()` for consistency with new API naming

---

## [3.0.3] - 2025-10-16
**Summary**: Hotfixing new plotting parameter `style`. Continue to use `mode`.

**Note**: If upgrading from v2.x, see the [Migration Guide](https://flixopt.github.io/flixopt/latest/user-guide/migration-guide-v3/) and [v3.0.0 release notes](https://github.com/flixOpt/flixOpt/releases/tag/v3.0.0).

### Bug Fixes
- Reverted breaking change from v3.0.0: continue to use `mode parameter in plotting instead of new `style`
- Renamed new `mode` parameter in plotting methods to `unit_type`

### Documentation
- Updated Migration Guide and added missing entries.
- Improved Changelog of v3.0.0

---

## [3.0.2] - 2025-10-15
**Summary**: This is a follow-up release to **[v3.0.0](https://github.com/flixOpt/flixOpt/releases/tag/v3.0.0)**, improving the documentation.

**Note**: If upgrading from v2.x, see the [Migration Guide](https://flixopt.github.io/flixopt/latest/user-guide/migration-guide-v3/) and [v3.0.0 release notes](https://github.com/flixOpt/flixOpt/releases/tag/v3.0.0).

### Documentation
- Update the Readme
- Add a project roadmap to the docs
- Change Development status to "Production/Stable"
- Regroup parts in docs

---

## [3.0.1] - 2025-10-14
**Summary**: This is a follow-up release to **[v3.0.0](https://github.com/flixOpt/flixOpt/releases/tag/v3.0.0)**, adding a Migration Guide and bugfixing the docs.

**Note**: If upgrading from v2.x, see the [Migration Guide](https://flixopt.github.io/flixopt/latest/user-guide/migration-guide-v3/) and [v3.0.0 release notes](https://github.com/flixOpt/flixOpt/releases/tag/v3.0.0).

### Documentation
- Fixed deployed docs
- Added Migration Guide for flixopt 3

### Development
- Added missing type hints

---

## [3.0.0] - 2025-10-13
**Summary**: This release introduces new model dimensions (periods and scenarios) for multi-period investments and stochastic modeling, along with a redesigned effect sharing system and enhanced I/O capabilities.

**Note**: If upgrading from v2.x, see the [Migration Guide](https://flixopt.github.io/flixopt/latest/user-guide/migration-guide-v3/) and [v3.0.0 release notes](https://github.com/flixOpt/flixOpt/releases/tag/v3.0.0).

### Added

**New model dimensions:**

- **Period dimension**: Enables multi-period investment modeling with distinct decisions in each period for transformation pathway optimization
- **Scenario dimension**: Supports stochastic modeling with weighted scenarios for robust decision-making under uncertainty (demand, prices, weather)
    - Control variable independence across scenarios via `scenario_independent_sizes` and `scenario_independent_flow_rates` parameters
    - By default, investment sizes are shared across scenarios while flow rates vary per scenario

**Redesigned effect sharing system:**

Effects now use intuitive `share_from_*` syntax that clearly shows contribution sources:

```python
costs = fx.Effect('costs', '€', 'Total costs',
    share_from_temporal={'CO2': 0.2},      # From temporal effects
    share_from_periodic={'land': 100})     # From periodic effects
```

This replaces `specific_share_to_other_effects_*` parameters and inverts the direction for clearer relationships.

**Enhanced I/O and data handling:**

- NetCDF/JSON serialization for all Interface objects and FlowSystem with round-trip support
- FlowSystem manipulation: `sel()`, `isel()`, `resample()`, `copy()`, `__eq__()` methods
- Direct access to FlowSystem from results without manual restoring (lazily loaded)
- New `FlowResults` class and precomputed DataArrays for sizes/flow_rates/flow_hours
- `effects_per_component` dataset for component impact evaluation, including all indirect effects through effect shares

**Other additions:**

- Balanced storage - charging and discharging sizes can be forced equal via `balanced` parameter
- New Storage parameters: `relative_minimum_final_charge_state` and `relative_maximum_final_charge_state` for final state control
- Improved filter methods in results
- Example for 2-stage investment decisions leveraging FlowSystem resampling

### Breaking Changes

**API and Behavior Changes:**

- **Effect system redesigned** (no deprecation):
    - **Terminology changes**: Effect domains renamed for clarity: `operation` → `temporal`, `invest`/`investment` → `periodic`
    - **Sharing system**: The old `specific_share_to_other_effects_*` parameters were completely replaced with the new `share_from_temporal` and `share_from_periodic` syntax (see 🔥 Removed section)
- **FlowSystem independence**: FlowSystems cannot be shared across multiple Calculations anymore. A copy of the FlowSystem is created instead, making every Calculation independent. Each Subcalculation in `SegmentedCalculation` now has its own distinct `FlowSystem` object
- **Bus and Effect object assignment**: Direct assignment of Bus/Effect objects is no longer supported. Use labels (strings) instead:
    - `Flow.bus` must receive a string label, not a Bus object
    - Effect shares must use effect labels (strings) in dictionaries, not Effect objects
- **Logging defaults** (from v2.2.0): Console and file logging are now disabled by default. Enable explicitly with `CONFIG.Logging.console = True` and `CONFIG.apply()`

**Class and Method Renaming:**

- Renamed class `SystemModel` to `FlowSystemModel`
- Renamed class `Model` to `Submodel`
- Renamed `mode` parameter in plotting methods to `style`
- `Calculation.do_modeling()` now returns the `Calculation` object instead of its `linopy.Model`. Callers that previously accessed the linopy model directly should now use `calculation.do_modeling().model` instead of `calculation.do_modeling()`

**Variable Renaming in Results:**

- Investment binary variable: `is_invested` → `invested` in `InvestmentModel`
- Switch tracking variables in `OnOffModel`:
    - `switch_on` → `switch|on`
    - `switch_off` → `switch|off`
    - `switch_on_nr` → `switch|count`
- Effect submodel variables (following terminology changes):
    - `Effect(invest)|total` → `Effect(periodic)`
    - `Effect(operation)|total` → `Effect(temporal)`
    - `Effect(operation)|total_per_timestep` → `Effect(temporal)|per_timestep`
    - `Effect|total` → `Effect`

**Data Structure Changes:**

- `relative_minimum_charge_state` and `relative_maximum_charge_state` don't have an extra timestep anymore. Use the new `relative_minimum_final_charge_state` and `relative_maximum_final_charge_state` parameters for final state control

### Changed

- Type system overhaul - added clear separation between temporal and non-temporal data throughout codebase for better clarity
- Enhanced FlowSystem interface with improved `__repr__()` and `__str__()` methods
- Improved Model Structure - Views and organisation is now divided into:
    - Model: The main Model (linopy.Model) that is used to create and store the variables and constraints for the FlowSystem.
    - Submodel: The base class for all submodels. Each is a subset of the Model, for simpler access and clearer code.
- Made docstrings in `config.py` more compact and easier to read
- Improved format handling in configuration module
- Enhanced console output to support both `stdout` and `stderr` stream selection
- Added `show_logger_name` parameter to `CONFIG.Logging` for displaying logger names in messages

### Deprecated

- The `agg_group` and `agg_weight` parameters of `TimeSeriesData` are deprecated and will be removed in a future version. Use `aggregation_group` and `aggregation_weight` instead.
- The `active_timesteps` parameter of `Calculation` is deprecated and will be removed in a future version. Use the new `sel(time=...)` method on the FlowSystem instead.
- **InvestParameters** parameters renamed for improved clarity around investment and retirement effects:
    - `fix_effects` → `effects_of_investment`
    - `specific_effects` → `effects_of_investment_per_size`
    - `divest_effects` → `effects_of_retirement`
    - `piecewise_effects` → `piecewise_effects_of_investment`
- **Effect** parameters renamed:
    - `minimum_investment` → `minimum_periodic`
    - `maximum_investment` → `maximum_periodic`
    - `minimum_operation` → `minimum_temporal`
    - `maximum_operation` → `maximum_temporal`
    - `minimum_operation_per_hour` → `minimum_per_hour`
    - `maximum_operation_per_hour` → `maximum_per_hour`
- **Component** parameters renamed:
    - `Source.source` → `Source.outputs`
    - `Sink.sink` → `Sink.inputs`
    - `SourceAndSink.source` → `SourceAndSink.outputs`
    - `SourceAndSink.sink` → `SourceAndSink.inputs`
    - `SourceAndSink.prevent_simultaneous_sink_and_source` → `SourceAndSink.prevent_simultaneous_flow_rates`

### Removed

- **Effect share parameters**: The old `specific_share_to_other_effects_*` parameters were replaced WITHOUT DEPRECATION
    - `specific_share_to_other_effects_operation` → `share_from_temporal` (with inverted direction)
    - `specific_share_to_other_effects_invest` → `share_from_periodic` (with inverted direction)

### Bug Fixes

- Enhanced NetCDF I/O with proper attribute preservation for DataArrays
- Improved error handling and validation in serialization processes
- Better type consistency across all framework components
- Added extra validation in `config.py` to improve error handling

### Documentation

- Reorganized mathematical notation docs: moved to lowercase `mathematical-notation/` with subdirectories (`elements/`, `features/`, `modeling-patterns/`)
- Added comprehensive documentation pages: `dimensions.md` (time/period/scenario), `effects-penalty-objective.md`, modeling patterns
- Enhanced all element pages with implementation details, cross-references, and "See Also" sections
- Rewrote README and landing page with clearer vision, roadmap, and universal applicability emphasis
- Removed deprecated `docs/SUMMARY.md`, updated `mkdocs.yml` for new structure
- Tightened docstrings in core modules with better cross-referencing
- Added recipes section to docs

### Known Issues

- IO for single Interfaces/Elements to Datasets might not work properly if the Interface/Element is not part of a fully transformed and connected FlowSystem. This arises from Numeric Data not being stored as xr.DataArray by the user. To avoid this, always use the `to_dataset()` on Elements inside a FlowSystem that's connected and transformed.

### Development

- **Centralized deprecation pattern**: Added `_handle_deprecated_kwarg()` helper method to `Interface` base class that provides reusable deprecation handling with consistent warnings, conflict detection, and optional value transformation. Applied across 5 classes (InvestParameters, Source, Sink, SourceAndSink, Effect) reducing deprecation boilerplate by 72%.
- FlowSystem data management simplified - removed `time_series_collection` pattern in favor of direct timestep properties
- Change modeling hierarchy to allow for more flexibility in future development. This leads to minimal changes in the access and creation of Submodels and their variables.
- Added new module `.modeling` that contains modeling primitives and utilities
- Clearer separation between the main Model and "Submodels"
- Improved access to the Submodels and their variables, constraints and submodels
- Added `__repr__()` for Submodels to easily inspect its content
- Enhanced data handling methods
    - `fit_to_model_coords()` method for data alignment
    - `fit_effects_to_model_coords()` method for effect data processing
    - `connect_and_transform()` method replacing several operations
- **Testing improvements**: Eliminated warnings during test execution
    - Updated deprecated code patterns in tests and examples (e.g., `sink`/`source` → `inputs`/`outputs`, `'H'` → `'h'` frequency)
    - Refactored plotting logic to handle test environments explicitly with non-interactive backends
    - Added comprehensive warning filters in `__init__.py` and `pyproject.toml` to suppress third-party library warnings
    - Improved test fixtures with proper figure cleanup to prevent memory leaks
    - Enhanced backend detection and handling in `plotting.py` for both Matplotlib and Plotly
    - Always run dependent tests in order

---

## [2.2.0] - 2025-10-11
**Summary:** This release is a Configuration and Logging management release.

### Added
- Added `CONFIG.reset()` method to restore configuration to default values
- Added configurable log file rotation settings: `CONFIG.Logging.max_file_size` and `CONFIG.Logging.backup_count`
- Added configurable log format settings: `CONFIG.Logging.date_format` and `CONFIG.Logging.format`
- Added configurable console settings: `CONFIG.Logging.console_width` and `CONFIG.Logging.show_path`
- Added `CONFIG.Logging.Colors` nested class for customizable log level colors using ANSI escape codes (works with both standard and Rich handlers)
- All examples now enable console logging to demonstrate proper logging usage
- Console logging now outputs to `sys.stdout` instead of `sys.stderr` for better compatibility with output redirection

### Breaking Changes
- Console logging is now disabled by default (`CONFIG.Logging.console = False`). Enable it explicitly in your scripts with `CONFIG.Logging.console = True` and `CONFIG.apply()`
- File logging is now disabled by default (`CONFIG.Logging.file = None`). Set a file path to enable file logging

### Changed
- Logging and Configuration management changed
- Improved default logging colors: DEBUG is now gray (`\033[90m`) for de-emphasized messages, INFO uses terminal default color (`\033[0m`) for clean output

### Deprecated
- `change_logging_level()` function is now deprecated in favor of `CONFIG.Logging.level` and `CONFIG.apply()`. Will be removed in version 3.0.0.

### Removed
- Removed unused `config.merge_configs` function from configuration module

### Development
- Greatly expanded test coverage for `config.py` module
- Added `@pytest.mark.xdist_group` to `TestConfigModule` tests to prevent global config interference

---

## [2.1.11] - 2025-10-05
**Summary:** Important bugfix in `Storage` leading to wrong results due to incorrect discharge losses.

### Changed
- Using `h5netcdf` instead of `netCDF4` for dataset I/O operations. This follows the update in `xarray==2025.09.01`

### Bug Fixes
- Fix `charge_state` Constraint in `Storage` leading to incorrect losses in discharge and therefore incorrect charge states and discharge values.

### Dependencies
- Updated `renovate.config` to treat CalVer packages (xarray and dask) with more care
- Updated packaging configuration

---

## [2.1.10] - 2025-09-29
**Summary:** This release is a Documentation and Development release.

### Documentation
- Improved CHANGELOG.md formatting by adding better categories and formating by Gitmoji.
- Added a script to extract the release notes from the CHANGELOG.md file for better organized documentation.

### Development
- Improved `renovate.config`
- Sped up CI by not running examples in every run and using `pytest-xdist`

---

## [2.1.9] - 2025-09-23

**Summary:** Small bugfix release addressing network visualization error handling.

### Bug Fixes
- Fix error handling in network visualization if `networkx` is not installed

---

## [2.1.8] - 2025-09-22

**Summary:** Code quality improvements, enhanced documentation, and bug fixes for heat pump components and visualization features.

### Added
- Extra Check for HeatPumpWithSource.COP to be strictly > 1 to avoid division by zero
- Apply deterministic color assignment by using sorted() in `plotting.py`
- Add missing args in docstrings in `plotting.py`, `solvers.py`, and `core.py`.

### Changed
- Greatly improved docstrings and documentation of all public classes
- Make path handling to be gentle about missing .html suffix in `plotting.py`
- Default for `relative_losses` in `Transmission` is now 0 instead of None
- Setter of COP in `HeatPumpWithSource` now completely overwrites the conversion factors, which is safer.
- Fix some docstrings in plotting.py
- Change assertions to raise Exceptions in `plotting.py`

### Bug Fixes

**Core Components:**
- Fix COP getter and setter of `HeatPumpWithSource` returning and setting wrong conversion factors
- Fix custom compression levels in `io.save_dataset_to_netcdf`
- Fix `total_max` did not work when total min was not used

**Visualization:**
- Fix color scheme selection in network_app; color pickers now update when a scheme is selected

### Documentation
- Fix broken links in docs
- Fix some docstrings in plotting.py

### Development
- Pin dev dependencies to specific versions
- Improve CI workflows to run faster and smarter

---

## [2.1.7] - 2025-09-13

**Summary:** Maintenance release to improve Code Quality, CI and update the dependencies. There are no changes or new features.

### Added
- Added `__version__` to flixopt

### Development
- ruff format the whole Codebase
- Added renovate config
- Added pre-commit
- lint and format in CI
- improved CI
- Updated Dependencies
- Updated Issue Templates

---

## [2.1.6] - 2025-09-02

**Summary:** Enhanced Sink/Source components with multi-flow support and new interactive network visualization.

### Added
- **Network Visualization**: Added `FlowSystem.start_network_app()` and `FlowSystem.stop_network_app()` to easily visualize the network structure of a flow system in an interactive Dash web app
    - *Note: This is still experimental and might change in the future*

### Changed
- **Multi-Flow Support**: `Sink`, `Source`, and `SourceAndSink` now accept multiple `flows` as `inputs` and `outputs` instead of just one. This enables modeling more use cases with these classes
- **Flow Control**: Both `Sink` and `Source` now have a `prevent_simultaneous_flow_rates` argument to prevent simultaneous flow rates of more than one of their flows

### Deprecated
- For the classes `Sink`, `Source` and `SourceAndSink`: `.sink`, `.source` and `.prevent_simultaneous_sink_and_source` are deprecated in favor of the new arguments `inputs`, `outputs` and `prevent_simultaneous_flow_rates`

### Bug Fixes
- Fixed testing issue with new `linopy` version 0.5.6

### Development
- Added dependency "nbformat>=4.2.0" to dev dependencies to resolve issue with plotly CI

---

## [2.1.5] - 2025-07-08

### Bug Fixes
- Fixed Docs deployment

---

## [2.1.4] - 2025-07-08

### Bug Fixes
- Fixing release notes of 2.1.3, as well as documentation build.

---

## [2.1.3] - 2025-07-08

### Bug Fixes
- Using `Effect.maximum_operation_per_hour` raised an error, needing an extra timestep. This has been fixed thanks to @PRse4.

---

## [2.1.2] - 2025-06-14

### Bug Fixes
- Storage losses per hour were not calculated correctly, as mentioned by @brokenwings01. This might have led to issues when modeling large losses and long timesteps.
    - Old implementation:     $c(\text{t}_{i}) \cdot (1-\dot{\text{c}}_\text{rel,loss}(\text{t}_i)) \cdot \Delta \text{t}_{i}$
    - Correct implementation: $c(\text{t}_{i}) \cdot (1-\dot{\text{c}}_\text{rel,loss}(\text{t}_i)) ^{\Delta \text{t}_{i}}$

### Known Issues
- Just to mention: Plotly >= 6 may raise errors if "nbformat" is not installed. We pinned plotly to <6, but this may be fixed in the future.

---

## [2.1.1] - 2025-05-08

### Changed
- Improved docstring and tests

### Bug Fixes
- Fixed bug in the `_ElementResults.constraints` not returning the constraints but rather the variables

---
## [2.1.0] - 2025-04-11

### Added
- Python 3.13 support added
- Logger warning if relative_minimum is used without on_off_parameters in Flow
- Greatly improved internal testing infrastructure by leveraging linopy's testing framework

### Breaking Changes
- Restructured the modeling of the On/Off state of Flows or Components
    - Variable renaming: `...|consecutive_on_hours` → `...|ConsecutiveOn|hours`
    - Variable renaming: `...|consecutive_off_hours` → `...|ConsecutiveOff|hours`
    - Constraint renaming: `...|consecutive_on_hours_con1` → `...|ConsecutiveOn|con1`
    - Similar pattern for all consecutive on/off constraints

### Bug Fixes
- Fixed the lower bound of `flow_rate` when using optional investments without OnOffParameters
- Fixed bug that prevented divest effects from working
- Added lower bounds of 0 to two unbounded vars (numerical improvement)

---

## [2.0.1] - 2025-04-10

### Added
- Logger warning if relative_minimum is used without on_off_parameters in Flow

### Bug Fixes
- Replace "|" with "__" in filenames when saving figures (Windows compatibility)
- Fixed bug that prevented the load factor from working without InvestmentParameters

## [2.0.0] - 2025-03-29

**Summary:** 💥 **MAJOR RELEASE** - Complete framework migration from Pyomo to Linopy with redesigned architecture.

### Added

**Model Capabilities:**
- Full model serialization support - save and restore unsolved Models
- Enhanced model documentation with YAML export containing human-readable mathematical formulations
- Extend flixopt models with native linopy language support
- Full Model Export/Import capabilities via linopy.Model

**Results & Data:**
- Unified solution exploration through `Calculation.results` attribute
- Compression support for result files
- `to_netcdf/from_netcdf` methods for FlowSystem and core components
- xarray integration for TimeSeries with improved datatypes support

### Breaking Changes

**Framework Migration:**
- **Optimization Engine**: Complete migration from Pyomo to Linopy optimization framework
- **Package Import**: Framework renamed from flixOpt to flixopt (`import flixopt as fx`)
- **Data Architecture**: Redesigned data handling to rely on xarray.Dataset throughout the package
- **Results System**: Results handling completely redesigned with new `CalculationResults` class

**Variable Structure:**
- Restructured the modeling of the On/Off state of Flows or Components
    - Variable renaming: `...|consecutive_on_hours` → `...|ConsecutiveOn|hours`
    - Variable renaming: `...|consecutive_off_hours` → `...|ConsecutiveOff|hours`
    - Constraint renaming: `...|consecutive_on_hours_con1` → `...|ConsecutiveOn|con1`
    - Similar pattern for all consecutive on/off constraints

### Removed
- **Pyomo dependency** (replaced by linopy)
- **Period concepts** in time management (simplified to timesteps)

### Bug Fixes
- Improved infeasible model detection and reporting
- Enhanced time series management and serialization
- Reduced file size through improved compression

### Documentation
- Google Style Docstrings throughout the codebase
