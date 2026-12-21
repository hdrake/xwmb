"""Every term of a budget is binned in lambda the same way (:mod:`xwmb.profiles`)."""

import numpy as np
import pytest
import xarray as xr
import xbudget
import xgcm

import xwmb
from xwmb import profiles

from .synthetic import mask_from_cells, synthetic_recipe

RHO, DT = 1000.0, 3600.0
EDGES = np.arange(0.0, 30.0, 0.5)


def make_uneven_grid(transports=False, nx=6, ny=5, nz=12, seed=0):
    """A stratified box with uneven layers, mixed by one smooth tendency.

    Thickness is fixed and there is no mass source, so without transports the
    tendency alone changes the census between the two snapshots.
    """
    rng = np.random.default_rng(seed)
    h = np.geomspace(5, 200, nz)[None, :, None, None]
    h = h * rng.uniform(0.7, 1.3, (1, nz, ny, nx))
    z = h.cumsum(1) - h / 2
    lam = 2 + rng.uniform(15, 25, (1, 1, ny, nx)) * np.exp(-z / 500)
    lamdot = 1e-6 * np.cos(np.pi * z / h.sum(1, keepdims=True))

    ds = xr.Dataset(
        coords={
            "xh": np.arange(nx) + 0.5,
            "xq": np.arange(nx + 1.0),
            "yh": np.arange(ny) + 0.5,
            "yq": np.arange(ny + 1.0),
            "zl": np.arange(nz) + 0.5,
            "zi": np.arange(nz + 1.0),
            "time": [DT / 2],
            "time_bounds": [0.0, DT],
        }
    )
    ds = ds.assign_coords(
        geolon=ds.xh.broadcast_like(ds.yh).transpose("yh", "xh"),
        geolat=ds.yh.broadcast_like(ds.xh).transpose("yh", "xh"),
        geolon_c=ds.xq.broadcast_like(ds.yq).transpose("yq", "xq"),
        geolat_c=ds.yq.broadcast_like(ds.xq).transpose("yq", "xq"),
    )
    dims = ("time", "zl", "yh", "xh")
    bounds = ("time_bounds",) + dims[1:]
    ds["areacello"] = (dims[2:], np.ones((ny, nx)), {"units": "m2"})
    ds["sigma"] = (dims, lam, {"units": "1"})
    ds["thkcello"] = (dims, h, {"units": "m"})
    half = lamdot * DT / 2
    ds["sigma_bounds"] = (bounds, np.concatenate([lam - half, lam + half]))
    ds["thkcello_bounds"] = (bounds, np.repeat(h, 2, 0), {"units": "m"})
    ds["tend"] = (dims, RHO * h * lamdot, {"units": "kg s-1"})
    scale = 1.0 if transports else 0.0
    ds["umo"] = (
        ("time", "zl", "yh", "xq"),
        scale * rng.standard_normal((1, nz, ny, nx + 1)),
        {"units": "kg s-1"},
    )
    ds["vmo"] = (
        ("time", "zl", "yq", "xh"),
        scale * rng.standard_normal((1, nz, ny + 1, nx)),
        {"units": "kg s-1"},
    )
    return xgcm.Grid(
        ds,
        coords={
            "X": {"center": "xh", "outer": "xq"},
            "Y": {"center": "yh", "outer": "yq"},
            "Z": {"center": "zl", "outer": "zi"},
        },
        padding={"X": "extend", "Y": "extend", "Z": "extend"},
        metrics={("X", "Y"): "areacello"},
        autoparse_metadata=False,
    )


def _budget(grid, region=None, bins=EDGES, **kwargs):
    init = {k: kwargs.pop(k) for k in ("method", "min_thickness") if k in kwargs}
    recipe = synthetic_recipe()
    xbudget.collect_budgets(grid, recipe)
    wmb = xwmb.WaterMassBudget(grid, recipe, region, rho_ref=RHO, **init)
    return wmb, wmb.mass_budget("tracer", bins=bins, **kwargs).compute()


def _relative_residual(wmt):
    return float(
        np.sqrt((wmt.residual**2).mean() / (wmt.material_transformation**2).mean())
    )


# ---------------------------------------------------------------------------
# The budget
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("greater_than", [False, True])
@pytest.mark.parametrize("integrate", [False, True])
@pytest.mark.parametrize("width", [0.1, 0.5, 2.0])
def test_residual_vanishes_when_one_tendency_explains_everything(
    width, integrate, greater_than
):
    _, wmt = _budget(
        make_uneven_grid(),
        bins=np.arange(0.0, 30.0, width),
        integrate=integrate,
        greater_than=greater_than,
    )
    assert float(np.abs(wmt.mass_tendency).max()) > 0
    assert _relative_residual(wmt) < 1e-3


@pytest.mark.parametrize("method", ["xgcm", "xhistogram"])
def test_the_older_methods_leave_a_residual(method):
    """What the default is there to avoid: this is not a property of the data."""
    _, wmt = _budget(make_uneven_grid(), method=method)
    assert _relative_residual(wmt) > 0.02


def test_method_is_recorded_and_default_is_linear():
    _, default = _budget(make_uneven_grid())
    _, linear = _budget(make_uneven_grid(), method="linear")
    assert default.tendency.attrs["xwmt_method"] == "linear"
    xr.testing.assert_allclose(default, linear)


def test_a_model_coordinate_is_not_rebinned(fold_grid):
    for method in ("default", "linear"):
        recipe = synthetic_recipe()
        xbudget.collect_budgets(fold_grid, recipe)
        wmb = xwmb.WaterMassBudget(fold_grid, recipe, rho_ref=1.0, method=method)
        wmt = wmb.mass_budget("tracer")
        assert wmt.tendency.attrs["xwmt_method"] == "xgcm"


def test_transport_methods_agree():
    cells = [(j, i) for j in (1, 2, 3) for i in (1, 2, 3)]
    conv = []
    for along_section in (True, False):
        grid = make_uneven_grid(transports=True)
        _, wmt = _budget(
            grid, mask_from_cells(grid, cells), along_section=along_section
        )
        conv.append(wmt.convergent_mass_transport.squeeze().values)
    assert np.abs(conv[0]).max() > 0
    np.testing.assert_allclose(conv[0], conv[1], atol=1e-10)


def test_cumulative_terms_do_not_depend_on_the_extent_of_the_bins():
    """Water beyond the outermost bins still belongs to the water mass."""
    _, full = _budget(make_uneven_grid(), greater_than=True)
    _, part = _budget(make_uneven_grid(), greater_than=True, bins=EDGES[10:31])
    np.testing.assert_allclose(
        part.mass_bounds.values,
        full.mass_bounds.sel(sigma_l_target=part.sigma_l_target).values,
    )
    assert _relative_residual(part) < 1e-3


def test_direct_transformations_accept_their_own_bins():
    """xwmt's own entry points work without a `mass_budget` call first."""
    grid = make_uneven_grid()
    recipe = synthetic_recipe()
    xbudget.collect_budgets(grid, recipe)
    wmb = xwmb.WaterMassBudget(grid, recipe, rho_ref=RHO)
    wmt = wmb.integrate_transformations("tracer", bins=EDGES)
    total = float((wmt.tendency * np.diff(EDGES)).sum())
    np.testing.assert_allclose(total, -float(grid._ds.tend.sum()), rtol=1e-10)


# ---------------------------------------------------------------------------
# The kernel
# ---------------------------------------------------------------------------


@pytest.fixture
def columns():
    rng = np.random.default_rng(1)
    lam = rng.uniform(3.0, 12.0, (20, 8))  # neither monotonic nor within the bins
    lam[0] = 6.0  # uniform, exactly on an edge
    return lam, rng.uniform(1.0, 5.0, lam.shape), rng.normal(size=lam.shape)


KERNEL_EDGES = np.arange(4.0, 11.01, 0.5)


def _kernel(lam, h, x, mode, edges=KERNEL_EDGES, min_thickness=0.1):
    return profiles._bin(lam, h, x, edges, mode, min_thickness)


def _sample(x, h, n=20000):
    """The layer profiles, evaluated at ``n`` points per layer."""
    s = (np.arange(n) + 0.5) / n
    up = np.maximum(np.arange(x.shape[1]) - 1, 0)
    dn = np.minimum(np.arange(x.shape[1]) + 1, x.shape[1] - 1)
    mid = np.cumsum(h, 1) - h / 2
    slope = (x[:, dn] - x[:, up]) / (mid[:, dn] - mid[:, up]) * h
    return x[..., None] + slope[..., None] * (s - 0.5)


def test_kernel_against_brute_force(columns):
    lam, h, x = (a[1:5] for a in columns)
    L, Q = _sample(lam, h), _sample(x / h, h)
    bins = list(zip(KERNEL_EDGES[:-1], KERNEL_EDGES[1:]))

    def total(weight, per_layer):
        return (per_layer[..., None] * weight).mean(-1).sum(-1)

    content = [total((L >= a) & (L < b), x) for a, b in bins]
    tendency = [total(Q * ((L >= a) & (L < b)), h) for a, b in bins]
    less = [total(np.clip((b - L) / (b - a), 0, 1), x) for a, b in bins]
    greater = [total(np.clip((L - a) / (b - a), 0, 1), x) for a, b in bins]
    for mode, want in (
        (profiles._CONTENT, content),
        (profiles._TENDENCY, tendency),
        (profiles._LESS_THAN, less),
        (profiles._GREATER_THAN, greater),
    ):
        np.testing.assert_allclose(
            _kernel(lam, h, x, mode), np.stack(want, -1), atol=2e-3
        )


@pytest.mark.parametrize("mode", [profiles._CONTENT, profiles._TENDENCY])
def test_kernel_conserves_each_column(columns, mode):
    wide = np.linspace(-100.0, 100.0, 77)
    binned = _kernel(*columns, mode, edges=wide)
    np.testing.assert_allclose(binned.sum(-1), columns[2].sum(-1), rtol=1e-10)


def test_thin_and_missing_layers_keep_their_contents_but_not_a_profile():
    wide = np.linspace(-100.0, 100.0, 2001)
    lam = np.array([[50.0, 10.0, 90.0, 8.0, np.nan]])
    h = np.array([[1e-9, 10.0, 0.0, 10.0, np.nan]])
    x = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]])
    binned = _kernel(lam, h, x, profiles._TENDENCY, edges=wide)
    np.testing.assert_allclose(binned.sum(), 15.0)
    merged = _kernel(
        np.array([[10.0, 8.0]]),
        np.array([[10.0, 10.0]]),
        np.array([[6.0, 9.0]]),
        profiles._TENDENCY,
        edges=wide,
    )
    np.testing.assert_allclose(binned, merged, atol=1e-6)


def test_dry_columns_are_empty():
    lam, h = np.full((1, 3), np.nan), np.zeros((1, 3))
    for mode in range(4):
        assert (_kernel(lam, h, np.ones((1, 3)), mode) == 0.0).all()
