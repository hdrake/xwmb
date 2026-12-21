"""Binning in lambda with one mean-preserving linear profile per layer.

A budget only closes if every term is binned the same way. Here lambda varies
linearly with mass across each model layer, about the layer's own mean, with a
slope taken from the neighbouring layers (centred, thickness-weighted, unlimited;
one-sided in the top and bottom layers). A tendency of lambda gets a profile from
the *same* operator. Because that operator is linear in the data, the binned
tendency is exactly the rate of change of the binned mass at fixed thickness, and
each layer's total is conserved.

Mass, transports and mass sources are uniform in mass within a layer. A
cumulative term is averaged exactly over each lambda bin, as the transformation
rates are, rather than taken as the mean of the values at the two bin edges.

Layers no thicker than ``min_thickness`` have no meaningful profile (their
tendency per unit mass is unbounded), so their contents are first merged into the
nearest thicker layer above, or the first one below if there is none.
"""

import numba
import numpy as np
import xarray as xr

from .coordinates import rechunk_full

__all__ = ["MIN_THICKNESS", "bin_content", "bin_cumulative"]

#: Default thickness (in the units of the thickness variable) below which a layer
#: is merged with its neighbour before profiles are built.
MIN_THICKNESS = 0.1

_CONTENT, _TENDENCY, _LESS_THAN, _GREATER_THAN = range(4)


@numba.njit(nogil=True, cache=False)
def _merge(lam, h, x, min_thickness, l, m, q):
    """Pack the usable layers of a column into ``l, m, q``; return their number.

    ``l`` is the mean lambda, ``m`` the thickness and ``q`` the summed content.
    """
    n = -1
    pending_l = pending_m = pending_q = 0.0  # thin layers above the first thick one
    for k in range(lam.size):
        if not (h[k] > 0.0) or np.isnan(lam[k]):
            # No thickness: nothing to build a profile from, but keep the content.
            hk, lk = 0.0, 0.0
        else:
            hk, lk = h[k], lam[k]
        xk = 0.0 if np.isnan(x[k]) else x[k]
        if hk > min_thickness:
            n += 1
            l[n], m[n], q[n] = lk * hk, hk, xk
            if n == 0:
                l[0] += pending_l
                m[0] += pending_m
                q[0] += pending_q
        elif n < 0:
            pending_l += lk * hk
            pending_m += hk
            pending_q += xk
        else:
            l[n] += lk * hk
            m[n] += hk
            q[n] += xk
    if n < 0:
        if pending_m <= 0.0:
            return 0
        n = 0
        l[0], m[0], q[0] = pending_l, pending_m, pending_q
    for k in range(n + 1):
        l[k] /= m[k]
    return n + 1


@numba.njit(nogil=True, cache=False)
def _slope(x, m, n, k):
    """Change of ``x`` across layer ``k``: a linear operator on ``x``."""
    up, dn = max(k - 1, 0), min(k + 1, n - 1)
    if up == dn:
        return 0.0
    distance = 0.0
    if up < k:
        distance += 0.5 * (m[up] + m[k])
    if dn > k:
        distance += 0.5 * (m[k] + m[dn])
    return (x[dn] - x[up]) * m[k] / distance


@numba.njit(nogil=True, cache=False)
def _ramp(t, lo, hi):
    """Integral up to ``t`` of the fraction of a layer spanning lo..hi below it."""
    if t <= lo:
        return 0.0
    if t >= hi:
        return t - 0.5 * (lo + hi)
    return 0.5 * (t - lo) ** 2 / (hi - lo)


@numba.njit(nogil=True, cache=False)
def _bin_columns(lam, h, x, edges, mode, min_thickness, out):
    nz, nb = lam.shape[1], edges.size - 1
    l, m, q = np.empty(nz), np.empty(nz), np.empty(nz)
    for c in range(lam.shape[0]):
        n = _merge(lam[c], h[c], x[c], min_thickness, l, m, q)
        if mode == _TENDENCY:
            for k in range(n):
                q[k] /= m[k]
        whole = 0.0  # content of the layers entirely below the current bin
        step = np.zeros(nb + 1)
        for k in range(n):
            dl = _slope(l, m, n, k)
            l0 = l[k] - 0.5 * dl
            lo, hi = min(l0, l0 + dl), max(l0, l0 + dl)
            first = max(np.searchsorted(edges, lo, side="right") - 1, 0)
            dq = _slope(q, m, n, k) if mode == _TENDENCY else 0.0
            if mode in (_CONTENT, _TENDENCY):
                scale = m[k] if mode == _TENDENCY else 1.0
                for b in range(first, nb):
                    if edges[b] > hi:
                        break
                    if hi == lo:
                        if edges[b] <= lo < edges[b + 1]:
                            out[c, b] += scale * q[k]
                        continue
                    s0 = min(max((edges[b] - l0) / dl, 0.0), 1.0)
                    s1 = min(max((edges[b + 1] - l0) / dl, 0.0), 1.0)
                    if s0 > s1:
                        s0, s1 = s1, s0
                    mean = q[k] + dq * (0.5 * (s0 + s1) - 0.5)
                    out[c, b] += scale * mean * (s1 - s0)
            else:
                for b in range(first, nb):
                    if edges[b] >= hi:
                        step[b] += q[k]  # below this bin and every later one
                        break
                    width = edges[b + 1] - edges[b]
                    below = (_ramp(edges[b + 1], lo, hi) - _ramp(edges[b], lo, hi)) / width
                    out[c, b] += q[k] * below
        if mode in (_LESS_THAN, _GREATER_THAN):
            total = 0.0
            for k in range(n):
                total += q[k]
            for b in range(nb):
                whole += step[b]
                out[c, b] += whole
                if mode == _GREATER_THAN:
                    out[c, b] = total - out[c, b]


def _bin(lam, h, x, edges, mode, min_thickness):
    shape = np.broadcast_shapes(lam.shape, h.shape, x.shape)
    columns = [
        np.ascontiguousarray(np.broadcast_to(a, shape), dtype=np.float64).reshape(
            -1, shape[-1]
        )
        for a in (lam, h, x)
    ]
    out = np.zeros((columns[0].shape[0], edges.size - 1))
    _bin_columns(*columns, edges, mode, min_thickness, out)
    return out.reshape(shape[:-1] + (edges.size - 1,))


def _apply(grid, da, lam, h, target_coords, axis, mode, min_thickness, edges=None):
    zdim = grid.axes[axis].coords["center"]
    center = target_coords["center"]
    if edges is None:
        edges = grid._ds[target_coords["outer"]].values
        centers = grid._ds[center]
    else:
        centers = 0.5 * (np.asarray(edges)[1:] + np.asarray(edges)[:-1])
    edges = np.asarray(edges, dtype=np.float64)
    if not np.all(np.diff(edges) > 0):
        raise ValueError("The lambda bin edges must be strictly increasing.")
    return xr.apply_ufunc(
        _bin,
        rechunk_full(lam, zdim),
        rechunk_full(h, zdim),
        rechunk_full(da, zdim),
        kwargs=dict(edges=edges, mode=mode, min_thickness=float(min_thickness)),
        input_core_dims=[[zdim]] * 3,
        output_core_dims=[[center]],
        dask="parallelized",
        output_dtypes=[np.float64],
        dask_gufunc_kwargs=dict(output_sizes={center: edges.size - 1}),
    ).assign_coords({center: centers})


def bin_content(
    grid, da, lam, h, target_coords, axis="Z", tendency=False,
    min_thickness=MIN_THICKNESS, edges=None,
):
    """Sum a layer-integrated quantity into lambda bins.

    Parameters
    ----------
    da : xr.DataArray
        Vertically-extensive quantity on ``axis`` centers.
    lam, h : xr.DataArray
        Layer-mean lambda and layer thickness at the same horizontal points.
    tendency : bool (default: False)
        Whether ``da`` is a (thickness-integrated) tendency of lambda, which then
        varies within the layer as lambda does, rather than being uniform.
    edges : array, optional
        Bin edges, if not those of ``target_coords`` in the dataset.
    """
    mode = _TENDENCY if tendency else _CONTENT
    return _apply(grid, da, lam, h, target_coords, axis, mode, min_thickness, edges)


def bin_cumulative(
    grid, da, lam, h, target_coords, axis="Z", greater_than=False,
    min_thickness=MIN_THICKNESS,
):
    """Amount of ``da`` in waters below (or above) lambda*, averaged over each bin.

    Everything beyond the outermost bin edges is included, so the result does not
    depend on how far the bins extend.
    """
    mode = _GREATER_THAN if greater_than else _LESS_THAN
    return _apply(grid, da, lam, h, target_coords, axis, mode, min_thickness)
