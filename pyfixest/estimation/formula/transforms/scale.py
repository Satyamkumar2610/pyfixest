"""Missing-value aware `center()` and `scale()` formula transforms."""

from __future__ import annotations

from typing import Any

import numpy as np
from formulaic.utils.stateful_transforms import stateful_transform


@stateful_transform
def scale(
    data: Any,
    center: bool | Any = True,
    scale: bool | Any = True,
    ddof: float = 1,
    _state: dict = {},  # noqa: B006  (replaced by the stateful transform)
) -> np.ndarray:
    """
    Center and rescale `data`, ignoring missing values.

    Drop-in replacement for formulaic's `scale()` that computes the mean and
    the standard deviation over the non-missing values only, as R's `scale()`
    does. Missing values stay missing, so only the rows where `data` is
    missing are dropped from the estimation sample. With formulaic's version,
    a single missing value turns the whole transformed column into missing
    values and removes every row.

    Write `scale(x)` or `center(x)` inside a formula passed to `pf.feols()`
    or another estimation function rather than calling it directly. The
    learned mean and scale are stored, so `predict(newdata=...)` reuses the
    values from the estimation data.

    Parameters
    ----------
    data : array-like
        Values to transform.
    center : bool or array-like, default True
        Whether to subtract the mean, or the values to subtract.
    scale : bool or array-like, default True
        Whether to divide by the standard deviation, or the values to divide by.
    ddof : float, default 1
        Delta degrees of freedom of the standard deviation.

    Returns
    -------
    np.ndarray
        The transformed values.
    """
    data = np.asarray(data, dtype=float)

    if "ddof" not in _state:
        _state["ddof"] = ddof
    else:
        ddof = _state["ddof"]

    if "center" not in _state:
        if isinstance(center, bool):
            _state["center"] = np.nanmean(data, axis=0) if center else None
        else:
            _state["center"] = np.asarray(center)
    if _state["center"] is not None:
        data = data - _state["center"]

    if "scale" not in _state:
        if isinstance(scale, bool):
            if scale:
                n_observed = np.sum(~np.isnan(data), axis=0)
                _state["scale"] = np.sqrt(
                    np.nansum(data**2, axis=0) / (n_observed - ddof)
                )
            else:
                _state["scale"] = None
        else:
            _state["scale"] = np.asarray(scale)
    if _state["scale"] is not None:
        data = data / _state["scale"]

    return data


@stateful_transform
def center(data: Any, _state: dict = {}) -> np.ndarray:  # noqa: B006
    """
    Subtract the mean of `data`, ignoring missing values.

    See `scale()` for details.
    """
    return scale(data, scale=False, _state=_state)
