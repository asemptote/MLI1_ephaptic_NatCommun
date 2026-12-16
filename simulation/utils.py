from functools import partial, reduce

import numpy as np
import pandas as pd


def starstar(mapfn, f, kwargs_list) -> list:
    return mapfn(partial(apply_kwargs, f), kwargs_list)


def apply_kwargs(f, kwargs):
    return f(**kwargs)


def arr_mod(arr, k, offset=0, std=False):
    arr = np.asarray(arr)
    if k + offset >= arr.shape[-1]:
        return arr
    reshaped_arr = arr[
        ..., offset : arr.shape[-1] - ((arr.shape[-1] - offset) % k)
    ].reshape([*arr.shape[:-1], -1, k])
    mean_arr = reshaped_arr.mean(axis=-2)
    if std:
        std_arr = reshaped_arr.std(axis=-2)
        return mean_arr, std_arr
    return mean_arr


def select_subset(pos, xyz_dist):
    pos_subset = []
    pos_subset_iloc = []
    for pt_idx, pt in enumerate(pos):
        if all(
            between(abs(p - p_subset), dist)
            for pt_subset in pos_subset
            for p, p_subset, dist in zip(pt, pt_subset, xyz_dist)
        ):
            pos_subset.append(pt)
            pos_subset_iloc.append(pt_idx)
    return np.array(pos_subset_iloc)


def between(x, interval):
    return (x >= interval[0]) & (x <= interval[1])


def draw_samples_between(draw_func, interval, *args, **kwargs):
    args = list(args)
    samples = draw_func(*args, **kwargs)
    redraw_mask = ~between(samples, interval)
    redraw_count = np.sum(redraw_mask)
    while redraw_count > 0:
        if "size" in kwargs:
            kwargs["size"] = redraw_count
        else:
            args[-1] = redraw_count
        samples[redraw_mask] = draw_func(*args, **kwargs)
        redraw_mask = ~between(samples, interval)
        redraw_count = np.sum(redraw_mask)
    return samples


def expand_grid(series_list: list[pd.Series | pd.DataFrame]) -> pd.DataFrame:
    if len(series_list) == 1:
        return pd.DataFrame(series_list[0])
    return reduce(partial(pd.merge, how="cross"), series_list)


def recursive_update(d, u):
    for k, v in u.items():
        if isinstance(v, dict) and k in d and isinstance(d[k], dict):
            recursive_update(d[k], v)
        else:
            d[k] = v


def diff_exp(t, tau_r, tau_d, tau_l):
    return (
        np.clip(np.exp(-(t - tau_l) / tau_d) - np.exp(-(t - tau_l) / tau_r), 0, None)
        * (tau_d / tau_r) ** (tau_d / (tau_d - tau_r))
        * tau_r
        / (tau_d - tau_r)
    )
