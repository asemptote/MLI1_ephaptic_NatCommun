"""Plotting and animation stages for the xcorr explorers (net_explore_xcorr.ipynb)."""

import re
from functools import partial
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib import pyplot as plt

import net_analysis
from net_analysis_xcorr import (
    mean_rate_summary,
    normalise_xcorr,
    orient_pairs,
    pair_index_of,
    symmetrise_pairs,
)


def igor_wave_name(*parts):
    """Igor rejects names containing dots or signs (a lag like "-0.2", a float group level
    like "10.0"), so every non-word character collapses to "_". Signs survive as a leading
    "_" (so -5 and 5 do not collide). Callers prefix a letter token (e.g. "rec", "mean")
    since Igor also rejects a leading digit.
    """
    return re.sub(r"\W", "_", "_".join(str(part) for part in parts))


def write_scatter_waves(out_dir, df, value_cols, group_col, tag):
    value_cols = list(value_cols)
    if group_col is None or group_col not in df.columns:
        df[value_cols].to_csv(out_dir / f"{tag}.csv", index=False)
        return
    wave_cols, legend_rows = {}, []
    for level, group in df.groupby(group_col):
        token = igor_wave_name(level)
        for col in value_cols:
            wave_cols[f"{col}_{token}"] = group[col].reset_index(drop=True)
        legend_rows.append({"group_var": group_col, "level": level, "token": token})
    pd.DataFrame(wave_cols).to_csv(out_dir / f"{tag}.csv", index=False)
    pd.DataFrame(legend_rows).to_csv(out_dir / f"{tag}_legend.csv", index=False)


def write_scatter_pivot(out_dir, df, value_cols, index_cols, group_col, tag):
    wide = df.pivot(index=index_cols, columns=group_col, values=list(value_cols))
    wide.columns = [f"{value}_{igor_wave_name(level)}" for value, level in wide.columns]
    wide.sort_index().reset_index().to_csv(out_dir / f"{tag}.csv", index=False)
    levels = pd.Index(df[group_col].unique()).sort_values()
    pd.DataFrame(
        {
            "group_var": group_col,
            "level": levels,
            "token": [igor_wave_name(level) for level in levels],
        }
    ).to_csv(out_dir / f"{tag}_legend.csv", index=False)


def _step_spatial_map(data, i, c_list, title_list):
    data["points"].set_array(c_list[i])
    data["fig"].suptitle(title_list[i], fontsize=16)
    return (data["points"],)


def _setup_spatial_map(i, x, y, c_list, vmin, vmax, size_pt, alpha, xlabel, ylabel):
    aspect = (max(y) - min(y)) / (max(x) - min(x))
    fig, ax = plt.subplots(figsize=(6, 6 * np.sqrt(aspect)), constrained_layout=True)
    ax.set_aspect("equal", adjustable="box")
    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    points = ax.scatter(
        x, y, size_pt**2, c_list[i], cmap="rocket_r", norm=norm, alpha=alpha
    )
    cbar = fig.colorbar(points, ax=ax)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.axvline(x=0, color="grey", linestyle="--")
    ax.axhline(y=0, color="grey", linestyle="--")
    return dict(fig=fig, ax=ax, points=points)


def plot_spatial_map(
    cellpair_df,
    lags_ms,
    dims="xy",
    quantiles=[0.05, 0.95],
    size_pt=50,
    alpha=0.5,
    fname=None,
    num_chunks=4,
    fps=10,
):
    xcorrs_wide = pd.DataFrame(
        cellpair_df["xcorr"].tolist(),
        index=cellpair_df.index,
        columns=pd.Series(lags_ms, name="lag_ms"),
    )
    xcorrs_flat = xcorrs_wide.to_numpy().flatten()
    quantiles = np.quantile(xcorrs_flat[~np.isnan(xcorrs_flat)], quantiles)
    return net_analysis.make_animation(
        setup_fn=partial(
            _setup_spatial_map,
            x=cellpair_df[f"d{dims[0]}_um"],
            y=cellpair_df[f"d{dims[1]}_um"],
            c_list=xcorrs_wide.to_numpy().T,
            vmin=quantiles[0],
            vmax=quantiles[1],
            size_pt=size_pt,
            alpha=alpha,
            xlabel=f"d{dims[0]} (um)",
            ylabel=f"d{dims[1]} (um)",
        ),
        step_fn=partial(
            _step_spatial_map,
            c_list=xcorrs_wide.to_numpy().T,
            title_list=[f"lag = {col:.2f} ms" for col in xcorrs_wide.columns],
        ),
        indices=range(xcorrs_wide.shape[1]),
        fname=fname,
        num_chunks=num_chunks,
        fps=fps,
    )


def post_spikes_per_trigger(raw_wide, hist_sum_pre, window_ms):
    windowed = (
        raw_wide.loc[:, min(window_ms) : max(window_ms)] if window_ms else raw_wide
    )
    return windowed.sum(axis=1).to_numpy() / hist_sum_pre


def draw_population_average(
    point_df,
    x,
    y,
    group_var,
    net_rows,
    palette,
    style_ax,
    figsize,
    x_label,
    y_label,
    lims,
    color_value=None,
    cmap=None,
    clim=None,
    color_label=None,
    alpha=None,
):
    import seaborn as sns

    mean_cols = [x, y] + ([color_value] if color_value else [])
    agg = point_df.groupby("rec_idx", as_index=False)[mean_cols].mean()
    fig, ax = plt.subplots(figsize=figsize)
    if group_var is not None and group_var in net_rows.columns:
        agg[group_var] = net_rows[group_var].reindex(agg["rec_idx"]).to_numpy()
        other_cols = [c for c in net_rows.columns if c != group_var]
        agg["series"] = (
            net_rows[other_cols].reindex(agg["rec_idx"]).apply(tuple, axis=1).to_numpy()
            if other_cols
            else 0
        )
        for _, series_points in agg.groupby("series", sort=False):
            series_points = series_points.sort_values(group_var)
            ax.plot(
                series_points[x],
                series_points[y],
                color="lightgray",
                linewidth=1,
                zorder=1,
            )
    if color_value is not None:
        vmin, vmax = clim if clim else (None, None)
        points = ax.scatter(
            agg[x],
            agg[y],
            c=agg[color_value],
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            alpha=alpha,
            zorder=2,
        )
        fig.colorbar(points, ax=ax, label=color_label)
    elif group_var is not None and group_var in net_rows.columns:
        sns.scatterplot(
            data=agg,
            x=x,
            y=y,
            hue=group_var,
            palette=palette,
            alpha=alpha,
            zorder=2,
            ax=ax,
        )
    else:
        sns.scatterplot(data=agg, x=x, y=y, alpha=alpha, ax=ax)
    style_ax(ax)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    if lims:
        ax.set(xlim=lims[0], ylim=lims[1])
    return fig


def draw_window_scatter(
    xcorrs_wide, net_rows, scatter, group_var, palette, bin_size_ms, style_ax, figsize
):
    import seaborn as sns

    x_window_ms, y_window_ms = scatter["windows_ms"]
    scatter_lims = scatter.get("lims")
    scatter_df = pd.DataFrame(index=xcorrs_wide.index).join(net_rows)
    x_reverse_flag = x_window_ms[0] > x_window_ms[1]
    if x_reverse_flag:
        x_window_ms = (x_window_ms[1], x_window_ms[0])
    y_reverse_flag = y_window_ms[0] > y_window_ms[1]
    if y_reverse_flag:
        y_window_ms = (y_window_ms[1], y_window_ms[0])
    scatter_df["x"] = (
        (-1 if x_reverse_flag else 1)
        * xcorrs_wide.loc[:, x_window_ms[0] : x_window_ms[1]].sum(axis=1)
        * bin_size_ms
        / 1000
    )
    scatter_df["y"] = (
        (-1 if y_reverse_flag else 1)
        * xcorrs_wide.loc[:, y_window_ms[0] : y_window_ms[1]].sum(axis=1)
        * bin_size_ms
        / 1000
    )
    scatter_df = scatter_df.reset_index().assign(
        pair_name=lambda df: df["pop_name_pre"] + "-" + df["pop_name_post"]
    )
    fig_scatter, ax = plt.subplots(figsize=figsize)
    sns.scatterplot(
        data=scatter_df, x="x", y="y", hue=group_var, palette=palette, ax=ax
    )
    style_ax(ax)
    ax.set_xlabel(
        f"spikes * sec ({x_window_ms} ms)" + (" (reversed)" if x_reverse_flag else "")
    )
    ax.set_ylabel(
        f"spikes * sec ({y_window_ms} ms)" + (" (reversed)" if y_reverse_flag else "")
    )
    if scatter_lims:
        ax.set(xlim=scatter_lims[0], ylim=scatter_lims[1])
    return {"scatter": fig_scatter}


def draw_rate_scatter(
    raw_wide,
    pair_idx,
    net_rows,
    hist_sum_pre,
    pre_rate_Hz,
    post_rate_Hz,
    rate_scatter,
    group_var,
    palette,
    style_ax,
    figsize,
    sim_dir=None,
    data_path_name=None,
):
    import seaborn as sns

    y_col = "post_spikes_per_trigger"
    rate_scatter_df = pd.DataFrame(index=pair_idx).join(net_rows)
    rate_scatter_df["pre_rate_Hz"] = pre_rate_Hz
    rate_scatter_df["post_rate_Hz"] = post_rate_Hz
    rate_scatter_df["mean_pre_post_rate_Hz"] = (pre_rate_Hz + post_rate_Hz) / 2
    rate_scatter_df[y_col] = post_spikes_per_trigger(
        raw_wide, hist_sum_pre, rate_scatter.get("window_ms")
    )
    rate_scatter_df = rate_scatter_df.reset_index().assign(
        pair_name=lambda df: df["pop_name_pre"] + "-" + df["pop_name_post"]
    )
    x_var = rate_scatter.get("x", "pre_rate_Hz")
    x_label = {
        "pre_rate_Hz": "presynaptic rate (Hz)",
        "post_rate_Hz": "postsynaptic rate (Hz)",
        "mean_pre_post_rate_Hz": "mean pre/post rate (Hz)",
    }[x_var]
    if data_path_name:
        out_dir = sim_dir / data_path_name
        out_dir.mkdir(exist_ok=True, parents=True)
        rate_cols = ["pre_rate_Hz", "post_rate_Hz", "mean_pre_post_rate_Hz", y_col]
        pair_cell_cols = ["pop_name_pre", "rank_pre", "pop_name_post", "rank_post"]
        if group_var is not None and group_var in net_rows.columns:
            recs = net_rows.reindex(rate_scatter_df["rec_idx"].unique())
            series_cols = [
                col
                for col in recs.columns
                if col != group_var and recs[col].astype(str).nunique() > 1
            ]
            write_scatter_pivot(
                out_dir,
                rate_scatter_df,
                rate_cols,
                series_cols + pair_cell_cols,
                group_var,
                "rate_scatter",
            )
            if series_cols:
                avg_df = rate_scatter_df.groupby(
                    series_cols + [group_var], as_index=False
                )[rate_cols].mean()
                write_scatter_pivot(
                    out_dir,
                    avg_df,
                    rate_cols,
                    series_cols,
                    group_var,
                    "rate_scatter_avg",
                )
            else:
                avg_df = rate_scatter_df.groupby(group_var, as_index=False)[
                    rate_cols
                ].mean()
                write_scatter_waves(
                    out_dir, avg_df, rate_cols, group_var, "rate_scatter_avg"
                )
        else:
            write_scatter_waves(
                out_dir, rate_scatter_df, rate_cols, group_var, "rate_scatter"
            )
            avg_df = rate_scatter_df.groupby("rec_idx", as_index=False)[
                rate_cols
            ].mean()
            write_scatter_waves(out_dir, avg_df, rate_cols, None, "rate_scatter_avg")
    if rate_scatter.get("average"):
        return {
            "rate_scatter": draw_population_average(
                rate_scatter_df,
                x_var,
                y_col,
                group_var,
                net_rows,
                palette,
                style_ax,
                figsize,
                x_label,
                "post spikes / trigger",
                rate_scatter.get("lims"),
                alpha=rate_scatter.get("alpha"),
            )
        }
    fig_rate_scatter, ax = plt.subplots(figsize=figsize)
    sns.scatterplot(
        data=rate_scatter_df,
        x=x_var,
        y=y_col,
        hue=group_var,
        palette=palette,
        alpha=rate_scatter.get("alpha"),
        ax=ax,
    )
    style_ax(ax)
    ax.set_xlabel(x_label)
    ax.set_ylabel("post spikes / trigger")
    rate_scatter_lims = rate_scatter.get("lims")
    if rate_scatter_lims:
        ax.set(xlim=rate_scatter_lims[0], ylim=rate_scatter_lims[1])
    return {"rate_scatter": fig_rate_scatter}


def draw_pre_post_rate(
    raw_wide,
    hist_sum_pre,
    pre_rate_Hz,
    post_rate_Hz,
    pre_post_rate,
    group_var,
    group_labels,
    net_rows,
    palette,
    style_ax,
    figsize,
):
    from scipy.stats import binned_statistic_2d

    value = post_spikes_per_trigger(
        raw_wide, hist_sum_pre, pre_post_rate.get("window_ms")
    )
    lims = pre_post_rate.get("lims")
    cmap = pre_post_rate.get("cmap", "viridis")
    bins = pre_post_rate.get("bins", 20)
    bin_range = [list(lims[0]), list(lims[1])] if lims else None
    clim = lims[2] if lims and len(lims) > 2 else None
    vmin, vmax = clim if clim else (None, None)
    result_figs = {}

    if pre_post_rate.get("average"):
        point_df = pd.DataFrame(
            {
                "rec_idx": raw_wide.index.get_level_values("rec_idx"),
                "pre_rate_Hz": pre_rate_Hz,
                "post_rate_Hz": post_rate_Hz,
                "value": value,
            }
        )
        return {
            "pre_post_rate_scatter": draw_population_average(
                point_df,
                "pre_rate_Hz",
                "post_rate_Hz",
                group_var,
                net_rows,
                palette,
                style_ax,
                figsize,
                "presynaptic rate (Hz)",
                "postsynaptic rate (Hz)",
                lims,
                color_value="value",
                cmap=cmap,
                clim=clim,
                color_label="post spikes / trigger",
                alpha=pre_post_rate.get("alpha"),
            )
        }

    fig_pp_scatter, ax = plt.subplots(figsize=figsize)
    points = ax.scatter(
        pre_rate_Hz,
        post_rate_Hz,
        c=value,
        cmap=cmap,
        alpha=pre_post_rate.get("alpha"),
        vmin=vmin,
        vmax=vmax,
    )
    fig_pp_scatter.colorbar(points, ax=ax, label="post spikes / trigger")
    style_ax(ax)
    ax.set_xlabel("presynaptic rate (Hz)")
    ax.set_ylabel("postsynaptic rate (Hz)")
    if lims:
        ax.set(xlim=lims[0], ylim=lims[1])
    result_figs["pre_post_rate_scatter"] = fig_pp_scatter

    cbar_labels = {
        "mean": "mean post spikes / trigger",
        "std": "std post spikes / trigger",
        "count": "pair count",
    }
    stats = pre_post_rate.get("stat", ("mean",))
    if isinstance(stats, str):
        stats = (stats,)
    if group_labels is None:
        facets = [("", slice(None), None)]
    else:
        facets = [
            (f"__{group}", group_labels == group, f"{group_var} = {group}")
            for group in pd.unique(group_labels)
        ]
    for stat in stats:
        for suffix, mask, facet_title in facets:
            stat_grid, x_edges, y_edges, _ = binned_statistic_2d(
                pre_rate_Hz[mask],
                post_rate_Hz[mask],
                value[mask],
                statistic=stat,
                bins=bins,
                range=bin_range,
            )
            fig_hm, ax = plt.subplots(figsize=figsize)
            mesh = ax.pcolormesh(
                x_edges, y_edges, stat_grid.T, cmap=cmap, vmin=vmin, vmax=vmax
            )
            fig_hm.colorbar(mesh, ax=ax, label=cbar_labels.get(stat, stat))
            style_ax(ax)
            ax.set_xlabel("presynaptic rate (Hz)")
            ax.set_ylabel("postsynaptic rate (Hz)")
            if facet_title:
                ax.set_title(facet_title)
            if lims:
                ax.set(xlim=lims[0], ylim=lims[1])
            result_figs[f"pre_post_rate_{stat}{suffix}"] = fig_hm
    return result_figs


def draw_xcorr_spike_spike(
    xcorr_result,
    net_rows,
    sim_dir,
    xcorr_units="post_Hz",
    orient=None,
    group_var=None,
    palette=None,
    ylim=None,
    xlim=None,
    grid=False,
    title=None,
    legend=True,
    errorband="sem",
    figsize=(4, 3),
    violin=True,
    violin_inner="point",
    scatter=None,
    rate_scatter=None,
    pre_post_rate=None,
    show_metrics=True,
    animate=False,
    data_path_name=None,
    savefig=None,
):
    import seaborn as sns

    ds = xcorr_result.ds
    lags_ms = xcorr_result.lags_ms
    bin_size_ms = xcorr_result.bin_size_ms
    rec_window_ms = xcorr_result.rec_window_ms

    if orient:
        if orient == "symmetrise":
            ds = symmetrise_pairs(ds, lags_ms)
        else:
            ds = orient_pairs(
                ds, lags_ms, by=orient.lstrip("-"), ascending=not orient.startswith("-")
            )

    metrics = getattr(xcorr_result, "metrics", None)
    if show_metrics and metrics is not None:
        phases_frame = metrics.phases_frame()
        try:
            from IPython.display import display

            display(metrics.to_frame())
            if not phases_frame.empty:
                display(phases_frame)
        except ImportError:
            print(metrics.to_frame())
            if not phases_frame.empty:
                print(phases_frame)

    def palette_as_name(p):
        if isinstance(p, str):
            return p
        if isinstance(p, (list, tuple)) and len(p) == 1:
            return palette_as_name(p[0])
        return None

    palette_name = palette_as_name(palette)
    if errorband not in (None, "sem", "sd"):
        raise ValueError(f"errorband must be 'sem', 'sd', or None; got {errorband!r}")
    scatter = scatter or {}
    scatter_windows_ms = scatter.get("windows_ms")

    if not group_var or (
        group_var != "pair_name" and group_var not in net_rows.columns
    ):
        group_var = None

    pair_idx = pair_index_of(ds)
    if group_var is None:
        group_labels = None
    elif group_var == "pair_name":
        group_labels = (
            pair_idx.get_level_values("pop_name_pre")
            + "-"
            + pair_idx.get_level_values("pop_name_post")
        ).to_numpy()
    else:
        group_labels = (
            net_rows[group_var].reindex(pair_idx.get_level_values("rec_idx")).to_numpy()
        )

    xcorrs = normalise_xcorr(
        ds, rec_window_ms, bin_size_ms, xcorr_units, group_labels=group_labels
    )
    xcorrs_wide = pd.DataFrame(
        xcorrs.values,
        index=pair_idx,
        columns=pd.Series(lags_ms, name="lag_ms"),
    )
    if data_path_name:
        out_dir = sim_dir / data_path_name
        out_dir.mkdir(exist_ok=True, parents=True)
        units_tag = xcorr_units or "raw"
        if group_labels is None:
            summary_cols = {"mean": xcorrs_wide.mean(), "sem": xcorrs_wide.sem()}
        else:
            summary_cols = {}
            legend_rows = []
            for label, pairs_in_group in xcorrs_wide.groupby(group_labels):
                token = igor_wave_name(label)
                summary_cols[f"mean_{token}"] = pairs_in_group.mean()
                summary_cols[f"sem_{token}"] = pairs_in_group.sem()
                legend_rows.append(
                    {
                        "group_var": group_var,
                        "level": label,
                        "mean_wave": f"mean_{token}",
                        "sem_wave": f"sem_{token}",
                    }
                )
            pd.DataFrame(legend_rows).to_csv(
                out_dir / f"xcorr_{units_tag}_legend.csv", index=False
            )
        xcorr_summary = pd.DataFrame(summary_cols)
        xcorr_summary.index.name = "lag_ms"
        xcorr_summary.to_csv(out_dir / f"xcorr_{units_tag}.csv")
        for side, summary in mean_rate_summary(
            ds, pair_idx, group_labels, rec_window_ms, group_var
        ).items():
            summary.to_csv(out_dir / f"mean_{side}_rate_Hz.csv")
    result_figs = {}

    # Lineplot: precompute per-lag mean/SE instead of handing seaborn every (pair x lag)
    # row -- that aggregation is the bottleneck once many pairs are pooled (e.g. seeds).
    if group_labels is None:
        line_groups = {None: xcorrs_wide}
    else:
        line_groups = dict(tuple(xcorrs_wide.groupby(group_labels)))
    if palette_name is not None:
        ordered_groups = sorted(line_groups)
        palette = dict(
            zip(ordered_groups, sns.color_palette(palette_name, len(ordered_groups)))
        )
    palette = defaultdict(lambda: "black", palette) if palette else None

    def style_ax(ax):
        ax.axhline(0, color="grey", linestyle="--")
        ax.axvline(0, color="grey", linestyle="--")
        if grid:
            ax.grid(True, which="major", linestyle=":", alpha=0.4)
        if title:
            ax.set_title(title)

    lag_ms = xcorrs_wide.columns.to_numpy()
    fig_line, ax = plt.subplots(figsize=figsize)
    for group_value, group_wide in line_groups.items():
        mean = group_wide.mean(axis=0).to_numpy()
        color = palette[group_value] if palette is not None else None
        ax.plot(
            lag_ms,
            mean,
            color=color,
            label=str(group_value) if (legend and group_value is not None) else None,
        )
        if errorband:
            spread = (
                group_wide.sem(axis=0) if errorband == "sem" else group_wide.std(axis=0)
            ).to_numpy()
            ax.fill_between(
                lag_ms,
                mean - spread,
                mean + spread,
                color=color,
                alpha=0.25,
                linewidth=0,
            )
    if legend and group_var is not None:
        ax.legend()
    style_ax(ax)
    ax.set_xlabel("lag_ms")
    ax.set_ylabel(xcorr_units)
    ax.set_ylim(ylim)
    ax.set_xlim(xlim)
    result_figs["line"] = fig_line
    if violin:
        xcorr_long = xcorrs_wide.stack().rename("xcorr")
        xcorrs_plot_df = pd.DataFrame(
            {
                "lag_ms": xcorr_long.index.get_level_values("lag_ms"),
                "xcorr": xcorr_long.to_numpy(),
            }
        )
        if group_var == "pair_name":
            xcorrs_plot_df["pair_name"] = (
                xcorr_long.index.get_level_values("pop_name_pre")
                + "-"
                + xcorr_long.index.get_level_values("pop_name_post")
            )
        elif group_var is not None and group_var in net_rows.columns:
            xcorrs_plot_df[group_var] = (
                net_rows[group_var]
                .reindex(xcorr_long.index.get_level_values("rec_idx"))
                .to_numpy()
            )
        fig_violin, ax = plt.subplots(figsize=figsize)
        sns.violinplot(
            data=xcorrs_plot_df,
            x="lag_ms",
            y="xcorr",
            hue=group_var,
            inner=violin_inner,
            cut=0,
            palette=palette,
            alpha=0.75,
            density_norm="count",
            native_scale=True,
            ax=ax,
        )
        style_ax(ax)
        ax.set_ylabel(xcorr_units)
        ax.set_ylim(ylim)
        ax.set_xlim(xlim)
        result_figs["violin"] = fig_violin

    if scatter_windows_ms:
        result_figs.update(
            draw_window_scatter(
                xcorrs_wide,
                net_rows,
                scatter,
                group_var,
                palette,
                bin_size_ms,
                style_ax,
                figsize,
            )
        )

    if rate_scatter or pre_post_rate:
        raw_wide = pd.DataFrame(
            ds["xcorr"].values,
            index=pair_idx,
            columns=pd.Series(lags_ms, name="lag_ms"),
        )
        hist_sum_pre = ds["hist_sum_pre"].values
        hist_sum_post = ds["hist_sum_post"].values
        rec_duration_ms = rec_window_ms[1] - rec_window_ms[0]
        pre_rate_Hz = hist_sum_pre * 1000 / rec_duration_ms
        post_rate_Hz = hist_sum_post * 1000 / rec_duration_ms

    if rate_scatter:
        result_figs.update(
            draw_rate_scatter(
                raw_wide,
                pair_idx,
                net_rows,
                hist_sum_pre,
                pre_rate_Hz,
                post_rate_Hz,
                rate_scatter,
                group_var,
                palette,
                style_ax,
                figsize,
                sim_dir=sim_dir,
                data_path_name=data_path_name,
            )
        )

    if pre_post_rate:
        result_figs.update(
            draw_pre_post_rate(
                raw_wide,
                hist_sum_pre,
                pre_rate_Hz,
                post_rate_Hz,
                pre_post_rate,
                group_var,
                group_labels,
                net_rows,
                palette,
                style_ax,
                figsize,
            )
        )

    if savefig:
        savefig = Path(savefig)
        savefig.mkdir(parents=True, exist_ok=True)
        for name, fig in result_figs.items():
            fig.savefig(
                savefig / f"xcorr_spike_spike_{name}.png",
                bbox_inches="tight",
                dpi=150,
            )

    if animate:
        cellpair_df = pd.DataFrame({"xcorr": list(xcorrs.values)}, index=pair_idx)
        for w in "xyz":
            cellpair_df[f"d{w}_um"] = ds[f"d{w}_um"].values
        ani_dir = (sim_dir / data_path_name) if data_path_name else (sim_dir / "fig")
        ani_dir.mkdir(parents=True, exist_ok=True)
        return plot_spatial_map(
            cellpair_df.join(net_rows),
            lags_ms,
            dims="xz",
            quantiles=[0.05, 0.95],
            size_pt=2,
            alpha=0.5,
            fname=ani_dir / "xcorr_spike_spike_by_distance.mp4",
            num_chunks=16,
            fps=24,
        )
