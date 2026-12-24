"""Draw the SCADA fault, recorded event and turbulence comparisons from the published data."""

from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap, Normalize
from make_fig08 import OUT, ROOT, plt, np, pd, RED, BLUE, GREY, style, heading, save

LIGHT_GREY = "#E0E0E0"
BLACK = "#222222"
COUNTS = [1, 3, 6, 10]
DURATIONS = [1, 4, 12, 24]


def outages(data):
    a = data.loc[data.panel == "a"]
    b = data.loc[data.panel == "b"]
    assert len(a) == 32 and len(b) == 30
    BOTTOM_PAD = 0.10
    HEIGHT = 4.65
    fig = plt.figure(figsize=(7, HEIGHT))

    def axis(x, y, w, h):
        return fig.add_axes([x / 7, (y + BOTTOM_PAD) / HEIGHT, w / 7, h / HEIGHT])

    title = axis(0.56, 4.28, 2.1, 0.01)
    title.set_axis_off()
    heading(title, "(a)", "Outage response")
    cmap = LinearSegmentedColormap.from_list(
        "house_white_red", ["#FFFFFF", "#FDDBC7", "#F4A582", "#D6604D", RED], N=257
    )
    norm = Normalize(0, 14)
    for k, (kind, title_text, y) in enumerate(
        [
            ("Power-only", "Power-only outages", 2.57),
            ("Synchronised", "Synchronised outages", 0.64),
        ]
    ):
        ax = axis(0.56, y, 2.04, 1.39)
        style(ax)
        sub = a[a.outage_type == kind]
        for _, r in sub.iterrows():
            x = DURATIONS.index(int(r.outage_duration_h))
            yy = COUNTS.index(int(r.affected_turbines))
            v = float(r.value)
            ax.scatter(
                x,
                yy,
                s=19 * v,
                c=[cmap(norm(v))],
                edgecolors="#BABABA",
                linewidths=0.5,
                zorder=3,
            )
            radius_pt = np.sqrt(19 * v) / 2
            label = ax.annotate(
                f"{v:.1f}",
                (x, yy),
                xytext=(radius_pt + 2.0, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=8,
                color="#222222",
                zorder=4,
                annotation_clip=False,
            )
        ax.set_xticks(range(4), DURATIONS)
        ax.set_yticks(range(4), COUNTS)
        ax.set_xlim(-0.5, 4.0)
        ax.set_ylim(-0.5, 3.5)
        ax.set_title(title_text, fontsize=9, pad=6)
        ax.set_ylabel("Affected turbines", labelpad=5)
        ax.grid(True, axis="both")
        ax.set_axisbelow(True)
        if k == 1:
            ax.set_xlabel("Outage duration (h)", labelpad=4)
    # Single-row size key below the lower grid, clear of the axis title.
    key = axis(0.56, 0.05 - BOTTOM_PAD, 2.04, 0.14)
    key.set_axis_off()
    key.text(-0.02, 0.5, "Increase", va="center", fontsize=7.5, transform=key.transAxes)
    for x, v in zip([0.34, 0.58, 0.84], [1, 5, 10]):
        key.scatter(
            x,
            0.5,
            s=19 * v,
            c=[cmap(norm(v))],
            edgecolors="#BABABA",
            linewidths=0.5,
            clip_on=False,
            transform=key.transAxes,
        )
        key.annotate(
            f"{v}%",
            (x, 0.5),
            xycoords="axes fraction",
            xytext=(np.sqrt(19 * v) / 2 + 2.0, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=7.5,
            color="#222222",
        )
    ax = axis(3.72, 0.55, 3.10, 3.43)
    style(ax)
    title = axis(3.72, 4.28, 3.1, 0.01)
    title.set_axis_off()
    heading(title, "(b)", "NMAE by model")
    order = b[b.group == "all_faults"].sort_values("value").model.tolist()
    for j, m in enumerate(order):
        for group, offset in [("fault_free", -0.19), ("all_faults", 0.19)]:
            v = float(b[(b.model == m) & (b.group == group)].value.iloc[0])
            colour = (
                ("#F4A582" if group == "fault_free" else RED)
                if m == "PI-EEF"
                else ("#E0E0E0" if group == "fault_free" else GREY)
            )
            ax.barh(j + offset, v, height=0.34, color=colour, linewidth=0, zorder=3)
            if group == "all_faults":
                ax.text(
                    v + 0.13,
                    j + offset,
                    f"{v:.2f}",
                    ha="left",
                    va="center",
                    fontsize=7.5,
                )
    ax.set_yticks(range(15), order)
    ax.set_ylim(14.65, -0.65)
    ax.set_xlim(0, 17.3)
    ax.set_xticks([0, 5, 10, 15])
    ax.set_xlabel("NMAE (%)", labelpad=4)
    ax.grid(False, axis="y")
    for t in ax.get_yticklabels():
        if t.get_text() == "PI-EEF":
            t.set_color(RED)
            t.set_fontweight("bold")
    leg = fig.legend(
        handles=[
            Patch(facecolor="#E0E0E0", label="Fault-free"),
            Patch(facecolor=GREY, label="39 faults"),
        ],
        loc="center",
        bbox_to_anchor=(5.27 / 7, 0.12 / HEIGHT),
        bbox_transform=fig.transFigure,
        ncol=2,
        columnspacing=1.6,
        handlelength=1.3,
        borderaxespad=0,
        fontsize=8,
    )
    return fig


def events(source):
    means = source.loc[source.statistic.eq("mean")].copy()
    assert len(means) == 30
    assert not means.duplicated(["model", "event_code"]).any()
    eventfree = means.loc[means.event_code.eq("normal")].sort_values("value")
    models = eventfree.model.tolist()
    assert len(models) == 15
    eventfree = eventfree.set_index("model")
    low = (
        means.loc[means.event_code.eq("low_power_candidate")]
        .set_index("model")
        .loc[models]
    )
    height = 4.95
    bottom = (0.12 * 5.15 - 0.20) / height
    axes_height = 0.79 * 5.15 / height
    fig = plt.figure(figsize=(7, height))
    left = fig.add_axes(
        [0.410 - 0.355 * 22.5 / 21.5, bottom, 0.355 * 22.5 / 21.5, axes_height]
    )
    middle = fig.add_axes([0.410, bottom, 0.18, axes_height], frameon=False)
    right = fig.add_axes([0.590, bottom, 0.355 * 22.5 / 21.5, axes_height])
    middle.set_axis_off()
    y = np.arange(len(models))
    for ax in [left, middle, right]:
        ax.set_ylim(len(models) - 0.45, -0.6)
    for ax in [left, right]:
        ax.set_xlim(0, 22.5)
        ax.set_yticks([])
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.tick_params(axis="x", top=False, bottom=True, labelsize=8)
        ax.grid(axis="x", color=LIGHT_GREY, linewidth=0.6, linestyle="-")
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#000000")
            spine.set_linewidth(0.8)
        ax.set_xlabel("NMAE (%)", labelpad=5)
    left.invert_xaxis()
    heading(left, "(a)", "Event-free operation")
    heading(right, "(b)", "Low-power candidates")
    middle.text(
        0.5,
        1.04,
        "Model",
        transform=middle.transAxes,
        ha="center",
        va="bottom",
        fontsize=9,
        fontweight="bold",
    )
    middle.set_xlim(0, 1)
    for i, model in enumerate(models):
        middle.text(
            0.5,
            i,
            model,
            ha="center",
            va="center",
            fontsize=8.5,
            color=RED if model == "PI-EEF" else BLACK,
            fontweight="bold" if model == "PI-EEF" else "normal",
        )
        for ax, table, event in [
            (left, eventfree, "normal"),
            (right, low, "low_power_candidate"),
        ]:
            row = table.loc[model]
            value = float(row["value"])
            colour = (
                RED
                if model == "PI-EEF"
                else LIGHT_GREY
                if model == "Persistence"
                else BLUE
                if event == "normal"
                else GREY
            )
            ax.barh(
                i,
                value,
                height=0.66,
                left=0,
                color=colour,
                edgecolor=BLACK,
                linewidth=0.45,
                zorder=3,
            )
            ax.text(
                value + 0.30,
                i,
                f"{value:.2f}",
                ha="right" if event == "normal" else "left",
                va="center",
                fontsize=8,
                fontweight="bold" if model == "PI-EEF" else "normal",
                color=RED if model == "PI-EEF" else BLACK,
            )

    return fig


def turbulence(data):
    HS = {"15 min": "15 min", "1 h": "1 h", "4 h": "4 h"}
    assert len(data) == 72
    fig, axes = plt.subplots(2, 3, figsize=(7, 4.65), sharex=True)
    fig.subplots_adjust(
        left=0.085, right=0.985, bottom=0.13, top=0.89, wspace=0.24, hspace=0.33
    )
    error_kw = dict(ecolor="#222222", elinewidth=0.55, capsize=1.5, capthick=0.55)
    x = np.arange(4)
    w = 0.24
    for hi, h in enumerate(HS):
        for i, metric in enumerate(["NRMSE", "NMAE"]):
            ax = axes[i, hi]
            block = data[(data.metric == metric) & (data.horizon == h)]
            (best,) = sorted(set(block.model) - {"PI-EEF", "Persistence"})
            for mi, (model, color) in enumerate(
                [("PI-EEF", RED), (best, BLUE), ("Persistence", GREY)]
            ):
                subset = (
                    block[block.model == model]
                    .set_index("stratum")
                    .loc[["Low", "Medium", "High", "Very high"]]
                )
                vals, sds = subset["value"].values, subset["sd"].values
                ax.bar(
                    x + (mi - 1) * w,
                    vals,
                    width=w,
                    color=color,
                    yerr=sds,
                    error_kw=error_kw,
                    zorder=3,
                )
            ax.set_xticks(x, ["Low", "Medium", "High", "Very\nhigh*"])
            ax.set_ylim(bottom=0)
            ax.set_xlim(-0.6, 3.6)
            style(ax)
            ax.grid(False, axis="x")
            heading(ax, "(" + "abcdef"[i * 3 + hi] + ")", "")
            ax.text(
                0.18,
                1.035,
                HS[h],
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=10,
            )
            if hi == 0:
                ax.set_ylabel(metric + " (%)")
            upper = ([18, 24, 30] if i == 0 else [12, 16, 20])[hi]
            ax.set_yticks(np.arange(0, upper + 0.01, 6 if i == 0 else 4))
            ax.set_ylim(0, upper)
    handles = [
        Patch(facecolor=RED, label="PI-EEF"),
        Patch(facecolor=BLUE, label="Strongest learned baseline"),
        Patch(facecolor=GREY, label="Persistence"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.998),
        ncol=3,
        handlelength=1.4,
        columnspacing=2,
    )
    fig.text(0.535, 0.025, "* Very high is a subset of high.", ha="center", fontsize=8)

    return fig


def draw(name, filename):
    OUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(
        ROOT / "results/paper/source" / filename, float_precision="round_trip"
    )
    fig = {"fig_12": outages, "fig_13": events, "fig_s3": turbulence}[name](data)
    save(fig, name, data, {})
    return [
        (OUT / f"{name}.{ext}").relative_to(ROOT).as_posix()
        for ext in ("png", "svg", "pdf")
    ]
