"""Plot the two Wind Farm A benchmark panels from the retained measurements."""

from pathlib import Path
import os, json, hashlib, sys

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/reproduction/figures/reproduced"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "artifacts/matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


NAME = "fig_8"
AVAILABLE = {f.name for f in font_manager.fontManager.ttflist}
FACE = next(f for f in ("Times New Roman", "Liberation Serif", "DejaVu Serif") if f in AVAILABLE)
RED = "#B2182B"
BLUE = "#2166AC"
GREY = "#BABABA"
PAPER_STYLE = {
        "font.family": [FACE, "DejaVu Serif"],
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9,
        "axes.labelsize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "grid.linestyle": ":",
        "grid.color": "#E0E0E0",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "svg.fonttype": "none",
        "svg.hashsalt": "PI-EEF-R2",
        "pdf.fonttype": 42,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "savefig.facecolor": "white",
    }
plt.rcParams.update(PAPER_STYLE)
HORIZONS = ["15 min", "1 h", "4 h", "12 h"]
STEPS = [1, 4, 16, 48]
MODELS = [
    "PI-EEF (ours)",
    "Persistence",
    "LightGBM",
    "XGBoost",
    "GRU",
    "TCN",
    "DLinear",
    "iTransformer",
    "TimesNet",
    "TimeMixer",
    "PatchTST",
    "ACFormer",
    "STAN",
    "Wake-GNN",
    "Jensen-Net",
]
SOURCES: dict[str, str] = {}


def style(ax):
    ax.grid(True)
    ax.tick_params(which="both", direction="in", top=True, right=True)
    for spine in ax.spines.values():
        spine.set_visible(True)


def heading(ax, label, text):
    ax.text(
        0, 1.035, label, transform=ax.transAxes, ha="left", va="bottom", fontweight="bold", fontsize=11
    )
    if text:
        ax.text(0.11, 1.035, text, transform=ax.transAxes, ha="left", va="bottom", fontsize=10)


def save(fig, name, data, info):
    assert abs(fig.get_figwidth() - 7) < 1e-9
    # No bbox_inches='tight': preserve exactly 7.0 inch physical width.
    fig.savefig(OUT / f"{name}.png", dpi=600)
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT / f"{name}.svg", dpi=600, metadata={"Date": None})
    svg_path = OUT / f"{name}.svg"
    svg_path.write_bytes(
        ("\n".join(s.rstrip() for s in svg_path.read_text(encoding="utf8").splitlines()) + "\n").encode(
            "utf8"
        )
    )
    plt.close(fig)


def bh_adjust(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg, independently within the complete 56-test family."""
    p = np.asarray(p, dtype=float)
    assert len(p) == 56 and np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
    order = np.argsort(p, kind="stable")
    adjusted = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    q = np.empty_like(adjusted)
    q[order] = np.clip(adjusted, 0, 1)
    return q


def stars(q: float) -> str:
    return "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else ""


def serialise(value):
    return value.item() if isinstance(value, np.generic) else str(value)


def text_colour(rgba) -> str:
    """Use whichever of white/dark text yields the higher WCAG contrast."""
    rgb = np.asarray(rgba[:3])
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    luminance = float(linear @ np.array([0.2126, 0.7152, 0.0722]))
    dark_luminance = ((34 / 255 + 0.055) / 1.055) ** 2.4
    return (
        "white"
        if 1.05 / (luminance + 0.05) > (luminance + 0.05) / (dark_luminance + 0.05)
        else "#222222"
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "results/paper/source/fig08_benchmark.csv"
    SOURCES[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    data = pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip", keep_default_na=False)
    assert len(data) == 120 and not data.duplicated(["metric", "model", "horizon_steps"]).any()
    assert set(data.n_seeds) == {5} and set(data.horizon) == set(HORIZONS)
    arrays, relatives, tests = [], [], {}
    audit = dict(
        status="PASS",
        figure="8",
        backend="python",
        layout="two paired heatmaps",
        comparison_count_by_loss=56,
        mean_count=120,
        test_count=112,
        source="Five-seed benchmark, held-out Wind Farm A test set",
        correction="Benjamini-Hochberg separately by loss across the four horizons",
        colour="100 * (baseline mean / PI-EEF mean - 1), limits -15 and 30, clipped with extensions, neutral PI-EEF row",
        visual_qa={},
    )
    for metric, family in [("NRMSE", "mse"), ("NMAE", "mae")]:
        selected = data.loc[data.metric == metric].copy()
        assert len(selected) == 60
        bypair = selected.set_index(["model", "horizon_steps"])
        values = np.array([[bypair.loc[(model, h), "mean"] for h in STEPS] for model in MODELS])
        assert np.isfinite(values).all() and (values > 0).all()
        relative = (values / values[0] - 1) * 100
        arrays.append(values)
        relatives.append(relative)
        sel = selected.loc[selected.model != MODELS[0]]
        adjusted = bh_adjust(sel.p_value.astype(float).to_numpy())
        assert np.allclose(adjusted, sel.q_value.astype(float).to_numpy(), rtol=3e-14, atol=0)
        for q, rec in zip(adjusted, sel.itertuples()):
            assert stars(q) == rec.significance_stars
            tests[(family, rec.model, rec.horizon_steps)] = q
        audit[family] = {
            "significant": sum(q < 0.05 for q in adjusted),
            "lower_limit_clipped": int((relative[1:] < -15).sum()),
            "upper_limit_clipped": int((relative[1:] > 30).sum()),
        }
    assert len(tests) == 112
    assert audit["mse"]["significant"] == 38 and audit["mae"]["significant"] == 56
    assert list(data["cell_text"]) == [f"{v.mean:.2f}" + v.significance_stars for v in data.itertuples()]
    assert (
        data.query('model == "Jensen-Net" and horizon_steps == 48 and metric == "NRMSE"').cell_text.iloc[
            0
        ]
        == "25.84*"
    )
    fig = plt.figure(figsize=(7, 4.8))
    # Manual axes keep the PDF/SVG and 600-dpi PNG exactly seven inches wide.
    wide_fallback = FACE == "DejaVu Serif"
    ax_a = fig.add_axes([0.142, 0.066, 0.360, 0.858] if wide_fallback else [0.130, 0.066, 0.372, 0.858])
    ax_b = fig.add_axes([0.519, 0.066, 0.372, 0.858])
    cax = fig.add_axes([0.908, 0.11, 0.013, 0.77])
    cmap = LinearSegmentedColormap.from_list(
        "house_blue_white_red",
        [
            "#2166AC",
            "#4393C3",
            "#92C5DE",
            "#D1E5F0",
            "#F7F7F7",
            "#FDDBC7",
            "#F4A582",
            "#D6604D",
            "#B2182B",
        ],
        N=257,
    )
    norm = TwoSlopeNorm(vmin=-15, vcenter=0, vmax=30)
    cell_texts = []
    for panel, (ax, values, relative, label) in enumerate(
        zip([ax_a, ax_b], arrays, relatives, ["NRMSE (%)", "NMAE (%)"])
    ):
        im = ax.imshow(relative, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
        style(ax)
        ax.grid(False)
        ax.add_patch(
            Rectangle((-0.5, -0.5), len(HORIZONS), 1, facecolor="#E0E0E0", edgecolor="none", zorder=2)
        )
        for r, model in enumerate(MODELS):
            for c, (horizon, steps) in enumerate(zip(HORIZONS, STEPS)):
                star = (
                    "" if r == 0 else stars(float(tests[("mse" if panel == 0 else "mae", model, steps)]))
                )
                artist = ax.text(
                    c,
                    r,
                    f"{values[r, c]:.2f}{star}",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="#222222" if r == 0 else text_colour(cmap(norm(relative[r, c]))),
                    fontweight="bold" if r == 0 else "normal",
                    zorder=3,
                )
                cell_texts.append((ax, artist, panel, r, c))
        ax.axhline(0.5, color="#4D4D4D", linewidth=0.6, zorder=4)
        ax.set_xticks(np.arange(len(HORIZONS)), HORIZONS)
        ax.set_yticks(np.arange(15), MODELS if panel == 0 else [""] * len(MODELS))
        # No tick marks on the heatmap: inward ticks read as minus signs next to the cell values.
        ax.tick_params(
            axis="y",
            left=False,
            right=False,
            length=0,
            pad=3 if wide_fallback else 5,
            labelsize=7.5 if wide_fallback else 9,
        )
        ax.tick_params(axis="x", top=False, bottom=False, length=0, pad=4)
        ax.set_xlim(-0.5, len(HORIZONS) - 0.5)
        ax.set_ylim(14.5, -0.5)
        if panel == 0:
            ax.get_yticklabels()[0].set_fontweight("bold")
            ax.get_yticklabels()[0].set_color(RED)
        heading(ax, f"({'ab'[panel]})", label)
    cb = fig.colorbar(im, cax=cax, extend="both", ticks=[-15, -10, -5, 0, 10, 20, 30])
    cb.set_label("Baseline error relative to PI-EEF (%)", fontsize=10, labelpad=5)
    cb.ax.tick_params(direction="in", labelsize=8, length=2.5, pad=3)
    cb.outline.set_linewidth(0.6)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    text_outside = []
    for artist in fig.findobj(matplotlib.text.Text):
        if not artist.get_visible() or not artist.get_text():
            continue
        bb = artist.get_window_extent(renderer=renderer)
        if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > fig.bbox.width + 1 or bb.y1 > fig.bbox.height + 1:
            text_outside.append(artist.get_text())
    assert not text_outside, text_outside
    cell_margins = []
    for ax, artist, panel, row, column in cell_texts:
        bb = artist.get_window_extent(renderer=renderer)
        bounds = ax.transData.transform([[column - 0.5, row - 0.5], [column + 0.5, row + 0.5]])
        x0, x1 = sorted(bounds[:, 0])
        y0, y1 = sorted(bounds[:, 1])
        margins = np.array([bb.x0 - x0, x1 - bb.x1, bb.y0 - y0, y1 - bb.y1]) * 72 / fig.dpi
        cell_margins.append(
            dict(
                panel="ab"[panel],
                model=MODELS[row],
                horizon=HORIZONS[column],
                text=artist.get_text(),
                horizontal_margin_pt=float(min(margins[:2])),
                vertical_margin_pt=float(min(margins[2:])),
            )
        )
    min_pad = 0.75 if wide_fallback else 2.5
    assert min(c["horizontal_margin_pt"] for c in cell_margins) >= min_pad
    assert min(c["vertical_margin_pt"] for c in cell_margins) >= min_pad
    visible_texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text()]
    assert all(7.5 <= t.get_fontsize() <= 11 for t in visible_texts)
    audit["visual_qa"].update(
        cell_margins=cell_margins,
        minimum_horizontal_cell_margin_pt=min(c["horizontal_margin_pt"] for c in cell_margins),
        minimum_vertical_cell_margin_pt=min(c["vertical_margin_pt"] for c in cell_margins),
        minimum_font_pt=min(t.get_fontsize() for t in visible_texts),
        maximum_font_pt=max(t.get_fontsize() for t in visible_texts),
        full_width_layout="Two four-column heatmaps, one shared colour bar",
    )
    audit["visual_qa"]["text_within_canvas"] = True
    audit["visual_qa"]["text_artist_count"] = sum(
        bool(t.get_text()) for t in fig.findobj(matplotlib.text.Text)
    )
    save(fig, NAME, data, audit)
    return [(OUT / f"{NAME}.{ext}").relative_to(ROOT).as_posix() for ext in ("png", "svg", "pdf")]


if __name__ == "__main__":
    print(main())
