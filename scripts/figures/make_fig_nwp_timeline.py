"""Draw the assumed ECMWF schedule for Wind Farms A and B (Fig. 7).

Hours are measured from midnight on day 2, Beijing time (UTC+8).
The daily cycle starts at 18:00 UTC on day 1. The six-hour delay is
an availability assumption. Individual batch receipt times are unavailable.
"""

from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.transforms import offset_copy
import matplotlib.pyplot as plt


WIDTH, HEIGHT = 7.0, 3.9
DPI = 600
INK = '#222222'
RED, BLUE, BLUE_EDGE = '#B2182B', '#92C5DE', '#2166AC'
GREY, DARK, LIGHT = '#E0E0E0', '#4D4D4D', '#BABABA'
INIT, AVAILABLE, TARGET_START, TARGET_END = 2, 8, 24, 48
LAST_STEP = 49
BATCH_STEPS = 48


def style(ax):
    ax.grid(True)
    ax.tick_params(which='both', direction='in', top=True, right=True, colors=INK)
    for spine in ax.spines.values():
        spine.set_edgecolor(INK)


def heading(fig, ax, label, text):
    ax.text(0, 1.03, label, transform=ax.transAxes, ha='left', va='bottom', fontweight='bold', fontsize=10.5)
    shifted = offset_copy(ax.transAxes, fig=fig, x=17, y=0, units='points')
    ax.text(0, 1.03, text, transform=shifted, ha='left', va='bottom', fontsize=10.5)


def draw_timeline():
    """Return the two-panel timeline using the original hour coordinates."""
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'], 'font.size': 9,
                         'axes.labelsize': 10, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.linewidth': .8,
                         'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
                         'grid.linestyle': ':', 'grid.color': '#E0E0E0', 'grid.linewidth': .6, 'axes.axisbelow': True,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42, 'savefig.facecolor': 'white'})
    plt.rcParams['text.color'] = INK
    plt.rcParams['axes.labelcolor'] = INK
    plt.rcParams['hatch.linewidth'] = .5
    fig = plt.figure(figsize=(WIDTH, HEIGHT), dpi=DPI)
    inch = lambda x, y, w, h: [x / WIDTH, y / HEIGHT, w / WIDTH, h / HEIGHT]

    def add_text(ax, x, y, text, **kwargs):
        kwargs.setdefault('fontsize', 8.5)
        kwargs.setdefault('va', 'center')
        kwargs.setdefault('ha', 'center')
        kwargs.setdefault('zorder', 5)
        artist = ax.text(x, y, text, **kwargs)
        return artist

    def bar(ax, panel, shift, y, height):
        bounds = [INIT, AVAILABLE, TARGET_START, TARGET_END, LAST_STEP]
        fills = [GREY, BLUE, RED, BLUE]
        patches = []
        for k, (start, end) in enumerate(zip(bounds[:-1], bounds[1:])):
            light_hatch = panel == 'a' and k == 0
            rect = Rectangle((start + shift, y - height / 2), end - start, height,
                             facecolor=fills[k], edgecolor=LIGHT if light_hatch else DARK, linewidth=.5,
                             hatch=('//' if light_hatch else '////') if k == 0 else None,
                             zorder=3, clip_on=False)
            ax.add_patch(rect)
            if light_hatch:
                # Keep the existing dark segment outline independently of hatch colour.
                ax.add_patch(Rectangle(rect.get_xy(), rect.get_width(), height,
                                       facecolor='none', edgecolor=DARK,
                                       linewidth=.5, zorder=3.1))
            patches.append(rect)
        return patches

    def dimension(ax, start, end, y):
        points = [(start, y + .035), (start, y), (end, y), (end, y + .035)]
        line = Line2D(*zip(*points), color=DARK, linewidth=.55, zorder=2)
        ax.add_line(line)

    def timeline_axes(ax):
        style(ax)
        ax.grid(False)
        ax.set_yticks([])
        ax.tick_params(axis='x', top=False, length=3, pad=3)
        for side in ['top', 'left', 'right']:
            ax.spines[side].set_visible(False)

    # (a): absolute-inch vertical coordinates keep annotation spacing predictable.
    a = fig.add_axes(inch(.14, 2.13, 6.77, 1.52))
    a.set(xlim=(0, 49.8), ylim=(0, 1.52))
    timeline_axes(a)
    a.set_xticks(list(range(0, 49, 6)))
    a.set_xticklabels([f'{h % 24:02d}:00' for h in range(0, 49, 6)])
    a.set_xlabel('Beijing Time (UTC+8)', labelpad=5)
    heading(fig, a, '(a)', 'One forecast cycle')
    for x in range(6, 48, 6):
        if x != TARGET_START:
            a.plot([x, x], [0, 1.02], color=GREY, linestyle=':', linewidth=.6, zorder=1)
    for x, day in [(0, 2), (24, 3), (48, 4)]:
        a.plot([x, x], [0, 1.37], color=LIGHT, linewidth=.55, zorder=1)
        add_text(a, x + .10, 1.50, f'Day {day}', ha='left', va='top', fontsize=9)

    pa = bar(a, 'a', 0, .83, .39)
    for patch, text, fontsize, color in [
        (pa[0], 'Computation and\ntransmission, 6 h', 7.5, INK),
        (pa[1], 'Available, 16 h\nbefore Day 3', 8.5, INK),
        (pa[2], 'Inputs for Day 3, 00:00–24:00', 8.5, 'white'),
    ]:
        label = a.text(patch.get_x() + patch.get_width() / 2, .83, text,
                       ha='center', va='center', fontsize=fontsize, color=color,
                       linespacing=1.0, zorder=5)
        if patch is pa[0]:
            # Matplotlib expresses bbox padding as a fraction of the font size.
            label.set_bbox({'facecolor': 'white', 'edgecolor': 'none',
                            'boxstyle': 'square,pad=0.1866666667'})  # 1.4 pt.

    # Separate levels let each short vertical leader end below both label lanes.
    add_text(a, INIT, 1.355, 'Initialised 18:00 UTC Day 1 (02:00 Day 2)',
             ha='left', va='top', fontsize=7.5)
    add_text(a, AVAILABLE, 1.205, 'Batch available 08:00 Day 2 (00:00 UTC)',
             ha='left', va='top', fontsize=7.5)
    for x, top in [(INIT, 1.240), (AVAILABLE, 1.091)]:
        a.plot([x, x], [top, 1.065], color=DARK, linewidth=.55, zorder=4)
    a.plot([INIT, AVAILABLE], [1.05, 1.05], linestyle='none', marker='v',
           markersize=3.5, markerfacecolor=DARK, markeredgewidth=0, zorder=5)

    dimension(a, INIT, LAST_STEP, .425)
    last_time = f'{LAST_STEP % 24:02d}:00'
    add_text(a, (INIT + LAST_STEP) / 2, .535,
             f'{BATCH_STEPS} hourly ECMWF steps, 02:00 Day 2 – {last_time} Day 4', fontsize=8.5)
    dimension(a, TARGET_START, TARGET_END, .125)
    add_text(a, (TARGET_START + TARGET_END) / 2, .235,
             f'Lead times {TARGET_START - INIT}–{TARGET_END - INIT} h after initialisation', fontsize=8.5)

    # (b): midnight ticks and noon labels share the same time geometry as the bars.
    b = fig.add_axes(inch(1.65, .48, 5.08, 1.10))
    b.set(xlim=(0, 123), ylim=(-.2, 3.8))
    timeline_axes(b)
    b.set_xticks(list(range(0, 121, 24)))
    b.set_xticklabels([])
    b.set_xticks(list(range(12, 109, 24)), minor=True)
    b.set_xticklabels([f'Day {day}' for day in range(2, 7)], minor=True)
    b.tick_params(axis='x', which='minor', length=0, pad=3, labelsize=8)
    b.set_xlabel('Beijing Time (UTC+8)', labelpad=5)
    heading(fig, b, '(b)', 'Consecutive daily batches')
    label, title = b.texts[-2:]
    base = offset_copy(b.transAxes, fig=fig, x=(.14 - 1.65) * 72, y=0, units='points')
    label.set_transform(base)
    title.set_transform(offset_copy(base, fig=fig, x=17, y=0, units='points'))
    for midnight in range(0, 121, 24):
        b.axvline(midnight, color=LIGHT, linestyle=(0, (3, 3)), linewidth=.55, zorder=1)
    for k, y in enumerate([3.3, 2.3, 1.3, .3]):
        shift = 24 * k
        bar(b, 'b', shift, y, .66)
        add_text(b, -2.6, y, f'Run 18:00 UTC Day {k + 1}', ha='right', fontsize=8.5,
                 clip_on=False)
        b.text(36 + shift, y, f'Day {k + 3}', ha='center', va='center',
               fontsize=8.5, color='white', zorder=5)
        b.plot(AVAILABLE + shift, y + .33, linestyle='none', marker='v',
               markersize=3.2, markerfacecolor=DARK, markeredgewidth=0,
               clip_on=False, zorder=5)
    return fig


if __name__ == '__main__':
    from public_figures import render
    print(render('fig_7'))
