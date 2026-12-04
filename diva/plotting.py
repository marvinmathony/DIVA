"""Figure style shared by all paper figures: Nature artwork palette, model colours and display names of the models."""
import matplotlib.pyplot as plt
import matplotlib.text
import numpy as np
from matplotlib.colors import to_rgb, to_hex

__all__ = ["nature_colors", "lighten", "COL_DIVA", "COL_CPRNN", "COL_RNN", "COL_BEST_HIER", "COL_BEST_CP", "COL_SIMPLIFIED_HIER",
           "COL_SIMPLIFIED_CP", "COL_OBSERVED", "MODEL_NAMES", "relabel", "set_nature_style", "MM"]

MM = 1 / 25.4   # inches per millimetre; journal widths are given in mm

# Nature artwork palette, https://www.nature.com/documents/natrev-artworkguide.pdf
nature_colors = {
    'Stone':      ['#f7f5efff', '#e4e0ceff', '#c6c2a6ff', '#a8a386ff', '#888366ff', '#625f4aff'],
    'Grey':       ['#e6e6edff', '#c8cedaff', '#99a3b4ff', '#6f7b91ff', '#49566dff', '#253247ff'],
    'Red':        ['#fad0ceff', '#eda4a7ff', '#de6866ff', '#c93e3fff', '#9c2826ff', '#741915ff'],
    'Blue':       ['#c8e7fbff', '#9dcbecff', '#5799d1ff', '#0272b2ff', '#014e91ff', '#012c5cff'],
    'Yellow':     ['#fff1c3ff', '#f6dc8aff', '#ebc850ff', '#cca02cff', '#9c7717ff', '#6b5513ff'],
    'Olive':      ['#f4f1b3ff', '#dfdc67ff', '#c9c700ff', '#9ba415ff', '#66771eff', '#36461aff'],
    'Green':      ['#d9e8c6ff', '#a0ca79ff', '#62b347ff', '#459434ff', '#227130ff', '#163b1cff'],
    'Teal':       ['#cce7eeff', '#97d2d4ff', '#4bbcbdff', '#019aa3ff', '#016879ff', '#00394eff'],
    'Purple':     ['#ebd6e9ff', '#d3aad1ff', '#bb7cb4ff', '#a84e94ff', '#792c74ff', '#481951ff'],
    'Orange':     ['#fde0bdff', '#fbc07fff', '#f59a45ff', '#ec6f00ff', '#b74f06ff', '#843200ff'],
    'Skin tones': ['#f8e6d7ff', '#ddbda3ff', '#bf997dff', '#936a57ff', '#755040ff', '#442d1fff'],
}

def lighten(color, amount=0.5):
    """Blend a colour towards white by `amount` (0 = unchanged, 1 = white)."""
    c = np.array(to_rgb(color))
    return to_hex(c + (1 - c) * amount)


# One colour per model, used in every figure
COL_DIVA            = "#132551"
COL_CPRNN           = lighten(COL_DIVA, 0.2)
COL_RNN             = "#f59e57"
COL_BEST_HIER       = "#D04C4C"
COL_BEST_CP         = "#dd9e9e"
COL_SIMPLIFIED_HIER = "#6f64842c"
COL_SIMPLIFIED_CP   = lighten(COL_SIMPLIFIED_HIER, 0.4)
COL_OBSERVED        = nature_colors["Grey"][5]   # participants' own behaviour / ground truth


def set_nature_style():
    """Base rcParams of the journal style (Nimbus Sans, 7-8 pt, no top/right spines)."""
    plt.rcParams.update({'pdf.fonttype': 42, 'font.family': 'Nimbus Sans', 'font.size': 8, 'axes.titlesize': 8, 'axes.titleweight': 'bold',
                         'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'legend.frameon': False,
                         'axes.linewidth': 1, 'xtick.major.width': 1, 'ytick.major.width': 1, 'xtick.minor.width': 1, 'ytick.minor.width': 1,
                         'axes.spines.top': False, 'axes.spines.right': False, 'figure.autolayout': True})


# Internal model identifiers -> names used in the paper
MODEL_NAMES = {"IDRNN": "DIVA", "CP RNN": "CPRNN", "Cog model EM": "Best hier.", "Cog model CP": "Best CP",
               "Ill-spec. EM": "Simplified hier.", "Ill-spec. CP": "Simplified CP"}


def relabel(fig, names=MODEL_NAMES):
    """Rewrite model names in every text artist of `fig` (titles, tick labels, legends, annotations); call right before saving.

    Args:
        fig (matplotlib.figure.Figure): Figure to relabel in place.
        names (dict): Mapping from internal identifier to display name.
    """
    def sub(s):
        for old, new in names.items(): s = s.replace(old, new)
        return s
    for t in fig.findobj(matplotlib.text.Text): t.set_text(sub(t.get_text()))
    fig.canvas.draw()  # tick labels only exist (from their formatter) after a draw
    for ax in fig.get_axes():
        for axis in (ax.xaxis, ax.yaxis):
            labels = [t.get_text() for t in axis.get_ticklabels()]
            if any(old in l for l in labels for old in names): axis.set_ticks(axis.get_ticklocs(), [sub(l) for l in labels])
