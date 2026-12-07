"""Save a Matplotlib figure as EPS for Elsevier vector artwork.

EPS has no transparency, so every partly transparent artist is first given the
opaque colour it shows over a white background (same appearance, no alpha).
"""
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.collections import Collection


def _flat(rgba, alpha=None):
    r, g, b, a = mcolors.to_rgba(rgba)
    a = a if alpha is None else a * alpha
    return (1 - a + a * r, 1 - a + a * g, 1 - a + a * b, 1.0)


def flatten_alpha(fig):
    for art in fig.findobj():
        al = art.get_alpha() if hasattr(art, "get_alpha") else None
        if isinstance(art, Line2D):
            art.set_color(_flat(art.get_color(), al))
            for get, set_ in ((art.get_markerfacecolor, art.set_markerfacecolor),
                              (art.get_markeredgecolor, art.set_markeredgecolor)):
                c = get()
                if c not in (None, "none") and not (isinstance(c, str) and c == "auto"):
                    set_(_flat(c, al))
            art.set_alpha(None)
        elif isinstance(art, Patch):
            fc, ec = art.get_facecolor(), art.get_edgecolor()
            art.set_alpha(None)
            # get_facecolor/get_edgecolor already include the artist's alpha
            if fc[3] > 0: art.set_facecolor(_flat(fc))
            if ec[3] > 0: art.set_edgecolor(_flat(ec))
        elif isinstance(art, Collection):
            fcs, ecs = art.get_facecolor(), art.get_edgecolor()
            art.set_alpha(None)
            if len(fcs): art.set_facecolor([_flat(c) if c[3] > 0 else c for c in fcs])
            if len(ecs): art.set_edgecolor([_flat(c) if c[3] > 0 else c for c in ecs])


def save_eps(fig, path, **kw):
    import matplotlib as mpl
    flatten_alpha(fig)
    with mpl.rc_context({"ps.fonttype": 3}):
        fig.savefig(path, format="eps", facecolor="white", **kw)
    import os
    if os.environ.get("EPS_CHECK_PNG"):  # what the EPS draws, for checking only
        fig.savefig(os.environ["EPS_CHECK_PNG"] + os.path.basename(path)[:-4] + ".png", dpi=200, facecolor="white", **kw)
