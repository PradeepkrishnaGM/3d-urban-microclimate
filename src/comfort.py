"""Pedestrian comfort classes from street-level wind speed, and a top-down before/after map."""
import numpy as np

NAMES = ("sit", "stand", "walk", "uncomfortable")
COLORS = ("#2a9d8f", "#8ab17d", "#e9c46a", "#e76f51")


def comfort_classes(speed, limits):
    """Class per cell: 0 sit, 1 stand, 2 walk, 3 uncomfortable; -1 inside buildings (NaN speed)."""
    if len(limits) != len(NAMES) - 1 or list(limits) != sorted(limits):
        raise ValueError("need three rising comfort limits")
    classes = np.digitize(np.nan_to_num(speed, nan=0.0), limits)
    return np.where(np.isnan(speed), -1, classes)


def reference_scale(speed, reference_speed):
    """Factor that scales speeds so the mean over the top layer equals `reference_speed`.
    Wind speed ratios in a city stay about the same for stronger or weaker wind."""
    top = float(np.nanmean(speed[:, :, -1]))
    if not top > 0:
        raise ValueError("no wind at the top of the area")
    return reference_speed / top


def ignore_small_changes(before, after, speed_change, min_change):
    """Keeps the "before" class where the speed changed less than `min_change` (m/s): such flips are cells
    sitting at a limit, mostly the model's faint far-away noise. Buildings (-1) are kept as they are."""
    small = np.nan_to_num(np.abs(speed_change), nan=np.inf) < min_change
    return np.where(small & (before >= 0) & (after >= 0), before, after)


def class_shares(classes):
    """Share of air cells in each class."""
    air = classes[classes >= 0]
    return [float((air == c).mean()) if air.size else 0.0 for c in range(len(NAMES))]


def shares_table(before, after):
    rows = [f"{'class':<14}{'before':>8}{'after':>8}"]
    for name, b, a in zip(NAMES, class_shares(before), class_shares(after)):
        rows.append(f"{name:<14}{b:>8.1%}{a:>8.1%}")
    return "\n".join(rows)


def comfort_figure(before, after, spacing, path, height):
    """Saves three top-down maps: comfort before, comfort after, and where it got better or worse."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    extent = (0, before.shape[0] * spacing[0], 0, before.shape[1] * spacing[1])
    classes = ListedColormap(["#555555", *COLORS])
    change = np.where((before < 0) | (after < 0), np.nan, after - before).astype(float)
    building = np.where((before < 0) | (after < 0), 1.0, np.nan)
    new = np.where((after < 0) & (before >= 0), 1.0, np.nan)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5), constrained_layout=True)
    for ax, grid, title in ((axes[0], before, "Comfort before"), (axes[1], after, "Comfort after")):
        ax.imshow(grid.T, origin="lower", extent=extent, cmap=classes, vmin=-1.5, vmax=3.5, interpolation="nearest")
        ax.set_title(f"{title} ({height:.1f} m above ground)")
    axes[2].imshow(np.sign(change).T, origin="lower", extent=extent, cmap="coolwarm", vmin=-1, vmax=1,
                   interpolation="nearest")
    axes[2].imshow(building.T, origin="lower", extent=extent, cmap=ListedColormap(["#555555"]), interpolation="nearest")
    axes[2].set_title("Class change: red = windier class, blue = calmer class")
    for ax in axes[1:]:
        ax.imshow(new.T, origin="lower", extent=extent, cmap=ListedColormap(["orange"]), interpolation="nearest")
    for ax in axes:
        ax.set_xlabel("x (m), wind blows along +x")
        ax.set_ylabel("y (m)")
    legend = [Patch(color=c, label=n) for c, n in zip(COLORS, NAMES)]
    legend += [Patch(color="#555555", label="building"), Patch(color="orange", label="new building")]
    fig.legend(handles=legend, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.06))
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
