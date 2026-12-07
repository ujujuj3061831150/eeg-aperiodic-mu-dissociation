"""Save publication figures and print previews with Matplotlib and Pillow."""

from pathlib import Path

from PIL import Image


def export_figure(fig, basename, formats, size_inches, dpi, grayscale_preview):
    """Write matched figure exports without changing the logical panel layout."""
    fig.set_size_inches(*size_inches)
    output = Path(basename)
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in formats:
        fig.savefig(output.with_suffix(f".{suffix}"), dpi=dpi, bbox_inches="tight",
                    pad_inches=0.05, facecolor="white")
    if grayscale_preview:
        png = output.with_suffix(".png")
        with Image.open(png) as image:
            image.convert("L").save(output.with_name(output.name + "_grayscale.png"),
                                    dpi=image.info.get("dpi", (dpi, dpi)))

