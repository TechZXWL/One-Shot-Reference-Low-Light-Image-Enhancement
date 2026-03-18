"""
Classical one-shot reference methods (no training).
- Reinhard: LAB color transfer, match mean/std to reference
- HistogramMatching: match per-channel histogram to reference
"""
import numpy as np
import cv2


def _rgb2lab(rgb):
    """RGB [0,1] -> LAB. L in [0,100], a,b in [-128,127] approx."""
    rgb_u8 = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB)
    return lab.astype(np.float64)


def _lab2rgb(lab):
    lab_u8 = np.clip(lab, 0, 255).astype(np.uint8)
    rgb = cv2.cvtColor(lab_u8, cv2.COLOR_LAB2RGB)
    return rgb.astype(np.float64) / 255.0


def reinhard_color_transfer_rgb(source, ref):
    """
    Reinhard color transfer in RGB space (per-channel mean/std matching).
    source, ref: (H,W,3) RGB float [0,1]
    returns: enhanced RGB float [0,1]
    """
    out = np.zeros_like(source)
    for c in range(3):
        s_mean, s_std = source[:, :, c].mean(), source[:, :, c].std()
        r_mean, r_std = ref[:, :, c].mean(), ref[:, :, c].std()
        if s_std < 1e-6:
            out[:, :, c] = source[:, :, c]
        else:
            out[:, :, c] = (source[:, :, c] - s_mean) * (r_std / s_std + 1e-8) + r_mean
    return np.clip(out, 0, 1)


def reinhard_color_transfer(source, ref):
    """
    Reinhard color transfer in LAB space.
    source, ref: (H,W,3) RGB float [0,1]
    returns: enhanced RGB float [0,1]
    """
    src_lab = _rgb2lab(source)
    ref_lab = _rgb2lab(ref)
    out = np.zeros_like(src_lab)
    for c in range(3):
        s_mean, s_std = src_lab[:, :, c].mean(), src_lab[:, :, c].std()
        r_mean, r_std = ref_lab[:, :, c].mean(), ref_lab[:, :, c].std()
        if s_std < 1e-6:
            out[:, :, c] = src_lab[:, :, c]
        else:
            out[:, :, c] = (src_lab[:, :, c] - s_mean) * (r_std / s_std) + r_mean
    return np.clip(_lab2rgb(out), 0, 1)


def histogram_matching(source, ref):
    """
    Match histogram of source to reference, per channel.
    source, ref: (H,W,3) RGB float [0,1]
    returns: enhanced RGB float [0,1]
    """
    out = np.zeros_like(source)
    bins = 256
    for c in range(3):
        src_flat = (np.clip(source[:, :, c], 0, 1) * (bins - 1)).flatten()
        ref_flat = (np.clip(ref[:, :, c], 0, 1) * (bins - 1)).flatten()
        src_hist, _ = np.histogram(src_flat, bins=bins, range=(0, bins))
        ref_hist, _ = np.histogram(ref_flat, bins=bins, range=(0, bins))
        src_cdf = np.cumsum(src_hist).astype(np.float64)
        ref_cdf = np.cumsum(ref_hist).astype(np.float64)
        src_cdf = src_cdf / (src_cdf[-1] + 1e-8)
        ref_cdf = ref_cdf / (ref_cdf[-1] + 1e-8)
        lut = np.zeros(bins)
        for i in range(bins):
            lut[i] = np.searchsorted(ref_cdf, src_cdf[i])
        lut = np.clip(lut, 0, bins - 1)
        idx = np.clip((source[:, :, c] * (bins - 1)).astype(np.int32), 0, bins - 1)
        out[:, :, c] = lut[idx] / (bins - 1)
    return np.clip(out, 0, 1)
