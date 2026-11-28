"""Synthetic response surfaces for the two kiln targets.

Every row in this project is synthetic, and so are its targets. Specific heat
consumption (SHC, kcal/kg clinker) and free lime (%) are produced by the two
hand-written formulas below, plus Gaussian noise. The coefficients are round,
illustrative numbers chosen to give plausible magnitudes and signs. They are not
fitted to, or derived from, any plant's data.

Because the targets are a known function of the model's inputs plus noise of a
known size, the best R² any model can reach on held-out rows is roughly
1 - noise_sd**2 / var(target). `noise_ceiling_r2` computes that bound so reported
metrics can be read against it.
"""

import numpy as np

# Reference coal quality the deviations are measured from.
GCV_REF = 7000.0        # kcal/kg
ASH_REF = 7.0           # %

# SHC = intercept + operating-point terms + coal-quality terms + noise
SHC_INTERCEPT = 750.0   # kcal/kg clinker
SHC_BETA_FEED = 3.5     # per t/h of coal feed
SHC_BETA_RPM = -8.0     # per kiln rpm
SHC_BETA_FAN = -0.05    # per preheater-fan rpm
SHC_BETA_ASH = 6.0      # per % ash above ASH_REF
SHC_BETA_GCV = 0.04     # per kcal/kg GCV above GCV_REF (subtracted)
SHC_NOISE_SD = 12.0
SHC_CLIP = (500.0, 1200.0)

# Free lime = baseline + coal-quality terms + operating-point terms + noise
FL_BASE = 1.0           # %
FL_BETA_ASH = 0.05      # per % ash
FL_BETA_GCV = 0.0002    # per kcal/kg GCV above 6500 (subtracted)
FL_GCV_REF = 6500.0
FL_BETA_RPM = 0.12      # per rpm above 3.5
FL_RPM_REF = 3.5
FL_BETA_FEED = 0.003    # per t/h above 15 (subtracted)
FL_FEED_REF = 15.0
FL_BETA_FAN = 0.0005    # per rpm above 650 (subtracted)
FL_FAN_REF = 650.0
FL_NOISE_SD = 0.1
FL_CLIP = (0.5, 3.5)


def shc(feed_tph, kiln_rpm, fan_rpm, blend_ash, blend_gcv, rng: np.random.Generator):
    """Synthetic SHC in kcal/kg clinker."""
    noise = rng.normal(0.0, SHC_NOISE_SD, np.shape(feed_tph))
    value = (
        SHC_INTERCEPT
        + SHC_BETA_FEED * feed_tph
        + SHC_BETA_RPM * kiln_rpm
        + SHC_BETA_FAN * fan_rpm
        + SHC_BETA_ASH * (blend_ash - ASH_REF)
        - SHC_BETA_GCV * (blend_gcv - GCV_REF)
        + noise
    )
    return np.clip(value, *SHC_CLIP)


def free_lime(feed_tph, kiln_rpm, fan_rpm, blend_ash, blend_gcv, rng: np.random.Generator):
    """Synthetic free lime in %."""
    noise = rng.normal(0.0, FL_NOISE_SD, np.shape(feed_tph))
    value = (
        FL_BASE
        + FL_BETA_ASH * blend_ash
        - FL_BETA_GCV * (blend_gcv - FL_GCV_REF)
        + FL_BETA_RPM * (kiln_rpm - FL_RPM_REF)
        - FL_BETA_FEED * (feed_tph - FL_FEED_REF)
        - FL_BETA_FAN * (fan_rpm - FL_FAN_REF)
        + noise
    )
    return np.clip(value, *FL_CLIP)


NOISE_SD = {"shc": SHC_NOISE_SD, "free_lime": FL_NOISE_SD}


def noise_ceiling_r2(y_true, target: str) -> float:
    """Approximate best achievable R² on `y_true`, given the injected noise."""
    var = float(np.var(y_true))
    return float(1.0 - NOISE_SD[target] ** 2 / var) if var > 0 else float("nan")
