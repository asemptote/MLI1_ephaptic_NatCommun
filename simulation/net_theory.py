"""Analytic firing-rate theory and leak-potential calibration for the network's EIF
neurons -- the deterministic counterpart to the simulated populations.
"""

import numpy as np
import scipy.integrate
import scipy.special
import scipy.optimize


def nu0_Hz(vL_mV, DT_mV, vT_mV, vr_mV, tau_ms, vth_hat=20):
    """Rate from Fourcaud-Trocme et al. 2003, Eq. 26 (zero noise).

    vth_hat is the upper integration limit in hat units (v-vT)/DT, large enough to be the
    effective +inf threshold; its default 20 is in hat units, unrelated to the coincidental
    vth_mV = 20 mV.
    """
    vL_hat = (vL_mV - vT_mV) / DT_mV
    vr_hat = (vr_mV - vT_mV) / DT_mV
    integ = scipy.integrate.quad(
        lambda v_hat: 1 / (np.exp(v_hat) - v_hat + vL_hat),
        vr_hat,
        vth_hat,
        points=(vL_hat - scipy.special.lambertw(-np.exp(vL_hat)).real,),
    )
    return 1000 / (tau_ms * integ[0])


def nu_refractory_Hz(
    vL_mV,
    DT_mV,
    vT_mV,
    vr_mV,
    tau_ms,
    tau_rp_min_ms,
    tau_rp_max_ms,
    tau_r_ms,
    vth_hat=20,
    n_rp=12,
):
    """Per ISI: during the refractory window tau_rp (redrawn uniformly on [tau_rp_min,
    tau_rp_max] each spike, a renewal process) Ispike is gated off, so v recovers from vr
    toward vL by leak to v* = vL + (vr-vL)*exp(-(tau_rp-tau_r)/tau_m); Ispike then drives
    the EIF climb v* -> threshold. ISI = tau_rp + climb, so rate = 1 / E[ISI]. Reduces to
    nu0_Hz as the refractory window vanishes (v* -> vr).
    """
    vL_hat = (vL_mV - vT_mV) / DT_mV
    single = tau_rp_max_ms - tau_rp_min_ms < 1e-9
    taus = (
        np.array([tau_rp_min_ms])
        if single
        else np.linspace(tau_rp_min_ms, tau_rp_max_ms, n_rp)
    )
    v_stars = vL_mV + (vr_mV - vL_mV) * np.exp(-(taus - tau_r_ms) / tau_ms)
    v_stars_hat = (v_stars - vT_mV) / DT_mV

    # All active climbs share one integrand 1/(e^v - v + vL_hat) and upper bound
    # vth_hat; only the lower bound v_stars_hat varies with tau_rp. So build one
    # reverse-cumulative integral and read off each climb time, not a quad per tau_rp.
    # Grid densified near the drift minimum (v_hat ~ 0) where the integrand peaks.
    grid = np.unique(
        np.concatenate(
            [
                np.linspace(v_stars_hat.min(), vth_hat, 400),
                np.linspace(max(v_stars_hat.min(), -4.0), min(vth_hat, 4.0), 600),
            ]
        )
    )
    integrand = 1.0 / (np.exp(grid) - grid + vL_hat)
    seg = 0.5 * (integrand[:-1] + integrand[1:]) * np.diff(grid)
    cum_from_top = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])
    T_act = tau_ms * np.interp(v_stars_hat, grid, cum_from_top)

    mean_T_act = (
        T_act[0]
        if single
        else np.trapezoid(T_act, taus) / (tau_rp_max_ms - tau_rp_min_ms)
    )
    mean_isi_ms = 0.5 * (tau_rp_min_ms + tau_rp_max_ms) + mean_T_act
    return 1000.0 / mean_isi_ms


def find_vL_refractory(
    target_rate_Hz,
    DT_mV,
    vT_mV,
    vr_mV,
    tau_ms,
    tau_rp_min_ms,
    tau_rp_max_ms,
    tau_r_ms,
    vth_mV=20,
):
    vL_lo, vL_hi = vT_mV - (1 - 1e-5) * DT_mV, vth_mV
    rate_fn = lambda vL: nu_refractory_Hz(
        vL,
        DT_mV,
        vT_mV,
        vr_mV,
        tau_ms,
        tau_rp_min_ms,
        tau_rp_max_ms,
        tau_r_ms,
    )
    target_clipped = np.clip(
        target_rate_Hz, rate_fn(vL_lo) * (1 + 1e-6), rate_fn(vL_hi) * (1 - 1e-6)
    )
    res = scipy.optimize.root_scalar(
        lambda vL: rate_fn(vL) - target_clipped, bracket=(vL_lo, vL_hi)
    )
    return res.root


def find_vL(target_nu0_Hz, DT_mV, vT_mV, vr_mV, tau_ms, vth_mV=20):
    vL_lo, vL_hi = vT_mV - (1 - 1e-5) * DT_mV, vth_mV
    rate_lo = nu0_Hz(vL_lo, DT_mV, vT_mV, vr_mV, tau_ms)
    rate_hi = nu0_Hz(vL_hi, DT_mV, vT_mV, vr_mV, tau_ms)
    target_clipped = np.clip(target_nu0_Hz, rate_lo * (1 + 1e-6), rate_hi * (1 - 1e-6))
    res = scipy.optimize.root_scalar(
        lambda vL_mV: nu0_Hz(vL_mV, DT_mV, vT_mV, vr_mV, tau_ms) - target_clipped,
        bracket=(vL_lo, vL_hi),
    )
    return res.root


def max_tau_rp_ms(min_tau_rp_ms, max_rate_Hz) -> np.complex128:
    """Return is np.complex128 (scipy's lambertw is always complex): imaginary part ~0
    normally, nonzero when max_rate_Hz is unreachable for the given min_tau_rp_ms (W_{-1}
    leaves the reals); callers take .real.

    TODO: the derivation of this inverse is not written down.
    """
    return (
        -1000
        * scipy.special.lambertw(
            -(min_tau_rp_ms / 1000)
            * max_rate_Hz
            * np.exp(-(min_tau_rp_ms / 1000) * max_rate_Hz),
            -1,
        )
        / max_rate_Hz
    )
