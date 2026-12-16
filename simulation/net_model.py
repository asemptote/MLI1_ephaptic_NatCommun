"""Neuron and synapse definitions (including voltage-clamped variants), geometry and
population helpers, and the vL leak-potential calibration helpers used by the builders.
"""

import ANNarchy as ann
import numpy as np
import tomlkit
from tqdm import tqdm

import logging
import time

import net_theory
import utils

logger = logging.getLogger(__name__)


def init_net(toml_files, kwargs, net_params=None):
    """net_params, when given, is a frozen config built straight (the live toml + kwargs are
    skipped), pinning a resumed batch to its creation-time params. seed+1 keeps ANNarchy's
    conductance-noise rng off the numpy build stream (seed); num_threads=1 locks in the
    single-threaded execution the codebase assumes, so the seeded noise is reproducible.
    """
    ann.clear()
    if net_params is None:
        net_params = {}
        for toml_file in toml_files:
            with open(toml_file) as f:
                utils.recursive_update(net_params, tomlkit.load(f).unwrap())
        utils.recursive_update(net_params, kwargs)
    ann.setup(dt=net_params["dt_ms"], seed=net_params["seed"] + 1, num_threads=1)
    return net_params, ann.Network(), np.random.default_rng(net_params["seed"])


MLI_neuron_parameters = """
        Cm_pF = 0
        tau_ms = 0
        DT_mV = 0 : population
        vT_mV = 0 : population
        vth_mV = 0 : population
        vr_mV = 0 : population
        tau_r_ms = 0 : population
        tau_rp_ms_min = 0 : population
        tau_rp_ms_max = 0 : population
        px_um = 0
        py_um = 0
        pz_um = 0
        rx_um = 0 : population  # dendritic arbor half-width
        ry_um = 0 : population
        rz_um = 0 : population
        ax_um = 0 : population  # axonal arbor half-width
        ay_um = 0 : population
        az_um = 0 : population
        ge0_nS = 0 : population       # mean background excitatory (mini/channel) conductance
        gi0_nS = 0 : population       # mean background inhibitory conductance
        sigma_ge_nS = 0 : population  # excitatory conductance fluctuation amplitude
        sigma_gi_nS = 0 : population  # inhibitory conductance fluctuation amplitude
        tau_ge_ms = 1 : population    # AMPA-like correlation time
        tau_gi_ms = 1 : population    # GABA_A-like correlation time (set slower, ~5)
        vE_mV = 0 : population
        vI_mV = 0 : population
        Iext_pA = 0
        target_rate_Hz = 0
        tau_est_ms = 200 : population
        eta_mV_per_Hz_ms = 0 : population
    """

# Homeostatic rate calibration: r_est_Hz is an exp-window rate estimate (the
# += 1000/tau_est_ms in reset makes its mean the rate in Hz); vL_mV integrates the
# rate error toward target_rate_Hz. eta = 0 (default) freezes vL; set > 0 only to
# calibrate, then freeze. See calibrate_vL.
MLI_neuron = ann.Neuron(
    parameters=MLI_neuron_parameters,
    equations="""
        dr_est_Hz/dt = -r_est_Hz/tau_est_ms : init=0
        dvL_mV/dt = eta_mV_per_Hz_ms * (target_rate_Hz - r_est_Hz) : init=-60
        IL_pA = (vL_mV - v_mV) * (Cm_pF/tau_ms)
        Ispike_pA = DT_mV * exp((v_mV - vT_mV) / DT_mV) * (Cm_pF/tau_ms) * ite(t - t_last < tau_rp_ms, 0, 1)
        Igap_pA = g_Igap_pA
        dge_N_nS/dt = (ge0_nS - ge_N_nS)/tau_ge_ms + sigma_ge_nS*Normal(0, 1)/sqrt(dt*tau_ge_ms) : init=0, min=0
        dgi_N_nS/dt = (gi0_nS - gi_N_nS)/tau_gi_ms + sigma_gi_nS*Normal(0, 1)/sqrt(dt*tau_gi_ms) : init=0, min=0
        Ispon_pA = ge_N_nS * (vE_mV - v_mV) + gi_N_nS * (vI_mV - v_mV)
        IAMPA_pA = (vE_mV - v_mV) * g_AMPA_nS
        IGABA_pA = (vI_mV - v_mV) * g_GABA_nS
        tau_rp_ms += ite((AP > 0) and (v_mV < vr_mV), -tau_rp_ms + tau_rp_ms_min + (tau_rp_ms_max-tau_rp_ms_min)*Uniform(0, 1), 0) : init=1
        AP += ite((AP > 0) and (v_mV < vr_mV), -1, 0) : int
        dv_mV/dt = (
            (1-AP) * (IL_pA + Ispike_pA + Ispon_pA + Igap_pA + IGABA_pA + IAMPA_pA + Iext_pA) / Cm_pF
            + AP * (vr_mV-vth_mV)/tau_r_ms
        ) : init=-100
    """,
    spike="(v_mV > vth_mV) and (AP < 1)",
    reset="""
        AP = 1
        v_mV = vth_mV
        r_est_Hz += 1000/tau_est_ms
    """,
)


voltage_clamped_MLI_neuron = ann.Neuron(
    parameters=MLI_neuron_parameters + """
        vclamp_mV = 0
    """,
    equations="""
        dge_N_nS/dt = (ge0_nS - ge_N_nS)/tau_ge_ms + sigma_ge_nS*Normal(0, 1)/sqrt(dt*tau_ge_ms) : init=0, min=0
        dgi_N_nS/dt = (gi0_nS - gi_N_nS)/tau_gi_ms + sigma_gi_nS*Normal(0, 1)/sqrt(dt*tau_gi_ms) : init=0, min=0
        Ispon_pA = ge_N_nS * (vE_mV - v_mV) + gi_N_nS * (vI_mV - v_mV)
        IAMPA_pA = (vE_mV - v_mV) * g_AMPA_nS
        IGABA_pA = (vI_mV - v_mV) * g_GABA_nS
        Igap_pA = g_Igap_pA
        dv_mV/dt = 0 : init=-100  # soma clamped: synaptic currents recorded, v held
    """,
    spike="v_mV > 1000",
)

PC_neuron_parameters = """
        Cm_s_pF = 20 : population
        Cm_d_pF = 1500 : population
        gL_s_nS = 0.1 : population
        gL_d_nS = 7.5 : population
        gj_nS = 170 : population
        DT_mV = 0.75 : population
        vT_mV = -45 : population
        vth_mV = 20 : population
        vr_mV = -55 : population
        tau_r_ms = 0.1 : population
        px_um = 0
        py_um = 0
        pz_um = 0
        rx_um = 100 : population  # dendritic arbors
        ry_um = 200 : population
        rz_um = 7.5 : population
        vL_d_mV = -60
        vL_mV = 1300  # determined manually
        vE_mV = 0 : population
        vI_mV = -70 : population
    """

# PC neuron from Ostojic et al. 2015 (deviations noted beside parameters); linear
# reset added as in the MLIs.
PC_neuron = ann.Neuron(
    parameters=PC_neuron_parameters,
    equations="""
        IL_s_pA = gL_s_nS * (vL_mV - v_mV)
        IL_d_pA = gL_d_nS * (vL_d_mV - v_d_mV)

        Ispike_pA = (gL_s_nS + gj_nS) * DT_mV * exp((v_mV - vT_mV) / DT_mV)
        Ijunc_s_pA = gj_nS * (v_d_mV - v_mV)
        
        IGABA_s_pA = g_GABA_s_nS * (vI_mV - v_mV)
        IGABA_d_pA = g_GABA_d_nS * (vI_mV - v_d_mV)

        IAMPA_s_pA = g_AMPA_s_nS * (vE_mV - v_mV)
        IAMPA_d_pA = g_AMPA_d_nS * (vE_mV - v_d_mV)

        # Somatic voltage (Ispon_pA removed)
        AP += ite((AP > 0) and (v_mV < vr_mV), -1, 0) : int
        dv_mV/dt = (
            (1-AP) * (IL_s_pA + Ispike_pA + Ijunc_s_pA + IGABA_s_pA + IAMPA_s_pA + g_Icap_pA) / Cm_s_pF
            + AP * (vr_mV-vth_mV)/tau_r_ms
        ) : init=-100
        # Dendritic voltage (init. value tuned using spon. act. sims)
        dv_d_mV/dt = (IL_d_pA - Ijunc_s_pA + IGABA_d_pA + IAMPA_d_pA) / Cm_d_pF : init=-50
    """,
    spike="(v_mV > vth_mV) and (AP < 1)",
    reset="""
        AP = 1
        v_mV = vth_mV
        v_d_mV -= 0.5
    """,
)


voltage_clamped_PC_neuron = ann.Neuron(
    parameters=PC_neuron_parameters + """
        vclamp_mV = 0
    """,
    equations="""
        IL_d_pA = gL_d_nS * (vL_d_mV - v_d_mV)
        Ijunc_s_pA = gj_nS * (v_d_mV - v_mV)
        
        IGABA_s_pA = g_GABA_s_nS * (vI_mV - v_mV)
        IGABA_d_pA = g_GABA_d_nS * (vI_mV - v_d_mV)

        IAMPA_s_pA = g_AMPA_s_nS * (vE_mV - v_mV)
        IAMPA_d_pA = g_AMPA_d_nS * (vE_mV - v_d_mV)

        dv_mV/dt = 0 : init=-100  # voltage clamped
        dv_d_mV/dt = (IL_d_pA - Ijunc_s_pA + IGABA_d_pA + IAMPA_d_pA) / Cm_d_pF : init=-50
    """,
    spike="v_mV > 1000",
)


electrical_syn = ann.Synapse(
    # the weight `w` represents `g_gap_nS`
    psp="w * (pre.v_mV - post.v_mV)",
)

diff_exp_syn = ann.Synapse(
    parameters="""
        tau_r_ms = 0 : projection
        tau_d_ms = 0 : projection
    """,
    equations="""
        tau_r_ms * dx/dt = -x
        tau_d_ms * ds/dt = x - s
    """,
    # `w` is the peak of the trace in nS; the exponent normalizes the jump in x so
    # the resulting s waveform peaks at exactly w (derivation below).
    pre_spike="x += w * (tau_d_ms/tau_r_ms)**(tau_d_ms/(tau_d_ms-tau_r_ms))",
    # Derivation: see Brunel and Wang (2003), Eqs. (2-3) along with p. 2
    # peak = (amp/tau_d) * (tau_r/tau_d)**(tau_r/(tau_d-tau_r))
    # thus amp = peak * tau_d *  (tau_d/tau_r)**(tau_r/(tau_d-tau_r))
    # thus \Delta x = amp / tau_r = peak * (tau_d/tau_r)**(1 + tau_r/(tau_d-tau_r))
    #    = peak * (tau_d/tau_r)**(tau_d/(tau_d-tau_r))
    psp="s",
)


def make_staggered_grid(x_max, y_max, spacing, stagger_factor):
    x_arr, y_arr = np.meshgrid(
        np.arange(0, x_max, spacing, dtype=float),
        np.arange(0, y_max, spacing, dtype=float),
        indexing="ij",
    )
    y_arr += (x_arr / stagger_factor) % spacing
    return x_arr.flatten(), y_arr.flatten()


def volume_overlap_matrix(
    p_post: np.ndarray,
    r_post: np.ndarray,
    p_pre: np.ndarray,
    r_pre: np.ndarray,
    remove_autapses: bool = False,
    r_post_neg: np.ndarray = None,
    r_pre_neg: np.ndarray = None,
):
    if r_post_neg is None:
        r_post_neg = r_post
    if r_pre_neg is None:
        r_pre_neg = r_pre
    overlap_vol: np.ndarray = (
        (
            np.minimum(
                (p_post + r_post)[:, np.newaxis, :],
                (p_pre + r_pre)[np.newaxis, :, :],
            )
            - np.maximum(
                (p_post - r_post_neg)[:, np.newaxis, :],
                (p_pre - r_pre_neg)[np.newaxis, :, :],
            )
        )
        .clip(0, None)
        .prod(axis=-1)
    )
    if remove_autapses:
        np.fill_diagonal(overlap_vol, 0)
    return overlap_vol


def draw_positions(
    n_cells,
    bounds,
    min_spacing,
    max_attempts=100,
    rng=None,
    y_slope=0.0,
    existing_pos=None,
):
    """y_slope is a dimensionless linear density gradient along y (bounds index 1), applied by
    thinning and normalized to the layer: +1 doubles density at the upper edge and empties
    the lower edge (relative to centre), -1 reverses, 0 is uniform. Total count is preserved
    (the linear term integrates to zero over the symmetric domain).
    """
    rng = np.random.default_rng(rng)
    bounds = np.asarray(bounds)
    pos = np.empty((n_cells, len(bounds)))
    for i in range(n_cells):
        placed = (
            pos[:i] if existing_pos is None else np.concatenate([existing_pos, pos[:i]])
        )
        for _ in range(max_attempts):
            candidate = rng.random(len(bounds)) * bounds
            if y_slope != 0.0:
                accept_prob = (1 + y_slope * (2 * candidate[1] / bounds[1] - 1)) / (
                    1 + abs(y_slope)
                )
                if rng.random() >= accept_prob:
                    continue
            if len(placed) == 0 or np.all(
                np.linalg.norm(placed - candidate, axis=1) >= min_spacing
            ):
                pos[i] = candidate
                break
        else:
            raise ValueError(f"Failed to place cell {i} after {max_attempts} attempts")
    rng.shuffle(pos)
    return pos


def set_vL(pop, progress=False):
    """WORKAROUND: wrap in np.array -- ANNarchy bug (Population.py:L344) leaves list-valued
    local params unconverted to ndarray before compilation.
    """
    pop.vL_mV = np.array(
        [
            net_theory.find_vL(
                pop.target_rate_Hz[i],
                pop.DT_mV,
                pop.vT_mV,
                pop.vr_mV,
                pop.tau_ms[i],
            )
            for i in tqdm(range(len(pop)), disable=not progress)
        ]
    )


def set_vL_refractory(pop, progress=False):
    pop.vL_mV = np.array(
        [
            net_theory.find_vL_refractory(
                pop.target_rate_Hz[i],
                pop.DT_mV,
                pop.vT_mV,
                pop.vr_mV,
                pop.tau_ms[i],
                pop.tau_rp_ms_min,
                pop.tau_rp_ms_max,
                pop.tau_r_ms,
            )
            for i in tqdm(range(len(pop)), disable=not progress)
        ]
    )


# E and I background channel noise share the same conductance statistics by default
# (ratio 1.0: sigma_gi = sigma_ge, and with SIGMA_TO_MEAN_FACTOR each mean matches too).
# Set to the driving-force ratio (vE-v)/(v-vI) ~ 3 at the MLI operating point (~-60 mV:
# 60/20) instead if you want balanced E/I *current*-noise amplitude.
SIGMA_GI_GE_RATIO = 1.0
# Mean conductance = factor * sigma. factor >= 2 keeps the min=0 clip in the tail
# (~2% at 2 sigma) so the OU conductance stays ~Gaussian, not rectifying; scaling the
# mean with sigma keeps clipping rare across a sigma sweep.
SIGMA_TO_MEAN_FACTOR = 2.0


def set_background_noise(
    pop,
    sigma_ge_nS,
    sigma_gi_ratio=SIGMA_GI_GE_RATIO,
    mean_factor=SIGMA_TO_MEAN_FACTOR,
):
    sigma_gi_nS = sigma_gi_ratio * sigma_ge_nS
    pop.sigma_ge_nS = sigma_ge_nS
    pop.sigma_gi_nS = sigma_gi_nS
    pop.ge0_nS = mean_factor * sigma_ge_nS
    pop.gi0_nS = mean_factor * sigma_gi_nS


def calibrate_vL(
    net,
    pop_name,
    eta_mV_per_Hz_ms=1e-4,
    tau_est_ms=300.0,
    chunk_ms=1000.0,
    window_chunks=4,
    rel_tol=0.1,
    max_chunks=40,
    sample_period_ms=20.0,
    vL_bounds=(-90.0, 20.0),
    verbose=False,
):
    pop = net.get_population(pop_name)
    set_vL_refractory(pop)
    pop.tau_est_ms = tau_est_ms
    pop.r_est_Hz = np.asarray(pop.target_rate_Hz, dtype=float)
    pop.eta_mV_per_Hz_ms = eta_mV_per_Hz_ms

    vL_mon = ann.Monitor(pop, "vL_mV", period=sample_period_ms)
    net.add(vL_mon)
    mon = net.get(vL_mon)
    spike_mon = ann.Monitor(pop, "spike")
    net.add(spike_mon)
    spk_mon = net.get(spike_mon)

    target = np.asarray(pop.target_rate_Hz, dtype=float)
    prev_mean = np.asarray(pop.vL_mV, dtype=float)
    chunk_means = []
    chunk_counts = []
    drift_hist = []
    start_time = time.perf_counter()
    for chunk in range(1, max_chunks + 1):
        net.simulate(chunk_ms)
        chunk_mean = np.asarray(mon.get("vL_mV")).mean(axis=0)
        chunk_means.append(chunk_mean)
        counts = np.zeros(pop.size)
        for rank, spike_steps in spk_mon.get("spike").items():
            counts[rank] = len(spike_steps)
        chunk_counts.append(counts)
        drift = np.abs(chunk_mean - prev_mean).max()
        drift_hist.append(drift)
        prev_mean = chunk_mean
        plateaued = False
        if chunk >= 2 * window_chunks:
            recent = np.mean(drift_hist[-window_chunks:])
            earlier = np.mean(drift_hist[-2 * window_chunks : -window_chunks])
            plateaued = recent >= earlier * (1 - rel_tol)
        if verbose:
            rate_err = np.abs(np.asarray(pop.r_est_Hz, dtype=float) - target)
            logger.info(
                f"calibrate_vL {pop_name} chunk {chunk}: max|dvL|={drift:.4f} mV, "
                f"rate_err mean={rate_err.mean():.2f} max={rate_err.max():.2f} Hz"
                + (" (plateau)" if plateaued else "")
            )
        if plateaued:
            break

    window = min(window_chunks, len(chunk_means))
    vL_window_mean = np.mean(chunk_means[-window:], axis=0)
    n_clipped = int(
        np.count_nonzero(
            (vL_window_mean < vL_bounds[0]) | (vL_window_mean > vL_bounds[1])
        )
    )
    vL_calibrated = np.clip(vL_window_mean, vL_bounds[0], vL_bounds[1])
    mon.stop()
    spk_mon.stop()

    elapsed_s = time.perf_counter() - start_time
    window_ms = window * chunk_ms
    measured_rate = np.sum(chunk_counts[-window:], axis=0) / (window_ms / 1000.0)
    status = "plateau" if plateaued else "MAX REACHED, no plateau"
    clipped_note = f"; {n_clipped} cells clipped to vL_bounds" if n_clipped else ""
    log = logger.info if plateaued else logger.warning
    log(
        f"calibrate_vL {pop_name}: {chunk} chunks ({status}, {chunk * chunk_ms / 1000:.0f} s sim, "
        f"{elapsed_s:.1f} s wall), measured rate {measured_rate.mean():.2f}+-{measured_rate.std():.2f} Hz "
        f"vs target {target.mean():.2f}+-{target.std():.2f} Hz{clipped_note}"
    )

    pop.eta_mV_per_Hz_ms = 0.0
    pop.vL_mV = vL_calibrated
    return vL_calibrated


def add_mirror_pop(
    net: ann.Network,
    pop_name: str,
    mirror_pop_name: str,
    neuron_model: ann.Neuron,
    pop_ranks: np.ndarray = None,
    sparse_proj_weights: dict[str, np.ndarray] = {},
    delays_ms: dict[str, float] = {},
):
    """External Poisson inputs (*ext_proj) are skipped, reproducing slice conditions. Weights
    and delays must be passed in -- ANNarchy drops them before compilation.
    """
    pop = net.get_population(pop_name)
    if pop_ranks is None:
        pop_ranks = pop.ranks
    mirror_pop = ann.Population(
        (len(pop_ranks),),
        neuron_model,
        mirror_pop_name,
    )
    for attr in pop.attributes:
        if attr in mirror_pop.attributes:
            value = getattr(pop, attr)
            try:
                setattr(mirror_pop, attr, value[pop_ranks])
            except TypeError:
                setattr(mirror_pop, attr, value)
    net.add(mirror_pop)
    logger.info(f"added {mirror_pop.name} with {len(mirror_pop)} cells")
    for proj in net.get_projections():
        if proj.post != pop:
            continue
        if proj.name.endswith("ext_proj"):
            continue
        mirror_proj = ann.Projection(
            proj.pre,
            mirror_pop,
            proj.target,
            proj.synapse_type,
            proj.name + "_mirror_" + mirror_pop.name,
        )
        # copy the scalar rise/decay times (weights and delays are rebuilt from
        # sparse_proj_weights below, since ANNarchy drops them before compilation)
        if hasattr(proj, "tau_r_ms"):
            mirror_proj.tau_r_ms = proj.tau_r_ms
            mirror_proj.tau_d_ms = proj.tau_d_ms
        mirror_proj.connect_from_sparse(
            weights=sparse_proj_weights[proj.name][:, pop_ranks],
            delays=delays_ms.get(proj.name, 0),
        )
        net.add(mirror_proj)
    return mirror_pop
