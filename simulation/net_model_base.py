"""Base network model: MLIs and PCs with synaptic and gap junction connections."""

import net_model
import utils

import ANNarchy as ann
import numpy as np
import scipy
import tomlkit

import itertools
import logging

logger = logging.getLogger(__name__)


def add_pops(
    net: ann.Network,
    rng: np.random.Generator = None,
    **kwargs,
):
    ML_vol_um3 = kwargs["ML_x_um"] * kwargs["ML_y_um"] * kwargs["ML_z_um"]
    for pop_name in ["MLI1", "MLI2"]:
        pop = ann.Population(
            int(ML_vol_um3 * kwargs[f"{pop_name}_density_per_mm3"] / 1e9),
            net_model.MLI_neuron,
            pop_name,
        )
        net.add(pop)
    PC_px_um, PC_pz_um = net_model.make_staggered_grid(
        kwargs["ML_x_um"],
        kwargs["ML_z_um"],
        kwargs["PC_spacing_um"],
        kwargs["PC_stagger_factor"],
    )
    pop = ann.Population(len(PC_px_um), net_model.PC_neuron, "PC")
    pop.px_um = PC_px_um
    pop.pz_um = PC_pz_um
    net.add(pop)

    pops = {pop.name: pop for pop in net.populations}

    MLI1 = pops["MLI1"]
    MLI2 = pops["MLI2"]
    ML_bounds_um = (kwargs["ML_x_um"], kwargs["ML_y_um"], kwargs["ML_z_um"])
    MLI1_pos_um = net_model.draw_positions(
        len(MLI1),
        ML_bounds_um,
        kwargs["ML_spacing_um"],
        rng=rng,
        y_slope=kwargs["MLI1_density_y_slope"],
    )
    MLI2_pos_um = net_model.draw_positions(
        len(MLI2),
        ML_bounds_um,
        kwargs["ML_spacing_um"],
        rng=rng,
        y_slope=kwargs["MLI2_density_y_slope"],
        existing_pos=MLI1_pos_um,
    )
    MLI1.px_um, MLI1.py_um, MLI1.pz_um = MLI1_pos_um.T
    MLI2.px_um, MLI2.py_um, MLI2.pz_um = MLI2_pos_um.T

    for pop_name, pop_params in kwargs["pop"].items():
        for name, value in pop_params.items():
            setattr(pops[pop_name], name, value)

    MLI1 = pops["MLI1"]
    MLI1_biophys = kwargs["biophys"]["MLI1"]
    MLI1.Cm_pF = rng.uniform(*MLI1_biophys["Cm_pF_range"], MLI1.size)
    MLI1.tau_ms = MLI1.Cm_pF * (
        MLI1_biophys["Rm_GOhm_min"]
        + MLI1_biophys["Rm_GOhm_slope"] * MLI1.py_um / kwargs["ML_y_um"]
    )
    MLI1.target_rate_Hz = utils.draw_samples_between(
        rng.lognormal,
        MLI1_biophys["target_rate_Hz_bounds"],
        np.log1p(MLI1_biophys["target_rate_Hz_mean"]),
        np.log1p(MLI1_biophys["target_rate_Hz_sigma"]),
        len(MLI1),
    )
    net_model.set_vL(MLI1)
    MLI1.v_mV = rng.uniform(MLI1.vr_mV, MLI1.vT_mV, MLI1.size)

    MLI2 = pops["MLI2"]
    MLI2_biophys = kwargs["biophys"]["MLI2"]
    MLI2.Cm_pF = rng.uniform(*MLI2_biophys["Cm_pF_range"], MLI2.size)
    MLI2.tau_ms = MLI2.Cm_pF * rng.uniform(*MLI2_biophys["Rm_GOhm_range"], MLI2.size)
    MLI2.target_rate_Hz = utils.draw_samples_between(
        rng.lognormal,
        MLI2_biophys["target_rate_Hz_bounds"],
        np.log1p(MLI2_biophys["target_rate_Hz_mean"]),
        np.log1p(MLI2_biophys["target_rate_Hz_sigma"]),
        len(MLI2),
    )
    net_model.set_vL(MLI2)
    MLI2.v_mV = rng.uniform(MLI2.vr_mV, MLI2.vT_mV, MLI2.size)

    PC = pops["PC"]
    PC.v_mV = rng.uniform(PC.vr_mV, PC.vT_mV, PC.size)
    # TODO: these two literals should move to [biophys.PC] in net_model_base.toml, as the
    # MLI equivalents already have. The alternative v_d_mV draw is rng.uniform(-50, -48,
    # PC.size), which needs at least 100 ms of burn-in.
    PC.v_d_mV = -46
    PC.vL_mV = rng.uniform(600, 800, PC.size)


def add_projs(
    net: ann.Network,
    rng: np.random.Generator,
    **kwargs,
):

    pops = {pop.name: pop for pop in net.populations}
    proj_sparse_weights = {}

    proj = ann.Projection(
        pops["MLI1"], pops["MLI1"], "Igap_pA", net_model.electrical_syn, "MLI1_MLI1_gap"
    )
    post = proj.post
    pre = proj.pre
    overlap_um3 = net_model.volume_overlap_matrix(
        np.transpose([post.px_um, post.py_um, post.pz_um]),
        np.transpose([post.rx_um, post.ry_um, post.rz_um]),
        np.transpose([pre.px_um, pre.py_um, pre.pz_um]),
        np.transpose([pre.rx_um, pre.ry_um, pre.rz_um]),
        remove_autapses=True,
    )
    overlap_normed = overlap_um3 / overlap_um3.max()
    prob_bool_matrix = rng.random((len(post), len(pre))) < (
        kwargs["conn_prob"][proj.name] * overlap_normed
    )
    prob_triu = np.triu(prob_bool_matrix)
    prob_bool_matrix = prob_triu + prob_triu.T
    proj_weights_nS = kwargs["max_nS"][proj.name] * overlap_normed * prob_bool_matrix
    proj_sparse_weights_nS = scipy.sparse.lil_matrix(proj_weights_nS.T)
    proj.connect_from_sparse(
        weights=proj_sparse_weights_nS, delays=kwargs["delay_ms"].get(proj.name, 0)
    )
    net.add(proj)
    proj_sparse_weights[proj.name] = proj_sparse_weights_nS
    logger.info(
        f"{proj.name}: {proj_sparse_weights_nS.nnz} synapses, "
        f"mean weight={proj_weights_nS[proj_weights_nS > 0].mean():.4f} nS"
    )

    post = pops["PC"]
    pre = pops["MLI1"]
    overlap_um3 = net_model.volume_overlap_matrix(
        np.transpose([post.px_um, post.py_um, post.pz_um]),
        np.transpose([post.rx_um, post.ry_um, post.rz_um]),
        np.transpose([pre.px_um, pre.py_um, pre.pz_um]),
        np.transpose([pre.ax_um, pre.ay_um, pre.az_um]),
        # PC dendrites extend only up the ML:
        # NOTE: this may decrease the effective overlap vol for MLIs close to the PCL, but don't worry about it for now
        r_post_neg=np.transpose([post.rx_um, np.zeros_like(post.ry_um), post.rz_um]),
    )
    overlap_normed = overlap_um3 / overlap_um3.max()
    py_normed = pre.py_um / kwargs["ML_y_um"]
    for x in ["s", "d"]:
        proj = ann.Projection(
            pops["MLI1"],
            pops["PC"],
            f"GABA_{x}_nS",
            net_model.diff_exp_syn,
            f"MLI1_PC_{x}",
        )
        prob_bool_matrix = rng.random((len(post), len(pre))) < (
            kwargs["conn_prob"][proj.name] * overlap_normed
        )
        proj_weights_nS = (
            kwargs["max_nS"]["MLI1_PC"]
            * overlap_normed
            * prob_bool_matrix
            * (1 + (1 if x == "d" else -1) * py_normed)
            / 2
        )
        proj_sparse_weights_nS = scipy.sparse.lil_matrix(proj_weights_nS.T)
        proj.connect_from_sparse(
            weights=proj_sparse_weights_nS, delays=kwargs["delay_ms"].get(proj.name, 0)
        )
        net.add(proj)
        proj_sparse_weights[proj.name] = proj_sparse_weights_nS
        logger.info(
            f"{proj.name}: {proj_sparse_weights_nS.nnz} synapses, "
            f"mean weight={proj_weights_nS[proj_weights_nS > 0].mean():.4f} nS"
        )

    for pre_name, post_name in itertools.product(["MLI1", "MLI2"], repeat=2):
        post = pops[post_name]
        pre = pops[pre_name]
        proj = ann.Projection(
            pre, post, "GABA_nS", net_model.diff_exp_syn, f"{pre_name}_{post_name}"
        )
        overlap_um3 = net_model.volume_overlap_matrix(
            np.transpose([post.px_um, post.py_um, post.pz_um]),
            np.transpose([post.rx_um, post.ry_um, post.rz_um]),
            np.transpose([pre.px_um, pre.py_um, pre.pz_um]),
            np.transpose([pre.ax_um, pre.ay_um, pre.az_um]),
            remove_autapses=(post_name == pre_name),
        )
        overlap_normed = overlap_um3 / overlap_um3.max()
        prob_bool_matrix = rng.random((len(post), len(pre))) < (
            kwargs["conn_prob"][proj.name] * overlap_normed
        )
        proj_weights_nS = (
            kwargs["max_nS"][proj.name] * overlap_normed * prob_bool_matrix
        )
        proj_sparse_weights_nS = scipy.sparse.lil_matrix(proj_weights_nS.T)
        proj.connect_from_sparse(
            weights=proj_sparse_weights_nS,
            delays=kwargs["delay_ms"].get(proj.name, 0),
        )
        net.add(proj)
        proj_sparse_weights[proj.name] = proj_sparse_weights_nS
        logger.info(
            f"{proj.name}: {proj_sparse_weights_nS.nnz} synapses, "
            f"mean weight={proj_weights_nS[proj_weights_nS > 0].mean():.4f} nS"
        )

    for proj in net.projections:
        if proj.name.startswith("MLI") and "gap" not in proj.name:
            for name, value in kwargs["syn"].items():
                setattr(proj, name, value)

    return proj_sparse_weights


def build_net(net_params=None, **kwargs):
    net_params, net, rng = net_model.init_net(
        ["net_model_base.toml"], kwargs, net_params
    )
    add_pops(net, rng, **net_params)
    base_sparse_weights = add_projs(net, rng, **net_params)
    return dict(
        net_params=net_params,
        net=net,
        rng=rng,
        base_sparse_weights=base_sparse_weights,
    )
