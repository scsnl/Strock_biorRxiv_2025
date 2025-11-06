import os
import itertools
import pathlib

from collections import defaultdict

import toml
import numpy as np

from model.hierarchical_model import build_hierarchical_model_with_readout
from oddball import (
    build_target_vs_distractor_stimulus,
    build_oddball_stimulus,
    build_equiprobable_stimuli_and_target,
)
from paramsearch import extract_base_name, param_grid

from pprint import pprint


def save_layers(layers, data_path):
    for node_name, node in layers.items():
        if node_name == "readout":
            np.savez(
                pathlib.Path(data_path) / "model" / "readout.npz",
                wout=node.Wout,
                name=node.name,
            )
        elif "headless" in node_name:  # headless res are copies of res
            continue
        elif "res" in node_name:
            layer = node_name.split("/")[0]
            np.savez(
                pathlib.Path(data_path) / "model" / f"layer-{layer}.npz",
                win=node.win,
                w=node.w,
                name=node.name,
                n_e=node.n_e,
            )


def oddball_exp(
    global_params,
    model_params,
    stimulus_params,
    name,
    data_path,
    save_all=False,
    save_train=False,
    redo=False,
):
    path = data_path / "activity" / f"{name}.npz"

    if path.is_file() and not redo:
        return

    n_layers = model_params["n_layers"]

    ks = list(
        itertools.product(["res", "inp"], [f"layer-{i}" for i in range(n_layers)])
    )

    np.random.seed(global_params["seed"])

    if global_params["n_in"] == 2:
        trial, stim, targets = build_oddball_stimulus(
            global_params, stimulus_params, return_targets=True
        )
        targets = 2 * targets - 1
        train_trial, train_stim, train_targets = build_oddball_stimulus(
            global_params, stimulus_params, return_targets=True
        )
        train_targets = 2 * train_targets - 1
    elif global_params["n_in"] == 3:
        trial, stim, targets = build_target_vs_distractor_stimulus(
            global_params, stimulus_params
        )
        targets = 2 * targets - 1
        train_trial, train_stim, train_targets = build_target_vs_distractor_stimulus(
            global_params, stimulus_params
        )
        train_targets = 2 * train_targets - 1
    elif global_params["n_in"] > 3:
        trial, stim, targets = build_equiprobable_stimuli_and_target(
            global_params, stimulus_params
        )
        targets = 2 * targets - 1
        train_trial, train_stim, train_targets = build_equiprobable_stimuli_and_target(
            global_params, stimulus_params
        )
        train_targets = 2 * train_targets - 1

    else:
        raise NotImplementedError(f"Invalid n_in ({global_params['n_in']}).")

    d = defaultdict(list)
    d_train = defaultdict(list)
    for i in range(global_params["n_model"]):
        _name = f"{name}_{i:d}"
        complete_model, headless_model, layers = build_hierarchical_model_with_readout(
            global_params, model_params, _name
        )

        # --- Headless run --- (with forced teachers)
        if save_train:
            train_states = headless_model.run(
                X={
                    f"stim_{_name}": train_stim,
                    f"fbstim_{_name}": train_targets,
                },
                return_states=[f"{k[0]}_{_name}/{k[1]}" for k in ks] + [f"fb_{_name}"],
            )

            train_states = {
                **{"/".join(k): train_states[f"{k[0]}_{_name}/{k[1]}"] for k in ks},
                **{"fb": train_states[f"fb_{_name}"]},
            }

            for k in ks:
                key = "/".join(k)
                d_train[key].append(train_states[key])
            d_train["fb"].append(train_states["fb"])

        # --- Readout training ---
        if model_params["readout"] == "ridge":
            complete_model.fit(train_stim, train_targets)
        elif model_params["readout"] == "rls":
            complete_model.train(
                train_stim,
                train_targets,
                force_teachers=model_params.get("force_teachers", True),
            )

        save_layers(layers, data_path)

        _d = complete_model.run(
            stim,
            return_states=[f"{k[0]}_{_name}/{k[1]}" for k in ks]
            + [f"readout_{_name}", f"readout_relu_{_name}", f"fb_{_name}"],
        )

        _d = {
            **{"/".join(k): _d[f"{k[0]}_{_name}/{k[1]}"] for k in ks},
            **{
                "readout": _d[f"readout_{_name}"],
                "readout_relu": _d[f"readout_relu_{_name}"],
                "fb": _d[f"fb_{_name}"],
            },
        }

        for k in ks:
            key = "/".join(k)
            d[key].append(_d[key])
        d["readout"].append(_d["readout"])
        d["readout_relu"].append(_d["readout_relu"])
        d["fb"].append(_d["fb"])

    # d = node/layer-i: (time, units, n_model)
    d = {k: np.stack(v, axis=-1) for k, v in d.items()}

    if save_train:
        d_train = {k: np.stack(v, axis=-1) for k, v in d_train.items()}
        np.savez(
            str(data_path / "activity" / f"train_{name}.npz"),
            **d_train,
            trial=train_trial,
            stim=train_stim,
            targets=train_targets,
        )

    # --- Compute mean trial activity ---
    trial_duration = int(stimulus_params["trial_duration"] / global_params["dt"])
    stimulus_duration = int(stimulus_params["stimulus_duration"] / global_params["dt"])

    idx_trial = np.arange(
        stimulus_params["n_trial"] * (2 * trial_duration - stimulus_duration)
    ).reshape(stimulus_params["n_trial"], -1)

    idx_trial -= np.cumsum(
        (trial_duration - stimulus_duration) * np.ones(idx_trial.shape, dtype=np.int64),
        axis=0,
    )
    idx_trial += trial_duration

    t_trial = (
        np.arange(-trial_duration + stimulus_duration, trial_duration)
        * global_params["dt"]
    )

    idx_a = idx_trial[trial == 0]  # standard (if any)
    idx_b = idx_trial[trial == 1]  # target
    idx_c = idx_trial[trial == 2]  # distractor (if any)
    idx_n = idx_trial[trial != 1]  # any non-target signal

    # --- Epoching ------------------------
    means = {}
    means["t_trial"] = t_trial
    for i in range(n_layers):
        r = d[f"res/layer-{i}"]["r"]

        # axis = (0,) + tuple(range(2, 1 + len(d[f"res_e/layer-{i}"]["r"].shape)))
        # r[(idx_a,)] = (n_trials, t_trial, units, n_models)
        axis = (0, 2)

        mean_a = np.mean(r[(idx_a,)], axis=axis)
        mean_b = np.mean(r[(idx_b,)], axis=axis)
        mean_c = np.mean(r[(idx_c,)], axis=axis)
        mean_n = np.mean(r[(idx_n,)], axis=axis)

        means[f"mean_a/layer-{i}"] = mean_a
        means[f"mean_b/layer-{i}"] = mean_b
        means[f"mean_c/layer-{i}"] = mean_c
        means[f"mean_n/layer-{i}"] = mean_n

        diff_t = mean_b - mean_a
        diff_d = mean_c - mean_a
        diff_n = mean_b - mean_n

        t_peak = np.argmax(np.abs(diff_t), axis=0)
        peak = diff_t[t_peak]

        # target
        means[f"peak_t/layer-{i}"] = peak
        means[f"t_peak_t/layer-{i}"] = t_peak

        t_peak = np.argmax(np.abs(diff_d), axis=0)
        peak = diff_d[t_peak]

        # distractor
        means[f"peak_d/layer-{i}"] = peak
        means[f"t_peak_d/layer-{i}"] = t_peak

        # multiple stimuli
        t_peak = np.argmax(np.abs(diff_n), axis=0)
        peak = diff_n[t_peak]

        means[f"peak_n/layer-{i}"] = peak
        means[f"t_peak_n/layer-{i}"] = t_peak

    if save_all:
        means.update(d)

    np.savez(str(path), **means, trial=trial, stim=stim, targets=targets)


def main(args):
    # Base parameters

    def sigmoid(x):
        return (1 + np.tanh(x)) / 2

    def relu(x):
        return np.maximum(x, 0.0)

    activations = {
        "sigmoid": sigmoid,
        "relu": relu,
    }

    base_params = {
        "global_params": {
            "seed": args.seed,
            "dt": 1e-2,  # 1e-3, # in s
            "n_model": args.n_model,
            "n_in": args.n_in,
            "n_out": 2,
        },
        "model_params": {
            "mechanism": ["input_stfd"],
            "readout": args.readout,
            "alpha": args.alpha,
            "force_teachers": args.force_teachers,
            "n_layers": 2,
            "n": 100,
            "tau_ri": 1e-1,  # 1e-2, # in s
            "tau_re": 1e-1,  # 1e-2, # in s
            "tau_suin": 1e-1,  # in s
            "tau_sxin": 20,  # in s
            "tau_sue": 1e-1,  # in s
            "tau_sxe": 20,  # in s
            "tau_sui": 1e-1,  # in s
            "tau_sxi": 20,  # in s
            "Uin": 1,
            "Ue": 1,
            "Ui": 1,
            "w_dist": args.w_dist,
            "w_p_conn": args.w_p_conn,
            "w_range": tuple(args.w_range),
            "wlayer_i_range": (0.0, 1.0),
            "wlayer_e_range": (0.0, 1.0),
            "win_i_range": (0.0, 1.0),
            "win_e_range": (0.0, 1.0),
            "wfb_i_range": (0.0, 0.0),
            "wfb_e_range": (0.0, 1.0),
            "sr": args.sr,
            "fe": activations[args.activation],
            "fi": activations[args.activation],
            "ratio_n": 4,
            "ratio_g": args.ratio_g,
            "ratio_g_vary": args.eivary[0],
            "conn_patterns": args.conn_patterns,
            "p_conn_layer": args.p_conn_layer,
            "p_conn_in": args.p_conn_in,
            "p_conn_fb": args.p_conn_fb,
            "g_in": args.g_in,
            "g_layer": args.g_layer,
            "g_fb": args.g_fb,
            "gain_policy": args.gain_policy,
        },
        "stimulus_params": {
            "sampling": args.sampling[0],
            "p": args.p[0],
            "p_dist": args.p_dist,
            "delay": args.delay[0],
            "rep": args.rep[0],
            "n_trial": 100,
            "trial_duration": args.isi,  # in s
            "stimulus_duration": args.stim_d,  # in s
            "stimulus_lvl": args.stim_lvl[0],
            "target_dilation": args.target_dilation,
        },
    }

    n_layers = base_params["model_params"]["n_layers"]

    if len(args.rtype) > 0 and args.name is None:
        exp_name = f"target-fb-{n_layers}-layers-vary-" + "_".join(args.rtype)
    elif args.name is None:
        exp_name = (
            f"target-fb-{base_params['global_params']['n_in']}in-{n_layers}-layers"
        )
    else:
        exp_name = args.name

    # Search spaces
    g_in = np.concatenate([np.linspace(0.1, 1, 10), [1.25, 1.5, 2.0, 3.0, 4.0]])
    p_conn = np.concatenate([np.linspace(0.1, 1.0, 10)])
    p = np.linspace(0.8, 0.9, 3)

    model_variants = dict(
        g_in=g_in,
        p_conn=p_conn,
        p=p,
    )

    if len(args.rtype) > 0:
        searched_params = {}
        for rtype in args.rtype:
            if rtype not in model_variants:
                raise NotImplementedError()
            else:
                searched_params[rtype] = model_variants[rtype]
        grid = param_grid(searched_params, base_params)
    else:
        grid = ((base_params, {}) for _ in range(1))

    tracked_vars = [v.split("-") for v in args.track]
    tracked_vars = [(n, None) if f == "None" else (n, f) for n, f in tracked_vars]

    tracking_template = {
        "global_params": [("seed", "d"), ("n_in", "d")],
        "stimulus_params": [
            ("rep", None),
            ("sampling", None),
            ("delay", "d"),
            ("p", ".2f"),
        ],
        "model_params": [
            ("n", "d"),
            ("ratio_g", ".3f"),
            ("readout", None),
            ("g_layer", ".3f"),
            ("g_in", ".3f"),
            ("g_fb", ".3f"),
            ("alpha", ".1e"),
        ],
    }

    for name, form in tracked_vars:
        for title, values in base_params.items():
            if name in values:
                tracking_template[title].append((name, form))

    for params, searched_params in grid:
        base_name = extract_base_name(
            params,
            tracking_template,
        )
        base_name = f"{n_layers}_layers_{base_name}"
        print(base_name)
        # Directories
        data_path = (
            pathlib.Path(os.environ.get("DATA_PATH", "./data")) / exp_name / base_name
        )

        (data_path / "activity").mkdir(parents=True, exist_ok=True)
        (data_path / "model").mkdir(parents=True, exist_ok=True)

        with (data_path / "base_params.toml").open("w+") as fp:
            toml.dump(params, fp)

        name = "_".join([f"{_k}_{_v:.3f}" for _k, _v in searched_params.items()])

        oddball_exp(
            **params,
            name=f"{base_name}_{name}",
            data_path=data_path,
            save_all=args.save_all,
            redo=args.redo,
            save_train=args.save_train,
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Adaptation when receiving 2 stimulus A or B"
    )
    parser.add_argument(
        "--sr",
        metavar="S",
        type=float,
        default=1.0,
        help="baseline spectral radius",
    )
    parser.add_argument(
        "--activation",
        type=str,
        choices=["sigmoid", "relu"],
        default="sigmoid",
        help="Activation function",
    )
    parser.add_argument(
        "--eivary",
        metavar="E/I",
        type=str,
        nargs=1,
        choices=["i", "e"],
        default=["i"],
        help="define if E/I ratio varies excitation or inhibition",
    )
    parser.add_argument(
        "--p",
        metavar="P",
        type=float,
        nargs=1,
        default=[0.8],
        help="if p between 0 and 1, corresponds to probability of A, if p>1 then p corresponds to the number of consecutive stimuli before a switch",
    )
    parser.add_argument(
        "--p_dist", type=float, default=0.2, help="P(C), the distractor"
    )
    parser.add_argument(
        "--rtype",
        metavar="T",
        nargs="*",
        default=[],
        help="which ratio is varied",
    )
    parser.add_argument("--ratio_g", type=float, default=1.0, help="E/I ratio")
    parser.add_argument(
        "--ratio_g_inputs",
        type=bool,
        help="If set, will take input connections weights into account we adjusting E/I ratio.",
    )
    parser.add_argument(
        "--sampling",
        metavar="S",
        type=str,
        nargs=1,
        default=["random"],
        help="which sampling is used for stimuli",
    )
    parser.add_argument(
        "--rep",
        metavar="R",
        type=str,
        nargs=1,
        default=["oneforeach"],
        help="which representation of stimuli is used",
    )
    parser.add_argument(
        "--stim_lvl",
        metavar="R",
        type=eval,
        nargs=1,
        default=[[0.7, 0.3]],
        help="stimulus lvl used",
    )
    parser.add_argument("--n_in", type=int, default=2, help="stimulus lvl used")
    parser.add_argument(
        "--delay",
        metavar="D",
        type=int,
        nargs=1,
        default=[0],
        help="which delay is used to sample",
    )
    parser.add_argument(
        "--isi",
        metavar="S",
        type=float,
        default=2.0,
        help="inter stimulus interval (in s), i.e. delay between onset",
    )
    parser.add_argument(
        "--stim_d",
        metavar="S",
        type=float,
        default=0.2,
        help="stimulus duration (in s)",
    )
    parser.add_argument(
        "--n_layers",
        type=int,
        default=2,
        help="Number of layers in hierarchical model.",
    )
    parser.add_argument(
        "--readout", type=str, default="ridge", choices=["ridge", "rls"]
    )
    parser.add_argument(
        "--g_layer",
        type=float,
        default=1.0,
        help="Gain applied to connections between layers.",
    )
    parser.add_argument("--g_in", type=float, default=1.0, help="Input gain")
    parser.add_argument("--g_fb", type=float, default=1.0, help="Feedback gain")
    parser.add_argument(
        "--gain_policy",
        type=str,
        default="adjust_sr",
        choices=["adjust_sr", "adjust_gain"],
        help="How input matrix gain is adjusted, either by rescaling the "
        "spectral radius (if matrix is square only) or by multipliying "
        "weights by a scalar.",
    )
    parser.add_argument(
        "--conn_patterns",
        nargs="+",
        default=["e->e"],
        help="Connectivity pattern between layers.",
    )
    parser.add_argument(
        "--p_conn_layer",
        type=float,
        default=1.0,
        help="Layer to layer connection probability.",
    )
    parser.add_argument(
        "--p_conn_in",
        type=float,
        default=1.0,
        help="Input to first layer connection probability.",
    )
    parser.add_argument(
        "--p_conn_fb",
        type=float,
        default=1.0,
        help="Feedback to last layer connection probability.",
    )
    parser.add_argument(
        "--w_p_conn", type=float, default=1.0, help="Recurrent connection probability."
    )
    parser.add_argument(
        "--w_dist",
        type=str,
        default="uniform",
        help="Distribution of recurrent weights.",
    )
    parser.add_argument(
        "--w_range",
        type=float,
        nargs="*",
        default=[0.0, 1.0],
        help="Recurrent weights distribution parameters.",
    )
    parser.add_argument(
        "--target_dilation", type=float, default=1.0, help="Target time dilation."
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=1e-8,
        help="Regularization parameter for readout.",
    )
    parser.add_argument(
        "--force_teachers", action="store_true", help="Force teacher (for 'rls' only)"
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--n_model",
        type=int,
        default=5,
        help="Number of different model instances to run.",
    )
    parser.add_argument(
        "--save_all",
        action="store_true",
        help="If set, save all activities from all instances. "
        "If unset, save only mean activity at stimulus onset.",
    )
    parser.add_argument(
        "--save_train",
        action="store_true",
        help="If set, compute and save activity elicited by training data (with teacher forcing).",
    )
    parser.add_argument("--name", type=str, help="Experiment id.")
    parser.add_argument(
        "--redo",
        action="store_true",
        help="If set, redo experiment even if data was already collected.",
    )
    parser.add_argument(
        "--track",
        type=str,
        nargs="*",
        default=[],
        # default=["g_in-.2f", "g_fb-.2f"],
        help="Variables to track when naming trials.",
    )

    args = parser.parse_args()
    if args.rep[0] == "oneforall":
        args.n_in = 1
    elif args.rep[0] == "oneforeach":
        # args.n_in = [2]
        args.stim_lvl = [[1] * args.n_in]
    main(args)
