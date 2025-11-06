import copy

import numpy as np
import scipy.linalg

from .model import STFDReservoir, AdaptationReservoir, ExtractNamed, STFDInput, RaceModel
#from .reservoirpy_broken.nodes import Input, Ridge, RLS, ReLU
from reservoirpy.nodes import Input, Ridge, RLS, ReLU

def adjust_connection_probability(*ws, p_conn):
    for w in ws:
        mask = np.random.rand(*w.shape) > p_conn
        w[mask] = 0.0
    return ws


def create_win(n_in, n_e, prev_n_e, model_params, sparsify=False, adjust_input_gain=False, mode="in"):
    n_i = model_params["n"] - n_e
    if not f"w{mode}_e_range" in model_params.keys():
        model_params[f"w{mode}_e_range"] = model_params[f"w{mode}_range"]
    if not f"w{mode}_i_range" in model_params.keys():
        model_params[f"w{mode}_i_range"] = model_params[f"w{mode}_range"]

    wini = np.random.uniform(*model_params[f"w{mode}_i_range"], size=(n_in, n_i))
    wine = np.random.uniform(*model_params[f"w{mode}_e_range"], size=(n_in, n_e))

    win = np.hstack([wine, wini])

    if prev_n_e is None:
        prev_n_e = n_in

    # All connection patterns between layers.
    # e: excitatory units
    # i: inhibitory units
    # Format: receiver_sender
    wini_i = win[prev_n_e:, n_e:]  # i -> i
    wini_e = win[:prev_n_e, n_e:]  # e -> i
    wine_i = win[prev_n_e:, :n_e]  # i -> e
    wine_e = win[:prev_n_e, :n_e]  # e -> e

    # Keep i -> e,i connections negative.
    wine_i[...] = -wine_i
    wini_i[...] = -wini_i

    # Silence unauthorized connections between layers.
    all_conn_patterns = {
        "e->i": wine_i,
        "i->e": wini_e,
        "e->e": wine_e,
        "i->i": wini_i,
    }

    authorized_conns = list(all_conn_patterns.values())
    if mode == "in" or mode == "layer":
        authorized_patterns = model_params.get("conn_patterns", ["e->e"])
        authorized_conns = [
            v for k, v in all_conn_patterns.items() if k in authorized_patterns
        ]
        unauthorized_conns = [
            v for k, v in all_conn_patterns.items() if k not in authorized_patterns
        ]
        for c in unauthorized_conns:
            c[...] = 0.0

    # Control connection density between layers.
    if sparsify:
        p_conn = model_params.get(f"p_conn_{mode}", 1.0)

        authorized_conns = adjust_connection_probability(
            *authorized_conns, p_conn=p_conn
        )

    # Adjust gain
    if adjust_input_gain:
        g_in = model_params.get(f"g_{mode}", 1.0)
        gain_policiy = model_params.get("gain_policy", "adjust_sr")

        if win.shape[0] == win.shape[1] and gain_policiy == "adjust_sr":
            rho = max(abs(scipy.linalg.eigvals(win)))
            win *= g_in / rho
        elif gain_policiy == "adjust_gain":
            win *= g_in
        else:
            raise ValueError("Can't adjust spectral radius of input matrix: "
                             f"matrix is not square! (shape: {win.shape})")

    return win


def create_w(n_e, n_i, wini_e, wine_e, wfbi_e, wfbe_e, model_params):

    dist = model_params["w_dist"]
    w_range = model_params["w_range"]
    rvs = getattr(np.random, dist)

    w = rvs(*w_range, size=(n_e + n_i, n_e + n_i))

    wee = w[:n_e, :n_e]
    wie = w[n_e:, :n_e]
    wei = w[:n_e, n_e:]
    wii = w[n_e:, n_e:]

    # Set I connection weights.
    wie[...] = -wie
    wii[...] = -wii

    w_p_conn = model_params.get("w_p_conn", 1.0)
    if w_p_conn < 1.0:
        w, = adjust_connection_probability(w, p_conn=w_p_conn)

    # Rescale spectral radius.
    rho = np.max(np.abs(np.linalg.eig(w)[0]))
    w[...] = model_params["sr"] * w / rho

    # Change E/I synaptic strength ratio
    if not "ratio_g_e" in model_params.keys():
        model_params["ratio_g_e"] = model_params["ratio_g"]
    if not "ratio_g_i" in model_params.keys():
        model_params["ratio_g_i"] = model_params["ratio_g"]

    
    if model_params["ratio_g_vary"] == "e":
        if model_params["ratio_g_e"] < np.inf and model_params["ratio_g_i"] < np.inf:
            if model_params.get("ratio_g_inputs", False):
                e_e_in_weights = 0.0 if wine_e is None else np.sum(wine_e, axis=0, keepdims=True)
                e_i_in_weights = 0.0 if wini_e is None else np.sum(wini_e, axis=0, keepdims=True)

                e_e_fb_weights = 0.0 if wfbe_e is None else np.sum(wfbe_e, axis=0, keepdims=True)
                e_i_fb_weights = 0.0 if wfbi_e is None else np.sum(wfbi_e, axis=0, keepdims=True)
            else:
                e_e_in_weights = 0.0
                e_i_in_weights = 0.0

                e_i_fb_weights = 0.0
                e_e_fb_weights = 0.0

            wee[...] = (
                wee
                * model_params["ratio_g_e"]
                * np.sum(np.abs(wie), axis=0, keepdims=True)
                / (
                    np.sum(wee, axis=0, keepdims=True) + e_e_in_weights + e_e_fb_weights
                )  # + sum e-e input
            )
            wei[...] = (
                wei
                * model_params["ratio_g_i"]
                * np.sum(np.abs(wii), axis=0, keepdims=True)
                / (
                    np.sum(wei, axis=0, keepdims=True) + e_i_in_weights + e_i_fb_weights
                )  # + sum e-i input -> 0.0
            )
        else:
            raise NameError(
                f"while varying synaptic strength from excitation, "
                f"E/I ratio has to be < inf"
            )
    elif model_params["ratio_g_vary"] == "i":
        if model_params["ratio_g_e"] > 0 and model_params["ratio_g_i"] > 0:
            if model_params.get("ratio_g_inputs", False):
                e_e_in_weights = np.sum(wine_e, axis=0, keepdims=True)
                e_i_in_weights = np.sum(wini_e, axis=0, keepdims=True)

                e_e_fb_weights = np.sum(wfbe_e, axis=0, keepdims=True)
                e_i_fb_weights = np.sum(wfbi_e, axis=0, keepdims=True)
            else:
                e_e_in_weights = 0.0
                e_i_in_weights = 0.0

                e_i_fb_weights = 0.0
                e_e_fb_weights = 0.0

            wie[...] = (
                wie
                * (
                    np.sum(wee, axis=0, keepdims=True) + e_e_in_weights + e_e_fb_weights
                )  # + sum e-e input
                / model_params["ratio_g_e"]
                / np.sum(np.abs(wie), axis=0, keepdims=True)
            )
            wii[...] = (
                wii
                * (
                    np.sum(wei, axis=0, keepdims=True) + e_i_in_weights + e_i_fb_weights
                )  # + sum e-i input -> 0.0
                / model_params["ratio_g_i"]
                / np.sum(np.abs(wii), axis=0, keepdims=True)
            )
        else:
            raise NameError(
                f"while varying synaptic strength from inhibition, "
                f"E/I ratio has to be > 0"
            )
    else:
        raise NameError(
            f"ratio_g_vary has to be 'e' for excitation or 'i' for inhibition"
        )

    return w


def build_stfd_layer(
    n_in,
    global_params,
    model_params,
    name=None,
    prev_n_e=None,
    sparsify=False,
    adjust_input_gain=False,
    mode="in"
):
    """Build:

            / E - Extracted
    input -   |
            \ I - Extracted

    Note: input and output vectors must insert E and I activities in alphabetical
    order (E before I):
    input = [E, I]

    Parameters
    ----------
        n_in : int
            Number of input neurons
        global_params : dict
        model_params : dict
        prev_n_e : int
            Number of previous excitatory  (in previous layer)
        use_input : bool
            If True, apply STFD on input-to-layer or layer-to-layer connections.
        sparsify : bool
            If True, remove some connections between layers given
            the `[e|i]_[senders|receivers]_props` model params.
    """
    n_i = int(np.floor(model_params["n"] / (1 + model_params["ratio_n"])))
    n_e = model_params["n"] - n_i

    if "n_out" in global_params.keys():
        n_out = global_params["n_out"]
    else:
        n_out = 0

    # Win
    win = create_win(
        n_in=n_in,
        n_e=n_e,
        model_params=model_params,
        prev_n_e=prev_n_e,
        sparsify=sparsify,
        adjust_input_gain=adjust_input_gain,
        mode=mode
    )

    # All connection patterns between layers.
    # e: excitatory units
    # i: inhibitory units
    # Format: receiver_sender
    wini_e = win[:prev_n_e, n_e:]  # e -> i
    wine_e = win[:prev_n_e, :n_e]  # e -> e

    wine = win[:, :n_e]
    wini = win[:, n_e:]

    # W
    w = create_w(n_e=n_e, n_i=n_i, wini_e=wini_e, wine_e=wine_e, wfbe_e=None, wfbi_e=None, model_params=model_params)
    wee = w[:n_e, :n_e]
    wie = w[n_e:, :n_e]
    wei = w[:n_e, n_e:]
    wii = w[n_e:, n_e:]

    # ----------------------------------------------------------------------------
    # Define layer model
    if not "wfb_e_range" in model_params.keys():
        wfb_e = wie
    else:
        wfb_e = np.concatenate(
            [wie, np.random.uniform(*model_params["wfb_e_range"], size=(n_out, n_e))]
        )

    if not "wfb_i_range" in model_params.keys():
        wfb_i = wei
    else:
        wfb_i = np.concatenate(
            [wei, np.random.uniform(*model_params["wfb_i_range"], size=(n_out, n_i))]
        )

    if "input_stfd" in model_params["mechanism"]:
        p_in = {
            **{"n": n_in, "dt": global_params["dt"]},
            **{k: model_params[f"{k}in"] for k in ["tau_su", "tau_sx", "U"]},
        }
        inp = STFDInput(**p_in, name=f"inp_{name}", stfd=True) >> ExtractNamed("r")
    else:
        p_in = {
            **{"n": n_in, "dt": global_params["dt"]},
            **{k: np.nan for k in ["tau_su", "tau_sx", "U"]},
        }
        inp = STFDInput(**p_in, name=f"inp_{name}", stfd=False) >> ExtractNamed("r")

    if "rec_adaptation" in model_params["mechanism"]:
        p_e = {
            **{
                "n": n_e,
                "dt": global_params["dt"],
                "tau_r": model_params["tau_re"],
                "w": wee,
                "wfb": wfb_e,
                "win": wine,
            },
            **{k: model_params[f"{k}e"] for k in ["tau_x", "a", "f"]},
        }
        p_i = {
            **{
                "n": n_i,
                "dt": global_params["dt"],
                "tau_r": model_params["tau_ri"],
                "w": wii,
                "wfb": wfb_i,
                "win": wini,
            },
            **{k: model_params[f"{k}i"] for k in ["tau_x", "a", "f"]},
        }
        r_e = AdaptationReservoir(**p_e, name=f"res_e_{name}")
        r_i = AdaptationReservoir(**p_i, name=f"res_i_{name}")
    else:
        p_e = {
            **{
                "n": n_e,
                "dt": global_params["dt"],
                "tau_r": model_params["tau_re"],
                "w": wee,
                "wfb": wfb_e,
                "win": wine,
            },
            **{k: model_params[f"{k}e"] for k in ["tau_su", "tau_sx", "U", "f"]},
        }
        p_i = {
            **{
                "n": n_i,
                "dt": global_params["dt"],
                "tau_r": model_params["tau_ri"],
                "w": wii,
                "wfb": wfb_i,
                "win": wini,
            },
            **{k: model_params[f"{k}i"] for k in ["tau_su", "tau_sx", "U", "f"]},
        }
        r_e = STFDReservoir(
            **p_e, name=f"res_e_{name}", stfd="rec_stfd" in model_params["mechanism"]
        )
        r_i = STFDReservoir(
            **p_i, name=f"res_i_{name}", stfd="rec_stfd" in model_params["mechanism"]
        )

    only_r_i = r_i >> ExtractNamed("r", name=f"I_res_i_{name}")
    only_r_e = r_e >> ExtractNamed("r", name=f"E_res_e_{name}")

    r_e <<= only_r_i
    r_i <<= only_r_e

    model = inp >> [only_r_e, only_r_i]

    model.name = name
    model.w = w
    model.win = win
    model.n_e = n_e

    return model, n_e


def build_hierarchical_model(global_params, model_params, name):
    chain = Input()
    layers = []
    n_in = global_params["n_in"]
    n_layers = model_params["n_layers"]
    prev_n_e = None
    input_stfd = "input_stfd" in model_params["mechanism"]
    for i in range(n_layers):
        _name = f"{name}/layer-{i}"

        layer, prev_n_e = build_stfd_layer(
            n_in,
            global_params,
            model_params,
            _name,
            prev_n_e=prev_n_e,
            sparsify=i > 0,
            adjust_input_gain=i > 0,
            mode= "in" if i == 0 else "layer"
        )

        chain = chain >> layer

        layers.append(layer)

        n_in = model_params["n"]
        if i == 0 and input_stfd:
            model_params["mechanism"].remove("input_stfd")
    if input_stfd:
        model_params["mechanism"].append("input_stfd")
    return chain, layers



def build_stfd_layer2(
    n_in,
    global_params,
    model_params,
    name=None,
    prev_n_e=None,
    sparsify=False,
    adjust_input_gain=False,
    get_feedback=None,
    mode='in'
):
    """Build:

            / E - Extracted
    input -   |
            \ I - Extracted

    Note: input and output vectors must insert E and I activities in alphabetical
    order (E before I):
    input = [E, I]

    Parameters
    ----------
        n_in : int
            Number of input neurons
        global_params : dict
        model_params : dict
        prev_n_e : int
            Number of previous excitatory  (in previous layer)
        use_input : bool
            If True, apply STFD on input-to-layer or layer-to-layer connections.
        sparsify : bool
            If True, remove some connections between layers given
            the `[e|i]_[senders|receivers]_props` model params.
    """
    n_i = int(np.floor(model_params["n"] / (1 + model_params["ratio_n"])))
    n_e = model_params["n"] - n_i

    if "n_out" in global_params.keys():
        n_out = global_params["n_out"]
    else:
        n_out = 0

    # Win
    win = create_win(
        mode=mode,
        n_in=n_in,
        n_e=n_e,
        model_params=model_params,
        prev_n_e=prev_n_e,
        sparsify=sparsify,
        adjust_input_gain=adjust_input_gain
    )

    # All connection patterns between layers.
    # e: excitatory units
    # i: inhibitory units
    # Format: receiver_sender
    wini_e = win[:prev_n_e, n_e:]  # e -> i
    wine_e = win[:prev_n_e, :n_e]  # e -> e

    wine = win[:, :n_e]
    wini = win[:, n_e:]

    if get_feedback is not None:
        wfb = create_win(
            mode="fb",
            model_params=model_params,
            n_e=n_e,
            n_in=n_out,
            prev_n_e=n_out,
            sparsify=True,
            adjust_input_gain=True,
        )
        wfbi_e = wfb[:n_out, n_e:]  # e -> i
        wfbe_e = wfb[:n_out, :n_e]  # e -> e
    else:
        wfb = np.zeros((model_params["n"], model_params["n"]))
        wfbi_e = wfb[:n_out, n_e:]  # e -> i
        wfbe_e = wfb[:n_out, :n_e]  # e -> e

    # W
    w = create_w(n_e=n_e, n_i=n_i, wini_e=wini_e, wine_e=wine_e, wfbi_e=wfbi_e, wfbe_e=wfbe_e, model_params=model_params)
    wee = w[:n_e, :n_e]
    wie = w[n_e:, :n_e]
    wei = w[:n_e, n_e:]
    wii = w[n_e:, n_e:]

    # -----------------------------------------------------------------------------
    # Layer init
    if "input_stfd" in model_params["mechanism"]:
        p_in = {
            **{"n": n_in, "dt": global_params["dt"]},
            **{k: model_params[f"{k}in"] for k in ["tau_su", "tau_sx", "U"]},
        }
        inp = STFDInput(**p_in, name=f"inp_{name}", stfd=True) >> ExtractNamed("r")
    else:
        p_in = {
            **{"n": n_in, "dt": global_params["dt"]},
            **{k: np.nan for k in ["tau_su", "tau_sx", "U"]},
        }
        inp = STFDInput(**p_in, name=f"inp_{name}", stfd=False) >> ExtractNamed("r")

    if "rec_adaptation" in model_params["mechanism"]:
        p = {
            **{
                "n": model_params["n"],
                "n_e": n_e,
                "n_i": n_i,
                "dt": global_params["dt"],
                "tau_r": model_params["tau_re"],
                "w": w,
                "wfb": wfb,
                "win": win,
            },
            **{k: model_params[f"{k}e"] for k in ["tau_x", "a", "f"]},
        }
        reservoir = AdaptationReservoir(**p, name=f"res_{name}")
    else:
        p = {
            **{
                "n": model_params["n"],
                "n_e": n_e,
                "n_i": n_i,
                "dt": global_params["dt"],
                "tau_r": model_params["tau_re"],
                "w": w,
                "wfb": wfb,
                "win": win,
            },
            **{k: model_params[f"{k}e"] for k in ["tau_su", "tau_sx", "U", "f"]},
        }
        reservoir = STFDReservoir(
            **p, name=f"res_{name}", stfd="rec_stfd" in model_params["mechanism"]
        )

    reservoir.n_e = n_e
    reservoir.n_i = n_i

    # model = inp >> reservoir >> ExtractNamed("r", name=f"E_res_{name}")
    # model.name = name
    # model.w = w
    # model.win = win
    # model.n_e = n_e

    # return model, reservoir, inp, n_e
    return reservoir, inp, n_e
    

def build_hierarchical_model_with_readout(global_params, model_params, name):

    source = Input(name=f"stim_{name}")
    headless_model = source  # w/o readout; surrogate feedback
    complete_model = source  # w/ readout

    n_in = global_params["n_in"]
    n_layers = model_params["n_layers"]
    prev_n_e = None
    if "n_out" in global_params.keys():
        n_out = global_params["n_out"]
    else:
        n_out = 0

    layers = {}

    layers_id = list(range(n_layers))
    for i in layers_id:
        _name = f"{name}/layer-{i}"

        # layer, res, inp, prev_n_e = build_stfd_layer2(
        res, inp, prev_n_e = build_stfd_layer2(
            n_in,
            global_params,
            model_params,
            _name,
            prev_n_e=prev_n_e,
            sparsify=i > 0,
            adjust_input_gain=i > 0,
            get_feedback=i==(n_layers-1),
            mode= "in" if i == 0 else "layer"
        )

        get_r = ExtractNamed("r")

        # Copy node to change feedback
        headless_res = copy.deepcopy(res)
        # headless_res.name = "(headless)" + res.name

        headless_model = headless_model >> inp >> headless_res >> get_r
        complete_model = complete_model >> inp >> res >> get_r
        
        layers[f"{i}/res"] = res
        layers[f"{i}/res(headless)"] = headless_res
        layers[f"{i}/std_inp"] = inp

        n_in = model_params["n"]

        # Remove stfd after first layer
        if i == 0:
            model_params["mechanism"].remove("input_stfd")

    # Restore stfd
    model_params["mechanism"].append("input_stfd")

    p_in = {
        **{"n": n_out, "dt": global_params["dt"]},
        **{k: model_params[f"{k}in"] for k in ["tau_su", "tau_sx", "U"]},
    }
    get_r = ExtractNamed("r")
    relu = ReLU(name=f"readout_relu_{name}")
    std_fb = STFDInput(**p_in, name=f"fb_{name}", stfd=True)

    # --- Headless model ---
    last_res_headless = layers[f"{max(layers_id)}/res(headless)"]

    # Inject feedback as input to get reservoir states with forced teachers
    fb_source = Input(name=f"fbstim_{name}") >> relu >> std_fb >> get_r
    headless_model = headless_model & fb_source
    last_res_headless <<= get_r

    # --- Complete model (with readout) ---
    last_res = layers[f"{max(layers_id)}/res"]

    if model_params.get("readout") is None:
        return complete_model, headless_model, layers
    elif model_params["readout"] == "rls":
        readout = RLS(output_dim=n_out, name=f"readout_{name}")
    elif model_params["readout"] == "ridge":
        readout = Ridge(output_dim=n_out, name=f"readout_{name}", ridge=model_params.get("alpha", 1e-8))
    else:
        raise NotImplementedError(f"readout method {model_params['readout']}")

    # Feedback connection: readout >> std >> last_res
    last_res <<= (readout >> relu >> std_fb >> get_r)
    complete_model = complete_model >> readout >> relu >> std_fb

    layers["readout"] = readout

    return complete_model, headless_model, layers