import numpy as np


def triangle(f, Q, l):
    if f < Q - l:
        return 0
    elif Q - l <= f < Q:
        return 1 - (Q - f) / l
    elif Q <= f < Q + l:
        return 1 - (f - Q) / l
    else:
        return 0


def parse_fraction(p: str):
    if len(p.split("/")) != 2:
        raise ValueError(f"{p} is not a fraction ('n/d').")
    else:
        num, den = p.split("/")
        v = float(num) / float(den)
    return v


def build_a_b_stimulus(
    choice_trial, global_params, stimulus_params, return_targets=False, target_fill = 0.0,
):
    dilation = stimulus_params.get("target_dilation", 1.0)
    trial_duration = int(stimulus_params["trial_duration"] / global_params["dt"])
    stimulus_duration = int(stimulus_params["stimulus_duration"] / global_params["dt"])
    target_duration = int(dilation * stimulus_params["stimulus_duration"] / global_params["dt"])

    t = np.arange(trial_duration * (stimulus_params["n_trial"] + 1))
    idx = (t >= trial_duration) & (t % trial_duration < stimulus_duration)
    target_idx = (t >= trial_duration) & (t % trial_duration < target_duration)
    choice = np.repeat(np.concatenate([[-1], choice_trial]), trial_duration)
    stimulus = np.zeros((len(t), global_params["n_in"]))

    if stimulus_params["rep"] == "oneforall":
        for i in range(global_params["n_in"]):
            stimulus[idx & (choice == i)] = stimulus_params["stimulus_lvl"][i]

    elif stimulus_params["rep"] == "oneforeach":
        for i in range(global_params["n_in"]):
            stimulus[idx & (choice == i), i] = stimulus_params["stimulus_lvl"][i]

    elif stimulus_params["rep"] == "tuning":
        Qs = np.linspace(0, 1, global_params["n_in"])
        for k in range(global_params["n_in"]):
            for i in range(global_params["n_in"]):
                stimulus[idx & (choice == i), k] = triangle(
                    stimulus_params["stimulus_lvl"][i], Qs[k], 1
                )

    elif stimulus_params["rep"] == "seq":
        _choice = np.full_like(choice, -1)
        for i, s in enumerate(stimulus_params["seqs"]):
            _s = np.repeat(s, stimulus_duration//len(s))
            _s = np.concatenate([_s, np.full(trial_duration-len(_s), -1, dtype = np.int64)])
            _choice[(choice == i)] = np.tile(_s, len(_choice[(choice == i)])//len(_s))
        for i in range(global_params["n_in"]):
            stimulus[(_choice == i), i] = stimulus_params["stimulus_lvl"][i]
    else:
        raise NameError(
            f'Representation {stimulus_params["stimulus_rep"]} not implemented'
        )

    if return_targets:
        targets = np.full((len(t), 2), target_fill)
        targets[target_idx] = 0.0
        targets[target_idx & (choice == 0), 0] = 1.0
        targets[target_idx & (choice != 0), 1] = 1.0
        return stimulus, targets

    return stimulus,

def build_n_stimuli(
    params, stim_params, choice_trial, target_fill = 0.0
):
    dt = params["dt"]

    # coef applied to expand teacher signals duration
    dilation = stim_params.get("target_dilation", 1.0)

    trial_duration = int(stim_params["trial_duration"] / dt)
    stimulus_duration = int(stim_params["stimulus_duration"] / dt)
    target_duration = int(dilation * stim_params["stimulus_duration"] / dt)

    t = np.arange(trial_duration * (stim_params["n_trial"] + 1))
    idx = (t >= trial_duration) & (t % trial_duration < stimulus_duration)
    target_idx = (t >= trial_duration) & (t % trial_duration < target_duration)

    choice = np.repeat(np.concatenate([[-1], choice_trial]), trial_duration)

    stimulus = np.zeros((len(t), params["n_in"]))
    
    n_targets = params.get("n_out", params["n_in"])
    targets = np.full((len(t), n_targets), target_fill)
    targets[target_idx] = 0.0

    # Same dimension for all stimuli
    if stim_params["rep"] == "oneforall":
        for i in range(params["n_in"]):
            stimulus[idx & (choice == i)] = stim_params["stimulus_lvl"][i]

        targets[target_idx & (choice == 0)] = 1.0

    # One dimension per stimuli
    elif stim_params["rep"] == "oneforeach":
        for i in range(params["n_in"]):
            stimulus[idx & (choice == i), i] = stim_params["stimulus_lvl"][i]
        
        target_lbl = np.arange(n_targets) == 1
        non_target_lbl = ~target_lbl 

        target_mask = np.outer((target_idx & (choice == 1)), target_lbl)
        non_target_mask = np.outer((target_idx & (choice != 1)), non_target_lbl)

        targets[target_mask] = 1.0
        targets[non_target_mask] = 1.0

    # Neurons with tuning curves
    elif stim_params["rep"] == "tuning":
        Qs = np.linspace(0, 1, params["n_in"])
        for k in range(params["n_in"]):
            for i in range(params["n_in"]):
                stimulus[idx & (choice == i), k] = triangle(
                            stim_params["stimulus_lvl"][i], Qs[k], 1
                        )
        target_lbl = np.arange(n_targets) == 1
        non_target_lbl = ~target_lbl 

        target_mask = np.outer((target_idx & (choice == 1)), target_lbl)
        non_target_mask = np.outer((target_idx & (choice != 1)), non_target_lbl)

        targets[target_mask] = 1.0
        targets[non_target_mask] = 1.0      
    else:
        raise NameError(
            f'Representation {stim_params["stimulus_rep"]} not implemented'
        )

    return stimulus, targets


def build_oddball_stimulus(global_params, stimulus_params, return_targets = False, target_fill = 0.0):

    n_trial = stimulus_params["n_trial"]
    p = stimulus_params["p"]

    if isinstance(p, str):
        p = parse_fraction(p)

    if stimulus_params["sampling"] == "random":
        if 0 <= p <= 1.0:
            if (
                "delay" in stimulus_params.keys()
                and not stimulus_params["delay"] is None
            ):
                choice_trial = np.zeros((n_trial,), dtype=np.int64)
                d = stimulus_params["delay"]
                bound = d / (d + 1)
                if p >= bound:
                    q = (1 - p) / (1 - (1 - p) * d)
                    delay = d + np.int64(np.random.geometric(q, size=(n_trial,))) - 1
                else:
                    raise NameError(
                        f"Probability of A = {p} cannot be reached "
                        "with delay {d}, min is {bound}"
                    )
                trial_b = np.cumsum(1 + delay) - 1
                trial_b = trial_b[trial_b < n_trial - 1]
                choice_trial[trial_b] = 1
                idx = np.where(choice_trial == 1)[0]
            else:
                choice_trial = np.random.choice([0, 1], p=[p, 1 - p], size=(n_trial,))
        else:
            raise NameError("Probability of A should be between 0 and 1")
    elif stimulus_params["sampling"] == "deterministic":
        if 0 <= p <= 0.5:
            p = int(np.floor(1 / p))
            choice_trial = np.ones((n_trial,), dtype=np.int64)
            choice_trial[p - 1 :: p] = 0
        elif 0.5 < p <= 1.0:
            p = int(np.floor(1 / (1 - p)))
            choice_trial = np.zeros((n_trial,), dtype=np.int64)
            choice_trial[p - 1 :: p] = 1
        else:
            raise NameError("Probability of A should be between 0 and 1")
    else:
        raise NameError(
            f'Oddball sampling {stimulus_params["sampling"]} not implemented'
        )
    
    return choice_trial, *build_a_b_stimulus(
            choice_trial, global_params, stimulus_params, return_targets = return_targets, target_fill = target_fill
        )



def build_adaptation_stimulus(global_params, stimulus_params, target_fill = 0.0):
    n_trial = stimulus_params["n_trial"]
    p = stimulus_params["p"]
    if stimulus_params["sampling"] == "random":
        delay = stimulus_params["delay"] + 1 if "delay" in stimulus_params.keys() else 1
        times = delay + np.int64(
            np.floor(np.random.exponential(p - delay, size=(n_trial,)))
        )
        choice_trial = np.zeros((n_trial,), dtype=np.int64)
        k = 0
        for t in times:
            k = k + t
            if k > n_trial - 1:
                break
            choice_trial[k] = 1
    elif stimulus_params["sampling"] == "deterministic":
        p = int(np.floor(p))
        choice_trial = np.zeros((n_trial,), dtype=np.int64)
        choice_trial[...] = np.repeat(np.tile([0, 1], (n_trial // (2 * p))), p)[
            : choice_trial.size
        ]
    else:
        raise NameError(
            f'Oddball sampling {stimulus_params["sampling"]} not implemented'
        )
    return choice_trial, build_a_b_stimulus(
        choice_trial, global_params, stimulus_params, target_fill = target_fill
    )


def build_equiprobable_stimuli_and_target(global_params, stimulus_params, target_fill = 0.0):
    n_trial = stimulus_params["n_trial"]
    if stimulus_params["sampling"] == "random":
        choice_trial = np.zeros((n_trial,), dtype=np.int64)
        d = stimulus_params["delay"]
        bound = d / (d + 1)  # p(A) within interval >= (d times A) / (d times A + 1 time B)
        p_t = 1 / global_params["n_in"]  # all stimuli are equiprobable
        p_nt = 1 - p_t
        if p_nt >= bound:  # if p(A) allows for at least delay d between Bs
            q = p_t / (1 - p_t * d)  # p(Xt = B) = q = p(B) / 1-d*p(B) 
            delay = d + np.int64(np.random.geometric(q, size=(n_trial,))) - 1  # sample delays (p(Xt = B) ~ Geom(q))
        else:
            raise ValueError(
                f"Probability of non-target = {p_nt} cannot be reached "
                f"with delay {d}, min is {bound}"
            )

        
        trial_t = np.cumsum(1 + delay) - 1
        trial_t = trial_t[trial_t < n_trial - 1]
        choice_trial[trial_t] = 1

        trial_nt = np.where(choice_trial != 1)[0]

        nt_labels = np.arange(global_params["n_in"])
        nt_labels = nt_labels[nt_labels != 1]

        # select targets and dist positions in sequence
        nt_choices = np.random.choice(
            nt_labels,
            p=[1 / (global_params["n_in"] - 1)] * (global_params["n_in"] - 1), 
            size=trial_nt.shape
        )
        
        choice_trial[trial_nt] = nt_choices
    else:
        raise NameError(
            f'Oddball sampling {stimulus_params["sampling"]} not implemented'
        )

    stimulus, targets = build_n_stimuli(global_params, stimulus_params, choice_trial, target_fill = target_fill)

    return choice_trial, stimulus, targets


def build_target_vs_distractor_stimulus(global_params, stimulus_params, target_fill = 0.0):
    n_trial = stimulus_params["n_trial"]  # nb of stimuli 
    p = stimulus_params["p"] # p(std)

    p = parse_fraction(p) if isinstance(p, str) else p
    
    if not (0 <= p <= 1.0):
        raise ValueError("Probability of A should be between 0 and 1.")

    p_dist = stimulus_params.get("p_dist", (1.0 - p) / 2) # p(dist)
    p_dist = parse_fraction(p_dist) if isinstance(p_dist, str) else p_dist

    if not (0 <= p_dist <= 1.0):
        raise ValueError("Probability of C should be between 0 and 1.")

    if (p_dist + p) > 1.0:
        raise ValueError("Probability of non targets (A and C) should be <= 1. ")

    # Rounding to avoid some floating point errors
    p_target = np.round(1.0 - (p_dist + p), 2)

    if stimulus_params["sampling"] == "random":
        if (
            "delay" in stimulus_params.keys()
            and not stimulus_params["delay"] is None
        ):
            choice_trial = np.zeros((n_trial,), dtype=np.int64)
            d = stimulus_params["delay"]
            bound = d / (d + 1)  # p(A) within interval >= (d times A) / (d times A + 1 time B)
            if p >= bound:  # if p(A) allows for at least delay d between Bs
                q = (1 - p) / (1 - (1 - p) * d)  
                delay = d + np.int64(np.random.geometric(q, size=(n_trial,))) - 1  # sample delays (p(Xt = B) ~ Geom(q))
            else:
                raise ValueError(
                    f"Probability of A = {p} cannot be reached "
                    "with delay {d}, min is {bound}"
                )
            
            trial_bc = np.cumsum(1 + delay) - 1
            trial_bc = trial_bc[trial_bc < n_trial - 1]

            # select targets and dist positions in sequence
            b_or_c = np.random.choice(
                [1, 2], 
                p=[
                    p_target/(p_target + p_dist),
                    p_dist/(p_target + p_dist)
                ], 
                size=trial_bc.shape
            )
            
            # std index: 0 target idx: 1 dist idx: 2
            trial_b = trial_bc[b_or_c == 1]
            trial_c = trial_bc[b_or_c == 2]

            choice_trial[trial_b] = 1
            choice_trial[trial_c] = 2
        else:
            choice_trial = np.random.choice([0, 1, 2], p=[p, p_target, p_dist], size=(n_trial,))
    else:
        raise NameError(
            f'Oddball sampling {stimulus_params["sampling"]} not implemented'
        )
    
    stimulus, targets = build_n_stimuli(global_params, stimulus_params, choice_trial, target_fill = target_fill)

    return choice_trial, stimulus, targets

def build_alternate_oddball_stimulus(global_params, stimulus_params, target_fill = 0.0):

    n_trial = stimulus_params["n_trial"]
    p = stimulus_params["p"]

    if isinstance(p, str):
        p = parse_fraction(p)

    if stimulus_params["sampling"] == "random":
        if 0 <= p <= 1.0:
            choice_trial = np.zeros(n_trial)
            choice_trial[1::2] = 1
            idx = np.where(np.random.choice([0, 1], p=[p, 1 - p], size=(n_trial,))==1)[0]
            choice_trial[idx] = np.random.choice([i for i in range(2, global_params["n_in"])] , size = idx.shape)
        else:
            raise NameError("Probability of A/B should be between 0 and 1")
    else:
        raise NameError(
            f'Oddball sampling {stimulus_params["sampling"]} not implemented'
        )
    
    return choice_trial, *build_n_stimuli(
            global_params, stimulus_params, choice_trial, target_fill = target_fill
        )