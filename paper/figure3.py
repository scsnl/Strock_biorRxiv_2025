import numpy as np
import os, sys, argparse
from tqdm import tqdm

import matplotlib.pyplot as plt
from figures.plots import letter, get_figsize, violinplot, plot_percentile_bar, plot_bar
from utils.graphics import plot_model, plot_one_trial, plot_B_minus_A, plot_multiple_mean_trial, plot_multiple_mean_B_minus_A, violinplot_corr

from scipy.stats import pearsonr, ttest_ind, ttest_1samp, iqr
from utils.analysis import print_title, average_per_trial

def main(args):

    seed = 0
    np.random.seed(seed)

    # -------------------------------
    # Data parameters
    # -------------------------------

    dt = 1e-2 # in s
    trial_duration = 2 # in s
    stimulus_duration = 0.2 # in s

    time = np.arange(-int(np.floor(trial_duration/dt)) +int(np.floor(stimulus_duration/dt)), int(np.floor(trial_duration/dt))) * dt
    idx = time >= 0
    # -------------------------------
    # Figure parameters
    # -----------------------------

    zoom = 15
    phi = (1+np.sqrt(5))/2
    ws = phi*np.array([1,1,1])
    wspace = phi
    hs = np.array([1,1,1])
    hspace = 1

    figsize, _ws, _hs = get_figsize(ws, wspace, hs, hspace, zoom)

    # -------------------------------
    # Paths where to load/save data
    # -------------------------------

    # Path where figure are saved
    activity_path  = lambda s: f'{os.environ.get("DATA_PATH")}/hierarchical-2-layers-vary-g_layer-p_conn-adjust_{s}' if s in ['gain', 'sr'] else f'{os.environ.get("DATA_PATH")}/hierarchical-2-layers-vary-{s}-activity'
    model_path = f'{os.environ.get("FIG_PATH")}/model'
    figure_path = f'{os.environ.get("FIG_PATH")}/paper'
    os.makedirs(figure_path, exist_ok=True)
    model_name = {
        'gain': lambda g,p: f'2_layers_seed_0_oneforeach_random_delay_0_p_0.80_n_100_ratio_g_1.000_g_layer_{g:.2f}_p_conn_layer_{p:.2f}',
        'p': lambda p: f'2_layers_seed_0_oneforeach_random_delay_0_p_{p:.2f}_n_100_ratio_g_1.000_g_layer_0.10_p_conn_layer_1.00',
        'isi': lambda d: f'2_layers_seed_0_oneforeach_random_delay_0_p_0.80_trial_duration_{d:.2f}_n_100_ratio_g_1.000_g_layer_0.10_p_conn_layer_1.00'
    }

    

    # -------------------------------
    # Prepare data
    # -------------------------------

    ps = np.linspace(0.1, 1, 10)
    ps2 = np.linspace(0.1, 0.9, 9)
    gains = np.linspace(0.1, 1, 10)
    isi = np.arange(1.0, 5.5, 0.5)

    d = {k: {} for k in model_name.keys()}
    r_A = {k: {} for k in model_name.keys()}
    r_B  = {k: {} for k in model_name.keys()}
    r_B_minus_A = {k: {} for k in model_name.keys()}
    peak_B_minus_A = {k: {} for k in model_name.keys()}

    peak = lambda a, p: np.mean(a[idx], axis = 0)

    for g in gains:
        for p in ps:
            for s in ['gain']:
                d[s][g,p] = np.load(f'{activity_path(s)}/{model_name[s](g,p)}/activity/{model_name[s](g,p)}_.npz')
                r_A[s][g,p] = [d[s][g,p]['mean_a/layer-0'], d[s][g,p]['mean_a/layer-1']]
                r_B[s][g,p] = [d[s][g,p]['mean_b/layer-0'], d[s][g,p]['mean_b/layer-1']]
                r_B_minus_A[s][g,p] = [r_B[s][g,p][k]-r_A[s][g,p][k] for k in range(2)]
                peak_B_minus_A[s][g,p] = [trial_duration*peak(r_B_minus_A[s][g,p][k],0.8) for k in range(2)]

    s = 'p'
    for p in ps2:
        d[s][p] = np.load(f'{activity_path(s)}/{model_name["p"](p)}/activity/{model_name["p"](p)}_.npz')
        r_A[s][p] = [d[s][p]['mean_a/layer-0'], d[s][p]['mean_a/layer-1']]
        r_B[s][p] = [d[s][p]['mean_b/layer-0'], d[s][p]['mean_b/layer-1']]
        r_B_minus_A[s][p] = [r_B[s][p][k]-r_A[s][p][k] for k in range(2)]
        peak_B_minus_A[s][p] = [trial_duration*peak(r_B_minus_A[s][p][k],p) for k in range(2)]

    s = 'isi'
    for duration in isi:
        _time = np.arange(-int(np.floor(duration/dt)) +int(np.floor(stimulus_duration/dt)), int(np.floor(duration/dt))) * dt
        idx = _time >= 0
        d[s][duration] = np.load(f'{activity_path(s)}/{model_name["isi"](duration)}/activity/{model_name["isi"](duration)}_.npz')
        r_A[s][duration] = [d[s][duration]['mean_a/layer-0'], d[s][duration]['mean_a/layer-1']]
        r_B[s][duration] = [d[s][duration]['mean_b/layer-0'], d[s][duration]['mean_b/layer-1']]
        r_B_minus_A[s][duration] = [r_B[s][duration][k]-r_A[s][duration][k] for k in range(2)]
        peak_B_minus_A[s][duration] = [duration*peak(r_B_minus_A[s][duration][k],0.8) for k in range(2)]

    peak_B_minus_A_gain = np.empty((2, len(gains), len(ps), 30))
    amplification_gain = np.empty((len(gains), len(ps), 30))
    total_gain = np.empty((len(gains), len(ps)))
    for i,g in enumerate(gains):
        for j,p in enumerate(ps):
            peak_B_minus_A_gain[0,i,j] = peak_B_minus_A['gain'][g,p][0]
            peak_B_minus_A_gain[1,i,j] = peak_B_minus_A['gain'][g,p][1]
            amplification_gain[i,j] = np.abs(peak_B_minus_A['gain'][g,p][1])/np.abs(peak_B_minus_A['gain'][g,p][0])
            total_gain[i,j] = g*p
    total_gains = np.unique(total_gain)
    p_peak_B_minus_A_gain = np.empty((2,3,len(total_gains),))
    p_amplification_gain = np.empty((3,len(total_gains),))
    for i,g in enumerate(total_gains):
        p_peak_B_minus_A_gain[:,:,i] = np.percentile(peak_B_minus_A_gain[:,total_gain==g], q = [25, 50, 75], axis = (1,2)).T
        p_amplification_gain[:,i] = np.percentile(amplification_gain[total_gain==g], q = [25, 50, 75])

    peak_B_minus_A_p = np.empty((2, len(ps2), 30))
    amplification_p = np.empty((len(ps2), 30))
    for j,p in enumerate(ps2):
        peak_B_minus_A_p[0,j] = peak_B_minus_A['p'][p][0]
        peak_B_minus_A_p[1,j] = peak_B_minus_A['p'][p][1]
        amplification_p[j] = np.abs(peak_B_minus_A['p'][p][1])/np.abs(peak_B_minus_A['p'][p][0])
    p_peak_B_minus_A_p = np.percentile(peak_B_minus_A_p, q = [25, 50, 75], axis = 2)
    p_amplification_p = np.percentile(amplification_p, q = [25, 50, 75], axis = 1)

    peak_B_minus_A_isi = np.empty((2, len(isi), 30))
    amplification_isi = np.empty((len(isi), 30))
    for j,duration in enumerate(isi):
        peak_B_minus_A_isi[0,j] = peak_B_minus_A['isi'][duration][0]
        peak_B_minus_A_isi[1,j] = peak_B_minus_A['isi'][duration][1]
        amplification_isi[j] = np.abs(peak_B_minus_A['isi'][duration][1])/np.abs(peak_B_minus_A['isi'][duration][0])
    p_peak_B_minus_A_isi = np.percentile(peak_B_minus_A_isi, q = [25, 50, 75], axis = 2)
    p_amplification_isi = np.percentile(amplification_isi, q = [25, 50, 75], axis = 1)
    
    r,p = pearsonr(np.concatenate([peak_B_minus_A['p'][p][0] for p in ps2]), np.tile(1-ps2[:,None], (1,30)).flatten())
    print(f'Correlation mean_B_minus_A vs ps (Sensory): r = {r:.2f}, p = {p:.2e}')
    r,p = pearsonr(np.concatenate([peak_B_minus_A['p'][p][1] for p in ps2]), np.tile(1-ps2[:,None], (1,30)).flatten())
    print(f'Correlation mean_B_minus_A vs ps (Frontal): r = {r:.2f}, p = {p:.2e}')

    r,p = pearsonr(np.concatenate([peak_B_minus_A['isi'][d][0] for d in isi]), np.tile(isi[:,None], (1,30)).flatten())
    print(f'Correlation mean_B_minus_A vs isi (Sensory): r = {r:.2f}, p = {p:.2e}')
    r,p = pearsonr(np.concatenate([peak_B_minus_A['isi'][d][1] for d in isi]), np.tile(isi[:,None], (1,30)).flatten())
    print(f'Correlation mean_B_minus_A vs isi (Frontal): r = {r:.2f}, p = {p:.2e}')

    r,p = pearsonr(amplification_gain.flatten(), np.tile(total_gain[:,:,None], (1,30)).flatten())
    print(f'Correlation amplification vs gain x connectivity: r = {r:.2f}, p = {p:.2e}')
    a,b = np.polyfit(total_gains, p_amplification_gain[1], 1)
    print(f'Gain x Connectivity threshold to obtain amplification {(1-b)/a}')

    # -------------------------------
    # Display
    # -------------------------------

    f = plt.figure(figsize = figsize)
    gs = f.add_gridspec(len(hs), len(ws), height_ratios = hs, hspace = hspace/np.mean(hs), width_ratios = ws, wspace = wspace/np.mean(ws), left = _ws[0]/np.sum(_ws), right = 1.0-_ws[-1]/np.sum(_ws), bottom = _hs[0]/np.sum(_hs), top = 1.0-_hs[-1]/np.sum(_hs))
    ax_A = letter('A',plot_model)(f, gs[0,0], f'{model_path}/sensory_frontal.png', scale = 1.5)
    p = 0.8
    idx_p = np.where(ps2 == p)[0][0]
    ax_B = letter('B',plot_one_trial)(f, gs[0,1:], d['p'][p], dt = 1e-2, first_trial = 0, last_trial = 19, i = args.i, trial_duration = trial_duration, stimulus_duration = stimulus_duration, layer = 'layer-1', ylabel = 'Firing rate\n (Frontal)')
    ax_C = letter('C',plot_multiple_mean_trial)(f, gs[1,0], r_A['p'][p], r_B['p'][p], dt = 1e-2, time = time, names = ['Sensory', 'Frontal'], linestyle = ['--', 'solid'])
    ax_D = letter('D',plot_multiple_mean_B_minus_A)(f, gs[1,1], r_B_minus_A['p'][p], dt = 1e-2, trial_duration = trial_duration, stimulus_duration = stimulus_duration, ylim = (-0.1, 1.2))
    ax_E = letter('E',violinplot)(f, gs[1,2], [peak_B_minus_A_p[0,idx_p], peak_B_minus_A_p[1,idx_p]], names = ['Sensory', 'Frontal'], xlabel = 'Region', ylabel = f'Firing rate\n difference (Y-X)', ylim = (-0.1, 1.2), showsign = True, sharey = ax_D)
    print(f'Amplification in frontal vs sensory: M {np.mean(amplification_p[idx_p])} ± STD {np.std(amplification_p[idx_p])}')

    ax_F = letter('F', plot_percentile_bar)(f, gs[2,0], 1-ps2, peak_B_minus_A_p[1], xlabel = '$p_Y$', ylabel = 'Firing rate\n difference (Y-X)', intercept = True, xticks = ps2)
    ax_G = letter('G', plot_percentile_bar)(f, gs[2,1], isi, peak_B_minus_A_isi[1], xlabel = 'Interstimulus interval (s)', ylabel = 'Firing rate\n difference (Y-X)', intercept = True, xticks = isi)
    ax_H = letter('H', plot_percentile_bar)(f, gs[2,2], (gains[:,None]*ps[None]).flatten(), amplification_gain.reshape((-1, amplification_gain.shape[2])), xlabel = 'Gain x Connectivity', ylabel = 'Amplification', intercept = True, xticks = ps[::2], loc = 'bottom right')

    f.savefig(f'{figure_path}/figure3.png', dpi = 200)
    

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate Figure 2 of manuscript corresponding to goal 1')
    parser.add_argument('--redo', action='store_true')
    parser.add_argument('--i', metavar='I', type = int, nargs=1, default = [0])
    args = parser.parse_args()
    main(args)
