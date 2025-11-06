import numpy as np
import os, sys, argparse
from tqdm import tqdm

import matplotlib.pyplot as plt
from figures.plots import letter, get_figsize, violinplot, plot_percentile_bar
from utils.graphics import plot_model, plot_one_trial, plot_B_minus_A, plot_mean_trial, plot_mean_B_minus_A, violinplot_corr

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
    wspace = 1
    hs = np.array([1,1,1,1])
    hspace = 0.5

    figsize, _ws, _hs = get_figsize(ws, wspace, hs, hspace, zoom)

    # -------------------------------
    # Paths where to load/save data
    # -------------------------------

    # Path where figure are saved
    activity_path  = lambda s: f'{os.environ.get("DATA_PATH")}/hierarchical-2-layers-vary-{s}-activity'
    model_path = f'{os.environ.get("FIG_PATH")}/model'
    figure_path = f'{os.environ.get("FIG_PATH")}/paper'
    os.makedirs(figure_path, exist_ok=True)
    model_name = {
        'p': lambda p: f'2_layers_seed_0_oneforeach_random_delay_0_p_{p:.2f}_n_100_ratio_g_1.000_g_layer_0.10_p_conn_layer_1.00',
        'isi': lambda d: f'2_layers_seed_0_oneforeach_random_delay_0_p_0.80_trial_duration_{d:.2f}_n_100_ratio_g_1.000_g_layer_0.10_p_conn_layer_1.00',
        'p-nostd': lambda p: f'2_layers_seed_0_oneforeach_random_delay_0_p_{p:.2f}_n_100_ratio_g_1.000_g_layer_0.10_p_conn_layer_1.00',  
    }

    # -------------------------------
    # Prepare data
    # -------------------------------

    ps = np.linspace(0.1, 0.9, 9) # p(A)
    isi = np.arange(1.0, 5.5, 0.5)

    d = {}

    d = {k: {} for k in model_name.keys()}
    r_A = {k: {} for k in model_name.keys()}
    r_B  = {k: {} for k in model_name.keys()}
    r_B_minus_A = {k: {} for k in model_name.keys()}
    peak_B_minus_A = {k: {} for k in model_name.keys()}

    peak = lambda a, p: np.mean(a, axis = 0)

    for s in ['p', 'p-nostd']:
        for p in ps:
            d[s][p] = np.load(f'{activity_path(s)}/{model_name["p"](p)}/activity/{model_name["p"](p)}_.npz')
            r_A[s][p] = d[s][p]['mean_a/layer-0'][idx]
            r_B[s][p] = d[s][p]['mean_b/layer-0'][idx]
            r_B_minus_A[s][p] = r_B[s][p]-r_A[s][p]
            peak_B_minus_A[s][p] = trial_duration*peak(r_B_minus_A[s][p],p)
    
    s = 'isi'
    for duration in isi:
        time = np.arange(-int(np.floor(duration/dt)) +int(np.floor(stimulus_duration/dt)), int(np.floor(duration/dt))) * dt
        idx = time >= 0
        d[s][duration] = np.load(f'{activity_path(s)}/{model_name["isi"](duration)}/activity/{model_name["isi"](duration)}_.npz')
        r_A[s][duration] = d[s][duration]['mean_a/layer-0'][idx]
        r_B[s][duration] = d[s][duration]['mean_b/layer-0'][idx]
        r_B_minus_A[s][duration] = r_B[s][duration]-r_A[s][duration]
        peak_B_minus_A[s][duration] = duration*peak(r_B_minus_A[s][duration],0.8)
    
    idx_A = np.concatenate([np.repeat((1-d['p'][p]['trial'])>0, 200) for p in ps])
    idx_B = np.concatenate([np.repeat(d['p'][p]['trial']>0, 200) for p in ps])
    idx_T = np.concatenate([np.arange(20000)>=10000 for p in ps])
    _ps = np.tile(np.repeat(ps, 100)[:, None], (1,30)).flatten()
    _AB = np.tile(np.take_along_axis(np.array(['B', 'A']), np.int64(idx_A[::200]), axis = 0), (30,1)).T.flatten()
    mX = []
    for k in range(2):
        X = np.concatenate([d['p'][p][f'res_e/layer-{k:d}'][200:,:,:] for p in ps], axis = 0)  
        mX.append(trial_duration*average_per_trial(X['r'], 200))
   
    _isi = np.tile(np.repeat(isi, 100)[:, None], (1,30)).flatten()
    _AB2 = np.tile(np.take_along_axis(np.array(['B', 'A']), np.concatenate([np.int64((1-d['isi'][duration]['trial'])>0) for duration in isi]), axis = 0), (30,1)).T.flatten()
    mX2 = []
    for k in range(2):
        mX2.append([])
        for duration in isi:
            _duration = np.int64(np.rint(duration/0.01))
            X = d['isi'][duration][f'res_e/layer-{k:d}'][_duration:,:,:]
            mX2[-1].append(duration*average_per_trial(X['r'], _duration))
        mX2[-1] = np.concatenate(mX2[-1], axis = 0)

    # -------------------------------
    # Stats
    # -------------------------------

    print_title('Stats')

    tp = {p: ttest_1samp(peak_B_minus_A['p'][p],0) for p in ps}
    print(f'1_sample T-test mean_B_minus_A (p(A) = 0.8): t = {tp[0.8][0]:.2f}, p = {tp[0.8][1]:.2e}')
    tp = {p: ttest_1samp(peak_B_minus_A['p-nostd'][p],0) for p in ps}
    print(f'1_sample T-test mean_B_minus_A (p(A) = 0.8, no STD): t = {tp[0.8][0]:.2f}, p = {tp[0.8][1]:.2e}')

    # -------------------------------
    # Display
    # -------------------------------
    
    f = plt.figure(figsize = figsize)
    gs = f.add_gridspec(len(hs), len(ws), height_ratios = hs, hspace = hspace/np.mean(hs), width_ratios = ws, wspace = wspace/np.mean(ws), left = _ws[0]/np.sum(_ws), right = 1.0-_ws[-1]/np.sum(_ws), bottom = _hs[0]/np.sum(_hs), top = 1.0-_hs[-1]/np.sum(_hs))
    ax_A = letter('A',plot_model)(f, gs[0,0], f'{model_path}/sensory.png', scale = 1.25)
    ax_B = letter('B',plot_one_trial)(f, gs[0,1:], d['p'][0.8], dt = 1e-2, first_trial = 0, last_trial = 19, i = args.i, trial_duration = trial_duration, stimulus_duration = stimulus_duration, ylim = (-0.075, 0.825))
    ax_C = letter('C',violinplot)(f, gs[1,0], [trial_duration*np.mean(r_A['p'][0.8], axis = 0), trial_duration*np.mean(r_B['p'][0.8], axis = 0), trial_duration*np.mean(r_A['p-nostd'][0.8], axis = 0), trial_duration*np.mean(r_B['p-nostd'][0.8], axis = 0)], names = ['X', 'Y', 'X\n(no STD)', 'Y\n(no STD)'], xlabel = 'Stimulus', ylabel = f'Firing rate', ylim = (0.0,0.3), c = ['0.0', 'C3', '0.0', 'C3'], pd = [(0,1), (2,3)], sort = False, showsign = True)
    for xtick, color in zip(ax_C.get_xticklabels(), ['0.0', 'C3', '0.0', 'C3']):
        xtick.set_color(color)
        xtick.set_fontweight('bold')
    ax_D = letter('D',plot_mean_trial)(f, gs[1,1], r_A['p'][0.8], r_B['p'][0.8], dt = 1e-2)
    ax_E = letter('E',plot_mean_B_minus_A)(f, gs[1,2], r_B_minus_A['p'][0.8], dt = 1e-2, ylim = (-0.02, 0.22))
    ax_F = letter('F', plot_percentile_bar)(f, gs[2,0], 1-ps[::-1], np.stack([peak_B_minus_A['p'][p] for p in ps[::-1]]), xlabel = '$p_Y$', ylabel = 'Firing rate\ndifference (Y-X)', intercept = True, xticks = ps)
    ax_G = letter('G', plot_percentile_bar)(f, gs[2,1], ps, [mX[0][:,:].flatten()[(_ps == p)&(_AB == 'A')] for p in ps], xlabel = '$p_X$', ylabel = 'Firing rate\nin response to X', intercept = True, xticks = ps, ylim = (0.05, 0.25))
    ax_H = letter('H', plot_percentile_bar)(f, gs[2,2], 1-ps[::-1], [mX[0][:,:].flatten()[(_ps == p)&(_AB == 'B')] for p in ps[::-1]], xlabel = '$p_Y$', ylabel = 'Firing rate\nin response to Y', intercept = True, xticks = ps, sharey = ax_G)
    ax_I = letter('I', plot_percentile_bar)(f, gs[3,0], isi, [peak_B_minus_A['isi'][duration] for duration in isi], xlabel = 'Interstimulus interval (s)', ylabel = 'Firing rate\ndifference (Y-X)', intercept = True, xticks = isi)
    ax_J = letter('J', plot_percentile_bar)(f, gs[3,1], isi, [mX2[0][:,:].flatten()[(_isi == duration)&(_AB2 == 'A')] for duration in isi], xlabel = 'Interstimulus interval (s)', ylabel = 'Firing rate\nin response to X', intercept = True, xticks = isi, sharey = ax_G)
    ax_K = letter('K', plot_percentile_bar)(f, gs[3,2], isi, [mX2[0][:,:].flatten()[(_isi == duration)&(_AB2 == 'B')] for duration in isi], xlabel = 'Interstimulus interval (s)', ylabel = 'Firing rate\nin response to Y', intercept = True, xticks = isi, sharey = ax_G)
    
    f.savefig(f'{figure_path}/figure1.png', dpi = 600)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate Figure 1 of manuscript corresponding to goal 1')
    parser.add_argument('--redo', action='store_true')
    parser.add_argument('--i', metavar='I', type = int, nargs=1, default = [0])
    args = parser.parse_args()
    main(args)
