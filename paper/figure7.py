import numpy as np
import os, sys, argparse
from tqdm import tqdm

import matplotlib.pyplot as plt
from figures.plots import letter, get_figsize, violinplot
from utils.graphics import multiple_plot_bar
import matplotlib.cm as cm
from matplotlib.colors import Normalize

from scipy.stats import pearsonr, ttest_ind, ttest_1samp
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import accuracy_score

def main(args):

    seed = 0
    np.random.seed(seed)

    # -------------------------------
    # Data parameters
    # -------------------------------

    dt = 1e-2 # in s
    trial_duration = 2 # in s
    stimulus_duration = 0.2 # in s
    n_trial = 100
    _trial_duration = int(np.floor(trial_duration/dt))

    time = dt*np.arange(n_trial*_trial_duration)
    t_trial = time%trial_duration
    # -------------------------------
    # Figure parameters
    # -------------------------------

    zoom = 15
    phi = (1+np.sqrt(5))/2
    ws = phi*np.array([1,1,1])
    wspace = phi
    hs = np.array([1,1])
    hspace = 1

    figsize, _ws, _hs = get_figsize(ws, wspace, hs, hspace, zoom)

    # -------------------------------
    # Paths where to load/save data
    # -------------------------------

    # Path where figure are saved
    #activity_path  = lambda s: f'{os.environ.get("DATA_PATH")}/hierarchical-2-layers-trained-2-vary-{s}'
    #activity_path  = lambda s: f'{os.environ.get("DATA_PATH")}/hierarchical-2-layers-trained-2-vary-{s}-dil10'
    activity_path  = lambda s: f'{os.environ.get("DATA_PATH")}/hierarchical-2-layers-trained-2-excfb-vary-{s}-dil10'
    model_path = f'{os.environ.get("FIG_PATH")}/model'
    figure_path = f'{os.environ.get("FIG_PATH")}/paper'
    data_path = f'{os.environ.get("DATA_PATH")}/separability'
    os.makedirs(data_path, exist_ok=True)
    os.makedirs(figure_path, exist_ok=True)
    model_name = {
        #'p': lambda p: f'2_layers_seed_0_n_in_2_oneforeach_random_delay_0_p_{p:.2f}_n_100_ratio_g_1.000_rls_g_layer_0.100_g_in_1.000_g_fb_1.000_alpha_1.0e-06',
        'p': lambda p:  f'2_layers_seed_0_n_in_2_oneforeach_random_delay_0_p_{p:.2f}_n_100_ratio_g_1.000_rls_g_layer_0.100_g_in_1.000_g_fb_2.000_alpha_1.0e-06',
    }

    # -------------------------------
    # Prepare data
    # -------------------------------

    ps = np.array([0.8])
    d = {k: {} for k in model_name.keys()}
    s = 'p'
    for p in ps:
        d[s][p] = np.load(f'{activity_path(s)}/{model_name["p"](p)}/activity/{model_name["p"](p)}_.npz')
    idx_A = np.concatenate([np.repeat((1-d['p'][p]['trial'])>0, 200) for p in ps])
    idx_B = np.concatenate([np.repeat(d['p'][p]['trial']>0, 200) for p in ps])
    idx_T = np.concatenate([np.arange(20000)>=10000 for p in ps])

    noises = np.concatenate([[-np.inf], np.arange(-6, 5)])
    epsilon = 10*dt
    ts = np.arange(epsilon, trial_duration, epsilon/2)[:-1]

    separability_acc_noise_passive = np.load(f'{data_path}/sep.npy')
    separability_acc_noise_passive_p = np.percentile(separability_acc_noise_passive, [25, 50, 75], axis = 1)

    files = [f'{data_path}/{s}-active-dil10-excfb-20.npy' for s in ['sep']]
    if not np.all([os.path.exists(f) for f in files]) or args.redo:
        Xs = []
        for k in range(2):
            Xs.append([])
            for i in tqdm(range(30), leave = False):
                X = np.concatenate([d['p'][p][f'res/layer-{k:d}']['r'][200:,:80,i] for p in ps], axis = 0)  
                Xs[-1].append(X)
        #print(np.sum(np.isnan(Xs)))
        #breakpoint()
        separability_acc_noise = []
        for noise in tqdm(noises, leave = False):
            separability_acc_noise.append([])
            for i in tqdm(range(30), leave = False):
                separability_acc_noise[-1].append([])
                for k in tqdm(range(2), leave = False):
                    separability_acc_noise[-1][-1].append([])
                    for t in tqdm(ts, leave = False):
                        idx = np.tile(np.abs(t_trial-t)<epsilon, (len(ps),1)).flatten()
                        _X = Xs[k][i][idx_T&idx]+np.random.normal(0, 10.0**noise, size = Xs[k][i][idx_T&idx].shape)
                        _y = idx_A[idx_T&idx]
                        reg = LinearRegression().fit(_X, _y)
                        __y = reg.predict(_X)
                        __y = np.argmin(np.stack([__y, 1-__y], axis = -1), axis = -1)
                        separability_acc_noise[-1][-1][-1].append(accuracy_score(__y, _y))
        separability_acc_noise = np.array(separability_acc_noise)
        np.save(files[0], separability_acc_noise)
    else:
        separability_acc_noise = np.load(files[0])
    separability_acc_noise_p = np.percentile(separability_acc_noise, [25, 50, 75], axis = 1)
    delta_separability_acc_noise_p = np.percentile(separability_acc_noise[:,:,1]-separability_acc_noise_passive[:,:,1], [25, 50, 75], axis = 1)

    # -------------------------------
    # Stats
    # -------------------------------

    print(f'Sensory decoding (no noise): {np.mean(separability_acc_noise[0,0]):.2%} ± {np.std(separability_acc_noise[0,0]):.2%}')
    print(f'Frontal decoding (no noise): {np.mean(separability_acc_noise[0,1]):.2%} ± {np.std(separability_acc_noise[0,1]):.2%}')
    t,p = ttest_1samp(separability_acc_noise[:,:,0]-separability_acc_noise[:,:,1], 0, axis = 1, alternative = 'greater')
    idx = np.any(p<0.001, axis = 1)
    idx2 = np.nanargmax(t[idx], axis = 1)
    print('Better Frontal than Sensory decoding:', noises[idx], t[idx,idx2], p[idx,idx2])
    print('Best median delta accuracy:', np.max(delta_separability_acc_noise_p[1], axis = 1))
    
    # -------------------------------
    # Display
    # -------------------------------
    idx = (noises >= -6) & (noises <= 2)
    idx_all = (noises == -np.inf) | idx
    f = plt.figure(figsize = figsize)
    gs = f.add_gridspec(len(hs), len(ws), height_ratios = hs, hspace = hspace/np.mean(hs), width_ratios = ws, wspace = wspace/np.mean(ws), left = _ws[0]/np.sum(_ws), right = 1.0-_ws[-1]/np.sum(_ws), bottom = _hs[0]/np.sum(_hs), top = 1.0-_hs[-1]/np.sum(_hs))   
    sm = cm.ScalarMappable(norm = Normalize(vmin = np.min(noises[idx]), vmax = np.max(noises[idx])),cmap = 'viridis')
    #ax_A = letter('A',multiple_plot_bar)(f, gs[0,0], ts, np.swapaxes(separability_acc_noise_p[:,idx,0],1,2), [sm.to_rgba(noise) for noise in noises[idx]], xlabel = 'Time (s)', ylabel = 'Accuracy', label = [f'1e{int(noise):d}' for noise in noises[idx]], ylim = (0.75, 1.05), title = 'Sensory', hlines = [0.8], clabel = 'Noise (log10)', sm = sm, yticks = (0.8, 0.9, 1.0))
    ax_A = letter('A',multiple_plot_bar)(f, gs[0,0], ts, np.swapaxes(separability_acc_noise_passive_p[:,idx,1],1,2), [sm.to_rgba(noise) for noise in noises[idx]], xlabel = 'Time (s)', ylabel = 'Accuracy', label = [f'1e{int(noise):d}' for noise in noises[idx]], ylim = (0.75, 1.05), title = 'Passive', hlines = [0.8], clabel = 'Noise (log10)', sm = sm, yticks = (0.8, 0.9, 1.0))
    ax_B = letter('B',multiple_plot_bar)(f, gs[0,1], ts, np.swapaxes(separability_acc_noise_p[:,idx,1],1,2), [sm.to_rgba(noise) for noise in noises[idx]], xlabel = 'Time (s)', ylabel = 'Accuracy', label = [f'1e{int(noise):d}' for noise in noises[idx]], ylim = (0.75, 1.05), title = 'Active', hlines = [0.8], showlegend = False, sharey = ax_A)
    ax_C = letter('C',multiple_plot_bar)(f, gs[0,2], ts, np.swapaxes(delta_separability_acc_noise_p[:,idx],1,2), [sm.to_rgba(noise) for noise in noises[idx]], xlabel = 'Time (s)', ylabel = 'Δ Accuracy', label = [f'1e{int(noise):d}' for noise in noises[idx]], ylim = (-0.15, 0.25), title = 'Active - Passive', showlegend = False)
    ax_D = letter('D',violinplot)(f, gs[1,0],  [separability_acc_noise_passive[i,:,1].flatten() for i in np.where(idx_all)[0]], [f'{int(noise):d}' if np.isfinite(noise) else '-∞' for noise in noises[idx_all]], c = None, xlabel = 'Noise (log10)', ylabel = 'Accuracy', ylim = (0.75, 1.05), pd = [], title = 'Passive', xlim = (-1, np.sum(idx_all)))
    ax_E = letter('E',violinplot)(f, gs[1,1],  [separability_acc_noise[i,:,1].flatten() for i in np.where(idx_all)[0]], [f'{int(noise):d}' if np.isfinite(noise) else '-∞' for noise in noises[idx_all]], c = None, xlabel = 'Noise (log10)', ylabel = 'Accuracy', ylim = (0.75, 1.05), pd = [], title = 'Active', xlim = (-1, np.sum(idx_all)))
    ax_F = letter('F',violinplot)(f, gs[1,2],  [(separability_acc_noise[i,:,1]-separability_acc_noise_passive[i,:,1]).flatten() for i in np.where(idx_all)[0]], [f'{int(noise):d}' if np.isfinite(noise) else '-∞' for noise in noises[idx_all]], c = None, xlabel = 'Noise (log10)', ylabel = 'Δ Accuracy', ylim = (-0.15,0.25), pd = [], single_pd = 'all', title = 'Active - Passive', xlim = (-1, np.sum(idx_all)))

    f.savefig(f'{figure_path}/figure7.png', dpi = 200)
    

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate Figure 2 of manuscript corresponding to goal 1')
    parser.add_argument('--redo', action='store_true')
    args = parser.parse_args()
    main(args)
