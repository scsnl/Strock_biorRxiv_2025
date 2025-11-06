import numpy as np
import os, sys, argparse
from tqdm import tqdm

import matplotlib.pyplot as plt
from figures.plots import letter, get_figsize, violinplot, plot_percentile_bar, plot_bar
from utils.graphics import plot_model, plot_one_trial, plot_B_minus_A, plot_multiple_mean_trial, plot_multiple_mean_B_minus_A, violinplot_corr, imshow_confusion, plot_mean_trial_out

from scipy.stats import pearsonr, ttest_ind, ttest_1samp, iqr
from utils.analysis import print_title, average_per_trial
from sklearn.metrics import accuracy_score, confusion_matrix
from functools import reduce


def main(args):

    seed = 0
    np.random.seed(seed)

    # -------------------------------
    # Data parameters
    # -------------------------------

    dt = 1e-2 # in s
    n_trial = 100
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
    hs = np.array([1,1,1,1])
    hspace = 1

    figsize, _ws, _hs = get_figsize(ws, wspace, hs, hspace, zoom)

    # -------------------------------
    # Paths where to load/save data
    # -------------------------------

    # Path where figure are saved
    activity_path  = lambda s: f'{os.environ.get("DATA_PATH")}/hierarchical-2-layers-trained-2-excfb-vary-g_layer-p_conn-adjust_{s}-dil10' if s in ['gain', 'sr'] else (f'{os.environ.get("DATA_PATH")}/hierarchical-2-layers-vary-p' if s in ['p2'] else f'{os.environ.get("DATA_PATH")}/hierarchical-2-layers-trained-2-excfb-vary-{s}-dil10')
    model_path = f'{os.environ.get("FIG_PATH")}/model'
    figure_path = f'{os.environ.get("FIG_PATH")}/paper'
    os.makedirs(figure_path, exist_ok=True)
    model_name = {
        'gain': lambda g,p: f'2_layers_seed_0_n_in_2_oneforeach_random_delay_0_p_0.80_trial_duration_2.00_n_100_ratio_g_1.000_rls_g_layer_{g:.3f}_g_in_1.000_g_fb_2.000_alpha_1.0e-06_g_layer_{g:.2f}_p_conn_layer_{p:.2f}',
        'p': lambda p:  f'2_layers_seed_0_n_in_2_oneforeach_random_delay_0_p_{p:.2f}_n_100_ratio_g_1.000_rls_g_layer_0.100_g_in_1.000_g_fb_2.000_alpha_1.0e-06',
        'p2': lambda p: f'2_layers_seed_0_oneforeach_random_delay_0_p_{p:.2f}_n_100_ratio_g_1.000_g_layer_0.10_p_conn_layer_1.00',
        'isi': lambda d: f'2_layers_seed_0_n_in_2_oneforeach_random_delay_0_p_0.80_trial_duration_{d:.2f}_n_100_ratio_g_1.000_rls_g_layer_0.100_g_in_1.000_g_fb_2.000_alpha_1.0e-06_g_layer_0.10_p_conn_layer_1.00',
    }

    

    # -------------------------------
    # Prepare data
    # -------------------------------

    ps2 = np.linspace(0.1, 1, 10)
    ps = np.linspace(0.1, 0.9, 9)
    gains = np.linspace(0.1, 1, 10)
    isi = np.arange(1.0, 5.5, 0.5)
    d = {k: {} for k in model_name.keys()}

    r_A = {k: {} for k in model_name.keys()}
    r_B  = {k: {} for k in model_name.keys()}
    r_B_minus_A = {k: {} for k in model_name.keys()}
    peak_B_minus_A = {k: {} for k in model_name.keys()}
    out_AA = {k: {} for k in model_name.keys()}
    out_BA = {k: {} for k in model_name.keys()}
    out_AB = {k: {} for k in model_name.keys()}
    out_BB = {k: {} for k in model_name.keys()}
    fb_AA = {k: {} for k in model_name.keys()}
    fb_BA = {k: {} for k in model_name.keys()}
    fb_AB = {k: {} for k in model_name.keys()}
    fb_BB = {k: {} for k in model_name.keys()}

    peak = lambda a, p: np.mean(a[idx], axis = 0)

    for g in gains:
        for p in ps2:
            for s in ['gain']:
                d[s][g,p] = np.load(f'{activity_path(s)}/{model_name[s](g,p)}/activity/{model_name[s](g,p)}_.npz')
                r_A[s][g,p] = [d[s][g,p]['mean_a/layer-0'], d[s][g,p]['mean_a/layer-1']]
                r_B[s][g,p] = [d[s][g,p]['mean_b/layer-0'], d[s][g,p]['mean_b/layer-1']]
                r_B_minus_A[s][g,p] = [r_B[s][g,p][k]-r_A[s][g,p][k] for k in range(2)]
                peak_B_minus_A[s][g,p] = [trial_duration*peak(r_B_minus_A[s][g,p][k],0.8) for k in range(2)]
    peak_B_minus_A_gain = np.empty((2, len(gains), len(ps2), 30))
    amplification_gain = np.empty((len(gains), len(ps2), 30))
    for i,g in enumerate(gains):
        for j,p in enumerate(ps2):
            peak_B_minus_A_gain[0,i,j] = peak_B_minus_A['gain'][g,p][0]
            peak_B_minus_A_gain[1,i,j] = peak_B_minus_A['gain'][g,p][1]
            amplification_gain[i,j] = np.abs(peak_B_minus_A['gain'][g,p][1])/np.abs(peak_B_minus_A['gain'][g,p][0])
    idx_good = np.sum(np.isnan(amplification_gain), axis = 2).flatten() == 0
    total_amplification_gain = amplification_gain.reshape((-1, amplification_gain.shape[2]))[idx_good]
    total_gain = (gains[:,None]*ps2[None]).flatten()[idx_good]

    peak_B_minus_A_p = {}
    acc = {}
    confusion = {}
    p_acc = {}
    for s in ['p', 'p2']:
        acc[s] = np.zeros((len(ps), 30))
        confusion[s] = np.zeros((len(ps), 30, 2, 2))
        peak_B_minus_A_p[s] = np.empty((2, len(ps), 30))
        for i, p in enumerate(ps):
            d[s][p] = np.load(f'{activity_path(s)}/{model_name[s](p)}/activity/{model_name[s](p)}_.npz')
            if s == 'p':
                idx2 = np.where(np.sum(d[s][p]['targets']>0, axis = 1)>0)[0]
                readout = d[s][p]['readout_relu'][idx2,0]<d[s][p]['readout_relu'][idx2,1]
                target = d[s][p]['targets'][idx2,0]<d[s][p]['targets'][idx2,1]
                for j in range(readout.shape[1]):
                    acc[s][i,j] = accuracy_score(target, readout[:,j])
                    confusion[s][i,j] = confusion_matrix(target, readout[:,j])
                idx_trial = np.arange(380*n_trial).reshape(n_trial, -1)
                idx_trial -= np.cumsum(180*np.ones(n_trial, dtype=np.int64),axis=0)[:,None]
                idx_trial += 200
                _out = d[s][p]['readout_relu']
                out_AA[s][p] = np.mean(_out[idx_trial, 0][d[s][p]['trial']==0], axis = 0)
                out_BA[s][p] = np.mean(_out[idx_trial, 0][d[s][p]['trial']==1], axis = 0)
                out_AB[s][p] = np.mean(_out[idx_trial, 1][d[s][p]['trial']==0], axis = 0)
                out_BB[s][p] = np.mean(_out[idx_trial, 1][d[s][p]['trial']==1], axis = 0)
                _fb = d[s][p]['fb']['r']
                fb_AA[s][p] = np.mean(_fb[idx_trial, 0][d[s][p]['trial']==0], axis = 0)
                fb_BA[s][p] = np.mean(_fb[idx_trial, 0][d[s][p]['trial']==1], axis = 0)
                fb_AB[s][p] = np.mean(_fb[idx_trial, 1][d[s][p]['trial']==0], axis = 0)
                fb_BB[s][p] = np.mean(_fb[idx_trial, 1][d[s][p]['trial']==1], axis = 0)
            r_A[s][p] = [d[s][p]['mean_a/layer-0'], d[s][p]['mean_a/layer-1']]
            r_B[s][p] = [d[s][p]['mean_b/layer-0'], d[s][p]['mean_b/layer-1']]
            r_B_minus_A[s][p] = [r_B[s][p][k]-r_A[s][p][k] for k in range(2)]
            peak_B_minus_A[s][p] = [trial_duration*peak(r_B_minus_A[s][p][k],p) for k in range(2)]
            peak_B_minus_A_p[s][0,i] = peak_B_minus_A[s][p][0]
            peak_B_minus_A_p[s][1,i] = peak_B_minus_A[s][p][1]
        p_acc[s] = np.percentile(acc[s], q = [5, 50, 95], axis = 1)

    s = 'isi'
    peak_B_minus_A_isi = np.empty((2, len(isi), 30))
    for j,duration in enumerate(isi):
        _time = np.arange(-int(np.floor(duration/dt)) +int(np.floor(stimulus_duration/dt)), int(np.floor(duration/dt))) * dt
        idx = _time >= 0
        d[s][duration] = np.load(f'{activity_path(s)}/{model_name["isi"](duration)}/activity/{model_name["isi"](duration)}_.npz')
        r_A[s][duration] = [d[s][duration]['mean_a/layer-0'], d[s][duration]['mean_a/layer-1']]
        r_B[s][duration] = [d[s][duration]['mean_b/layer-0'], d[s][duration]['mean_b/layer-1']]
        r_B_minus_A[s][duration] = [r_B[s][duration][k]-r_A[s][duration][k] for k in range(2)]
        peak_B_minus_A[s][duration] = [duration*peak(r_B_minus_A[s][duration][k],0.8) for k in range(2)]
        peak_B_minus_A_isi[0,j] = peak_B_minus_A['isi'][duration][0]
        peak_B_minus_A_isi[1,j] = peak_B_minus_A['isi'][duration][1]

    idx_p  = np.where(ps == 0.8)[0][0]
    idx = np.where(np.isfinite(r_B_minus_A['p'][0.8][1]))
    idx_i = reduce(np.intersect1d, [idx[1][idx[0] == i] for i in range(30)])
    print('Number of remaining instance:', len(idx_i))

    # -------------------------------
    # Display
    # -------------------------------

    f = plt.figure(figsize = figsize)
    gs = f.add_gridspec(len(hs), len(ws), height_ratios = hs, hspace = hspace/np.mean(hs), width_ratios = ws, wspace = wspace/np.mean(ws), left = _ws[0]/np.sum(_ws), right = 1.0-_ws[-1]/np.sum(_ws), bottom = _hs[0]/np.sum(_hs), top = 1.0-_hs[-1]/np.sum(_hs))
    
    ax_A = letter('A',plot_model)(f, gs[0,0], f'{model_path}/sensory_frontal_trained.png', scale = 1.5)
    ax_B = letter('B',plot_one_trial)(f, gs[0,1:], d['p'][0.8], dt = 1e-2, first_trial = 0, last_trial = 19, i = args.i, trial_duration = trial_duration, stimulus_duration = stimulus_duration, layer = 'layer-1', ylabel = 'Firing rate\n (Frontal)', sep_ei = False)
    ax_C = letter('C', imshow_confusion)(f, gs[1,0], confusion['p'][idx_p,idx_i], names = ['X', 'Y'])
    ax_D = letter('D',plot_mean_trial_out)(f, gs[1,1], [out_AA['p'][0.8][:,idx_i], out_BA['p'][0.8][:,idx_i]], [out_AB['p'][0.8][:,idx_i], out_BB['p'][0.8][:, idx_i]], dt = 1e-2, trial_duration = trial_duration, stimulus_duration = stimulus_duration, names = ['Input X', 'Input Y'])
    ax_E = letter('E',plot_mean_trial_out)(f, gs[1,2], [fb_AA['p'][0.8][:,idx_i], fb_BA['p'][0.8][:,idx_i]], [fb_AB['p'][0.8][:,idx_i], fb_BB['p'][0.8][:, idx_i]], dt = 1e-2, trial_duration = trial_duration, stimulus_duration = stimulus_duration, names = ['Input X', 'Input Y'], ylabel = 'Feedback', sharey = ax_D[1])
    ax_F = letter('F',plot_multiple_mean_trial)(f, gs[2,0], [r_A['p2'][0.8][1], r_A['p'][0.8][1][:,idx_i]], [r_B['p2'][0.8][1], r_B['p'][0.8][1][:,idx_i]], dt = 1e-2, time = time, names = ['Passive', 'Active'], linestyle = ['--', 'solid'])
    ax_G = letter('G',plot_multiple_mean_B_minus_A)(f, gs[2,1], [r_B_minus_A['p2'][0.8][1], r_B_minus_A['p'][0.8][1][:,idx_i]], dt = 1e-2, trial_duration = trial_duration, stimulus_duration = stimulus_duration, ylim =  (-0.1, 1.8), names = ['Passive', 'Active'])
    #ax_H = letter('H',violinplot)(f, gs[2,2], [peak_B_minus_A_p['p2'][1,idx_p,idx_i], peak_B_minus_A_p['p'][1,idx_p,idx_i]], names = [f'Passive', f'Active'], xlabel = '', ylabel = f'Firing rate\n difference (Y-X)', ylim = (-0.1, 1.2), sort = True, pd = 'all')
    ax_H = letter('H',violinplot)(f, gs[2,2], [peak_B_minus_A_p['p2'][0,idx_p,idx_i], peak_B_minus_A_p['p'][0,idx_p,idx_i], peak_B_minus_A_p['p2'][1,idx_p,idx_i], peak_B_minus_A_p['p'][1,idx_p,idx_i]], names = [f'Sensory\nPassive', f'Sensory\nActive', f'Frontal\nPassive', f'Frontal\nActive'], xlabel = '', ylabel = f'Firing rate\n difference (Y-X)', ylim = (-0.1, 1.2), sort = False, pd = [(0,1), (2,3), [(a,b) for a in [0,1] for b in [2,3]]])
    ax_I = letter('I', plot_percentile_bar)(f, gs[3,0], 1-ps, peak_B_minus_A_p['p'][1], xlabel = '$p_Y$', ylabel = 'Firing rate\n difference (Y-X)', intercept = True, xticks = ps2)
    ax_J = letter('J', plot_percentile_bar)(f, gs[3,1], isi, peak_B_minus_A_isi[1], xlabel = 'Interstimulus interval (s)', ylabel = 'Firing rate\n difference (Y-X)', intercept = True, xticks = isi)
    ax_K = letter('K', plot_percentile_bar)(f, gs[3,2], total_gain, total_amplification_gain, xlabel = 'Gain x Connectivity', ylabel = 'Amplification', intercept = True, xticks = ps2[::2], loc = 'bottom right')

    f.savefig(f'{figure_path}/figure6.png', dpi = 200)
    

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate Figure 2 of manuscript corresponding to goal 1')
    parser.add_argument('--i', metavar='I', type = int, nargs=1, default = [0])
    parser.add_argument('--redo', action='store_true')
    args = parser.parse_args()
    main(args)
