import numpy as np
import os, sys, argparse
from tqdm import tqdm

import matplotlib.pyplot as plt
from figures.plots import letter, get_figsize, plot_percentile_bar
from utils.graphics import scatter_pca, scatter_pca2, violinplot_corr, plot_ellipses

from scipy.stats import pearsonr, ttest_ind, ttest_1samp
from utils.analysis import average_per_trial, convexhull_ellipse_fit
from sklearn.decomposition import PCA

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
    n_instance = 30

    time = np.arange(-int(np.floor(trial_duration/dt)) +int(np.floor(stimulus_duration/dt)), int(np.floor(trial_duration/dt))) * dt
    idx = time >= 0

    delta_threshold = 1e-1
    components = [(0,1)]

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
    activity_path  = lambda s: f'{os.environ.get("DATA_PATH")}/hierarchical-2-layers-trained-2-excfb-vary-{s}-dil10'
    pca_path  = f'{os.environ.get("DATA_PATH")}/pca'
    os.makedirs(pca_path, exist_ok=True)
    model_path = f'{os.environ.get("FIG_PATH")}/model'
    figure_path = f'{os.environ.get("FIG_PATH")}/paper'
    os.makedirs(figure_path, exist_ok=True)
    debug_path = f'{os.environ.get("TMP_PATH")}/debug'
    os.makedirs(debug_path, exist_ok=True)
    model_name = {
        'gain': lambda g,p: f'2_layers_seed_0_oneforeach_random_delay_0_p_0.80_n_100_ratio_g_1.000_g_layer_{g:.2f}_p_conn_layer_{p:.2f}',
        'p': lambda p:  f'2_layers_seed_0_n_in_2_oneforeach_random_delay_0_p_{p:.2f}_n_100_ratio_g_1.000_rls_g_layer_0.100_g_in_1.000_g_fb_2.000_alpha_1.0e-06',
        'isi': lambda d: f'2_layers_seed_0_n_in_2_oneforeach_random_delay_0_p_0.80_trial_duration_{d:.2f}_n_100_ratio_g_1.000_rls_g_layer_0.100_g_in_1.000_g_fb_2.000_alpha_1.0e-06_g_layer_0.10_p_conn_layer_1.00',
    }
    
    # -------------------------------
    # Prepare data
    # -------------------------------

    ps = np.linspace(0.1, 0.9, 9) # np.linspace(0.1, 1, 10)[:-1]
    gains = np.linspace(0.1, 1, 10)
    isi = np.arange(1.0, 5.5, 0.5)
    d = {k: {} for k in model_name.keys()}

    s = 'p'
    for p in ps:
        d[s][p] = np.load(f'{activity_path(s)}/{model_name["p"](p)}/activity/{model_name["p"](p)}_.npz')

    idx_A = np.concatenate([np.repeat((1-d['p'][p]['trial'])>0, 200) for p in ps])
    idx_B = np.concatenate([np.repeat(d['p'][p]['trial']>0, 200) for p in ps])
    idx_T = np.concatenate([np.arange(20000)>=10000 for p in ps])
    idx_T12 = np.concatenate([(np.arange(n_trial*np.int64(np.rint(trial_duration/dt)))%np.rint(trial_duration/dt))<np.int64(np.rint(trial_duration/dt))/2 for p in ps])

    _ps = np.repeat(ps, 20000)
    #_AB = np.take_along_axis(np.array(['B', 'A']), np.int64(idx_A), axis = 0) # rename A,B -> X,Y
    _AB = np.take_along_axis(np.array(['Y', 'X']), np.int64(idx_A), axis = 0)

    files = [f'{pca_path}/pca_ps_active_ch.npz']
    if not np.all([os.path.exists(f) for f in files]) or args.redo:
        C = []
        ev = []
        ellipseA = []
        ellipseB = []
        for j,k in enumerate(range(1,2)):
            C.append([])
            ev.append([])
            ellipseA.append([])
            ellipseB.append([])
            for i in tqdm(range(n_instance)):
                pca = PCA(n_components=80)
                X = np.concatenate([d['p'][p][f'res/layer-{k:d}'][200:,:80,i] for p in ps], axis = 0)
                C[-1].append(pca.fit_transform(X))
                ev[-1].append(pca.explained_variance_ratio_)
                lA = []
                lB = []
                for p in ps:
                    CA_x, CA_y = C[-1][-1][(_ps == p) & idx_A & idx_T & idx_T12,components[j][0]], C[-1][-1][(_ps == p) & idx_A & idx_T & idx_T12,components[j][1]]
                    lA.append(convexhull_ellipse_fit(CA_x, CA_y, savefail = f'{debug_path}/A_{p:.1f}_{i:d}.npz'))
                    CB_x, CB_y = C[-1][-1][(_ps == p) & idx_B & idx_T & idx_T12,components[j][0]], C[-1][-1][(_ps == p) & idx_B & idx_T & idx_T12,components[j][1]]
                    lB.append(convexhull_ellipse_fit(CB_x, CB_y, savefail = f'{debug_path}/B_{p:.1f}_{i:d}.npz'))
                ellipseA[-1].append(lA)
                ellipseB[-1].append(lB)
        C = np.array(C)
        ev = np.array(ev)
        ellipseA = np.array(ellipseA)
        ellipseB = np.array(ellipseB)
        np.savez(files[0], C = C, ev = ev, ellipseA = ellipseA, ellipseB = ellipseB)
    else:
        file = np.load(files[0], allow_pickle = True)
        C = file['C']
        ev = file['ev']
        ellipseA = file['ellipseA']
        ellipseB = file['ellipseB']

    s = 'isi'
    for duration in isi:
        d[s][duration] = np.load(f'{activity_path(s)}/{model_name["isi"](duration)}/activity/{model_name["isi"](duration)}_.npz')

    idx_A2 = np.concatenate([np.repeat((1-d['isi'][duration]['trial'])>0, np.int64(np.rint(duration/dt))) for duration in isi])
    idx_B2 = np.concatenate([np.repeat(d['isi'][duration]['trial']>0, np.int64(np.rint(duration/dt))) for duration in isi])
    idx_T2 = np.concatenate([np.arange(n_trial*np.int64(np.rint(duration/dt)))>=n_trial*np.int64(np.rint(duration/dt))/2 for duration in isi])
    idx_T22 = np.concatenate([(np.arange(n_trial*np.int64(np.rint(duration/dt)))%np.rint(duration/dt))<np.int64(np.rint(trial_duration/dt))/2 for duration in isi])
    _isi = np.concatenate([np.repeat(duration, n_trial*np.int64(np.rint(duration/dt))) for duration in isi])
    #_AB2 = np.take_along_axis(np.array(['B', 'A']), np.int64(idx_A2), axis = 0) # rename A,B -> X,Y
    _AB2 = np.take_along_axis(np.array(['Y', 'X']), np.int64(idx_A2), axis = 0)
    idx_A2bis = np.concatenate([d[s][duration]['readout_relu'][np.int64(np.rint(duration/dt)):,0]>d[s][duration]['readout_relu'][np.int64(np.rint(duration/dt)):,1] for duration in isi], axis = 0)
    idx_B2bis = np.concatenate([d[s][duration]['readout_relu'][np.int64(np.rint(duration/dt)):,1]>d[s][duration]['readout_relu'][np.int64(np.rint(duration/dt)):,0] for duration in isi], axis = 0)

    files = [f'{pca_path}/pca_isi_active_ch.npz']
    if not np.all([os.path.exists(f) for f in files]) or args.redo:
        C2 = []
        ev2 = []
        ellipseA2 = []
        ellipseB2 = []
        for j,k in enumerate(range(1,2)):
            C2.append([])
            ev2.append([])
            ellipseA2.append([])
            ellipseB2.append([])
            for i in tqdm(range(n_instance)):
                pca = PCA(n_components=80)
                X = np.concatenate([d['isi'][duration][f'res/layer-{k:d}'][np.int64(np.rint(duration/dt)):,:80,i] for duration in isi], axis = 0)
                C2[-1].append(pca.fit_transform(X))
                ev2[-1].append(pca.explained_variance_ratio_)
                lA = []
                lB = []
                for duration in isi:
                    CA_x, CA_y = C2[-1][-1][(_isi == duration) & idx_A2 & idx_T2 & idx_T22 & idx_A2bis[:,i],components[j][0]], C2[-1][-1][(_isi == duration) & idx_A2 & idx_T2 & idx_T22 & idx_A2bis[:,i],components[j][1]]
                    lA.append(convexhull_ellipse_fit(CA_x, CA_y, savefail = f'{debug_path}/isi_A_{duration:.1f}_{i:d}.npz'))
                    CB_x, CB_y = C2[-1][-1][(_isi == duration) & idx_B2 & idx_T2 & idx_T22 & idx_B2bis[:,i],components[j][0]], C2[-1][-1][(_isi == duration) & idx_B2 & idx_T2 & idx_T22 & idx_B2bis[:,i],components[j][1]]
                    lB.append(convexhull_ellipse_fit(CB_x, CB_y, savefail = f'{debug_path}/isi_B_{duration:.1f}_{i:d}.npz'))
                ellipseA2[-1].append(lA)
                ellipseB2[-1].append(lB)
        C2 = np.array(C2)
        ev2 = np.array(ev2)
        ellipseA2 = np.array(ellipseA2)
        ellipseB2 = np.array(ellipseB2)
        np.savez(files[0], C = C2, ev = ev2, ellipseA = ellipseA2, ellipseB = ellipseB2)
    else:
        file = np.load(files[0])
        C2 = file['C']
        ev2 = file['ev']
        ellipseA2 = file['ellipseA']
        ellipseB2 = file['ellipseB']

    # ----------------------------
    # Display
    # -------------------------------
    
    flip = 1 if np.mean(C[0][args.i][idx_T, components[0][1]][_AB[idx_T] == 'A']) > np.mean(C[0][args.i][idx_T, components[0][1]][_AB[idx_T] == 'B']) else -1
    f = plt.figure(figsize = figsize)
    gs = f.add_gridspec(len(hs), len(ws), height_ratios = hs, hspace = hspace/np.mean(hs), width_ratios = ws, wspace = wspace/np.mean(ws), left = _ws[0]/np.sum(_ws), right = 1.0-_ws[-1]/np.sum(_ws), bottom = _hs[0]/np.sum(_hs), top = 1.0-_hs[-1]/np.sum(_hs))
    ax_A = letter('A',scatter_pca2)(f, gs[0,0], C[0][args.i][idx_T], _AB[idx_T], ev[0][args.i], components[0][0], components[0][1], c = ['0.0', 'C3'], flip = [1, flip])
    ax_B = letter('B',scatter_pca)(f, gs[0,1], C[0][args.i][idx_T], _ps[idx_T], ev[0][args.i], components[0][0], components[0][1], clabel = '$p_X$', cticks = ps, flip = [1, flip], sharex = ax_A, sharey = ax_A)
    ax_C = letter('C',plot_ellipses)(f, gs[0,2], ellipseA[0], ellipseB[0], ps, i = args.i, clabel = '$p_X$', xlabel = f'PC{components[0][0]+1:d} ({ev[0][0][components[0][0]]:.2%})', ylabel = f'PC{components[0][1]+1:d} ({ev[0][0][components[0][1]]:.2%})', flip = [1, flip], sharex = ax_A, sharey = ax_A)
    ax_F = letter('D', plot_percentile_bar)(f, gs[1,0], ps, np.abs(ellipseA[0,:,:,2].T-ellipseB[0,:,:,2].T), xlabel = '$p_X$', ylabel = 'Angle between X and Y', intercept = True, xticks = ps)#, ylim = (-0.1, 1.1))
    ax_D = letter('E', plot_percentile_bar)(f, gs[1,1], ps, ellipseA[0,:,:,3].T, xlabel = '$p_X$', ylabel = 'Semi-major axe of X', intercept = True, xticks = ps)
    ax_E = letter('F', plot_percentile_bar)(f, gs[1,2], 1-ps[::-1], ellipseB[0,:,::-1,3].T, xlabel = '$p_Y$', ylabel = 'Semi-major axe of Y', intercept = True, xticks = ps, sharey = ax_D)

    ax_G = letter('G',scatter_pca2)(f, gs[2,0], C2[0][args.i][idx_T2], _AB2[idx_T2], ev2[0][0], components[0][0], components[0][1], c = ['0.0', 'C3'], flip = [1, flip], sharex = ax_A, sharey = ax_A)
    ax_H = letter('H',scatter_pca)(f, gs[2,1], C2[0][args.i][idx_T2], _isi[idx_T2], ev2[0][0], components[0][0], components[0][1], clabel = 'Interstimulus interval (s)', cticks = isi, flip = [1, flip], sharex = ax_A, sharey = ax_A)
    ax_I = letter('I',plot_ellipses)(f, gs[2,2], ellipseA2[0], ellipseB2[0], isi, i = args.i, clabel = 'Interstimulus interval (s)', xlabel = f'PC{components[0][0]+1:d} ({ev2[0][0][components[0][0]]:.2%})', ylabel = f'PC{components[0][1]+1:d} ({ev2[0][0][components[0][1]]:.2%})', flip = [1, flip])#, sharex = ax_A, sharey = ax_A)
    ax_L = letter('J', plot_percentile_bar)(f, gs[3,0], isi, np.abs(ellipseA2[0,:,:,2].T-ellipseB2[0,:,:,2].T), xlabel = 'Interstimulus interval (s)', ylabel = 'Angle between X and Y', intercept = True, xticks = isi, sharey = ax_F)
    ax_J = letter('K', plot_percentile_bar)(f, gs[3,1], isi, ellipseA2[0,:,:,3].T, xlabel = 'Interstimulus interval (s)', ylabel = 'Semi-major axe of X', intercept = True, xticks = isi, sharey = ax_D)
    ax_K = letter('L', plot_percentile_bar)(f, gs[3,2], isi, ellipseB2[0,:,:,3].T, xlabel = 'Interstimulus interval (s)', ylabel = 'Semi-major axe of Y', intercept = True, xticks = isi, sharey = ax_D)

    f.savefig(f'{figure_path}/figure8.png', dpi = 200)
    

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate Figure 2 of manuscript corresponding to goal 1')
    parser.add_argument('--redo', action='store_true')
    parser.add_argument('--i', metavar='I', type = int, default = -1)
    args = parser.parse_args()
    main(args)
