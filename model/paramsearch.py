import copy
import sys
import operator


from functools import reduce
from itertools import product

import numpy as np

def extract_base_name(base_params, names):
    l = []
    for k,v in names.items():
        for name in v:
            if name == 'alpha':
                print(v)
                sys.exit(0)
            if isinstance(name, tuple):
                if len(name) == 2:
                    if not name[1] is None:
                        l.append(f'{name[0]}_{{:{name[1]}}}'.format(base_params[k][name[0]]))
                    else:
                        value = base_params[k][name[0]]
                        if isinstance(value, bool):
                            if value:
                                l.append(f'{name[0]}')
                            else:
                                l.append(f'no_{name[0]}')
                        else:
                            l.append(f'{value}')
                elif len(name) == 3:
                    l.append(f'{name[1]}_{{:{name[2]}}}'.format(base_params[k][name[0]][name[1]]))
                else:
                    l.append(f'{name[3]}_{{:{name[2]}}}'.format(base_params[k][name[0]][name[1]]))
            else:
                l.append(f'{name}_{base_params[k][name]}')
    return '_'.join(l)


def vary_one_param(base_params, **params):
    for k,v in params.items():  # model_params: variants params
        for k2,v2 in v.items():  # (k2) variant param: (v2) variant values
            if isinstance(k2, str):
                for v3 in v2:  # for value (v3) in variant values (v2)
                    p = copy.deepcopy(base_params)
                    p[k][k2] = v3
                    yield p,k2,v3
            else:
                it = product(*v2)
                for _p in it:
                    p = copy.deepcopy(base_params)
                    for k3,v3 in zip(k2,_p):
                        p[k][k3] = v3
                    yield p,k2,_p


def param_grid(param_spaces, base_params):
    axes = sorted(param_spaces.keys())
    grid = np.meshgrid(*[param_spaces[axis] for axis in axes])
    grid = {axes[i]: g.flatten() for i, g in enumerate(grid)}
    n_trials = grid[axes[0]].shape[0]
    for i in range(n_trials):
        all_params = copy.deepcopy(base_params)
        for ax in axes:
            for key_path in find_path_to(ax, all_params):
                set_by_path(all_params, key_path, grid[ax][i])
        yield all_params, {ax: grid[ax][i] for ax in axes}


def find_path_to(key, obj, path=None):
    if path is None:
        path = []
    if hasattr(obj, "items"):
        for k, v in obj.items():
            curr_path = path + [k]
            if k == key:
                yield curr_path
            elif isinstance(v, dict):
                for r in find_path_to(key, v, curr_path):
                    yield r
    elif hasattr(obj, "__iter__"):
        for i, sub_obj in enumerate(obj):
            curr_path = path + [i]
            if isinstance(sub_obj, dict):
                for r in find_path_to(key, sub_obj, curr_path):
                    yield r


def get_by_path(obj, path):
    # https://stackoverflow.com/questions/14692690/access-nested-dictionary-items-via-a-list-of-keys
    return reduce(operator.getitem, path, obj)


def set_by_path(obj, path, value):
    get_by_path(obj, path[:-1])[path[-1]] = value
