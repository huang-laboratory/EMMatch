import numpy as np


def init_iteration_params(cycle, args):
    cutoff_score = args.cutoff_score1 if cycle < args.max_cycle/2 else args.cutoff_score2
    
    ldps_dens_tmp = np.copy(args.ldps_dens)
    
    return cutoff_score, ldps_dens_tmp

