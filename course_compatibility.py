"""Compare the authentic course baseline once supplied; never fake parity."""
import numpy as np
from aco import run_aco

def compare_course(course_runner, dist, seeds=(0, 1, 2), n_iter=1000):
    details=[]
    for seed in seeds:
        expected=course_runner(dist=dist,seed=seed,n_iter=n_iter)
        actual=run_aco(dist,'AS',seed,n_iter)
        details.append({'seed':seed,'same_best_length':bool(actual['best_len']==expected['best_len']),
                        'same_best_history':bool(np.array_equal(actual['hist_best'],expected['hist_best']))})
    return {'all_match':all(x['same_best_length'] and x['same_best_history'] for x in details),'details':details}
