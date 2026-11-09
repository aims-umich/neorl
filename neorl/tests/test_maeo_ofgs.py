import numpy as np
from neorl import MAEO, OFGS
from neorl.benchmarks.dtlz import DTLZ2   #Multi-objective benchmark

def test_maeo_ofgs():

    #parameters
    NOBJ = 3   #number of objectives to optimize
    nx = 7
    problem = DTLZ2(n_var=nx, n_obj=NOBJ)
    dtlz2 = problem.evaluate                #objective function

    #Setup the parameter space
    BOUNDS={}
    for i in range(1,nx+1):
        BOUNDS['x'+str(i)]=['float', 0, 1]

    islands = [{'type': 'NSGAII', 'cxmode': 'blend', 'cxpb': 0.65, 'mutpb': 0.35},
               {'type': 'NSGAIII', 'cxmode': 'cx2point', 'cxpb': 0.8, 'mutpb': 0.15},
               {'type': 'NSGAII', 'cxmode': 'cx2point', 'cxpb': 0.5, 'mutpb': 0.45}]

    #one OFGS per island (ask/tell through MAEO, no fitness function of its own); the third island has none
    models = [{'model_type': 'Radial-Basis-Functions', 'min_retrain_size': 16},
              {'model_type': 'Neural-Network', 'hidden_layers': [16, 16], 'max_epochs': 20, 'min_retrain_size': 16}]
    surrogates = [OFGS(fit_func=None, mode='min', bounds=BOUNDS, Ngen=6, model_args=m,
                       init_args={'separate_initialization': False}, adap_samp_args={'N_candidates': 2000},
                       seed=i + 1, verbose=0) for i, m in enumerate(models)] + [None]

    maeo = MAEO(mode='min', bounds=BOUNDS, fit=dtlz2, optimizers=islands, gen_per_cycle=2, n_obj=NOBJ,
                lambda_=16, ncores=1, seed=1, surrogate_models=surrogates)
    X_test, y_test = maeo.run_joint_perma_test(20)
    x_final, y_final, maeo_hist = maeo.evolute(max_cycles=3, conv_help=0.34, verbose=False)

    #the joint test set is used by every surrogate and not evaluated again
    for sm in surrogates[:2]:
        assert sm.perma_test_set == X_test and sm.real_eval_count['perma_test'] == 0
    #predicted and real individuals are labelled; all real evaluations are made by MAEO
    labels = np.bincount([rec['label'] for rec in maeo_hist['local_pop']], minlength=3)
    assert labels[0] > 0 and labels[1] > 0
    assert maeo_hist['total_real_evaluations'] == len(maeo_hist['fitness_eval_history']) + len(X_test)
    assert len(y_final) == len(x_final) > 0
