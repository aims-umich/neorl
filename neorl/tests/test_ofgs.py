from neorl import NSGAIII, OFGS
from neorl.benchmarks.dtlz import DTLZ2   #Multi-objective benchmark

def test_ofgs():

    #parameters
    NOBJ = 3   #number of objectives to optimize
    nx = 7
    lambda_ = 30
    ngen = 4
    problem = DTLZ2(n_var=nx, n_obj=NOBJ)
    dtlz2 = problem.evaluate                #objective function

    #Setup the parameter space
    BOUNDS={}
    for i in range(1,nx+1):
        BOUNDS['x'+str(i)]=['float', 0, 1]

    #surrogate with its own fitness evaluations (standalone use), cold start from the first population
    for model_args in [{'model_type': 'Neural-Network', 'hidden_layers': [16, 16], 'max_epochs': 30,
                        'min_retrain_size': 30},
                       {'model_type': 'Radial-Basis-Functions', 'min_retrain_size': 30}]:
        surrogate = OFGS(fit_func=dtlz2, mode='min', bounds=BOUNDS, Ngen=ngen,
                         init_args={'separate_initialization': False, 'perma_test_size': 30},
                         model_args=model_args, adap_samp_args={'N_candidates': 2000},
                         ncores=1, seed=1, verbose=0)
        nsgaiii = NSGAIII(mode='min', bounds=BOUNDS, fit=dtlz2, lambda_=lambda_, mutpb=0.35, cxmode='blend',
                          cxpb=0.65, ncores=1, p=12, sorting='log', seed=1, surrogate_model=surrogate)
        x_best, y_best, es_hist = nsgaiii.evolute(ngen=ngen, verbose=0)

        #one surrogate generation per optimizer generation (+ the initial population); after the first
        #generation only a share of each population is evaluated with the real fitness function
        assert surrogate.generation == ngen + 1
        counts = surrogate.real_eval_count
        assert counts['initial'] == lambda_ and counts['perma_test'] == 30
        assert 0 < counts['optimization'] + counts['adaptive'] < lambda_ * ngen
        assert len(es_hist['global_fitness']) > 0
