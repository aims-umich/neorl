#---------------------------------------------------------------------------
# OFGS: Optimization Framework with Guiding Surrogates (standalone use)
# NSGA-III on DTLZ2 (3 objectives) with an OFGS surrogate: in every generation OFGS evaluates
# only a share of the population with the real fitness function and predicts the rest with a
# neural network. The share starts at r_start and decreases as the surrogate becomes accurate.
#---------------------------------------------------------------------------
import numpy as np
from neorl import NSGAIII, OFGS
from neorl.benchmarks.dtlz import DTLZ2   #Multi-objective benchmark

#parameters
NOBJ = 3   #number of objectives to optimize
nx = 7
lambda_ = 30
ngen = 6
problem = DTLZ2(n_var=nx, n_obj=NOBJ)
dtlz2 = problem.evaluate                #objective function: x (nx,) -> (NOBJ,)

#Setup the parameter space
BOUNDS={}
for i in range(1,nx+1):
    BOUNDS['x'+str(i)]=['float', 0, 1]

#setup the surrogate: cold start from the optimizer's first population, a 30-point permanent
#test set (global accuracy), a small neural network retrained every 30 new population points.
#The output transformation and the periodic input features are shown with their default values:
#every objective is modeled through sign(u)*log10(1 + |u|/s), u = y - c, with c = 0 and s fitted
#to the initial data; sinusoidal input features are added when a periodogram test detects a
#periodic dependence on an input (DTLZ2 has none)
surrogate = OFGS(fit_func=dtlz2, mode='min', bounds=BOUNDS, Ngen=ngen,
                 init_args={'separate_initialization': False, 'perma_test_size': 30},
                 model_args={'model_type': 'Neural-Network', 'hidden_layers': [16, 16], 'max_epochs': 50,
                             'min_retrain_size': 30,
                             'output_transformation': 'automatic',   #'automatic', 'sign_log' or 'none'
                             'output_transform_target_iqr': 2.0,     #target range / IQR of the transformed data
                             'output_transform_center': 'zero'},     #'zero', 'median' or 'low'
                 periodic_args={'periodic_features': True, 'periodic_max_per_input': 2,
                                'periodic_k_min': 4.0, 'periodic_k_max': 32.0},
                 ncores=1, seed=1, verbose=0)

#setup and evolute NSGA-III; every generation is evaluated through the surrogate
nsgaiii = NSGAIII(mode='min', bounds=BOUNDS, fit=dtlz2, lambda_=lambda_, mutpb=0.35, cxmode='blend', cxpb=0.65,
                  ncores=1, p=12, sorting='log', seed=1, surrogate_model=surrogate)
x_best, y_best, es_hist = nsgaiii.evolute(ngen=ngen, verbose=0)

n_individuals = lambda_ * (ngen + 1)   #initial population + ngen generations
print('------------------------ OFGS Summary --------------------------')
print('Individuals evaluated by the optimizer:', n_individuals)
print('Real fitness evaluations by OFGS:', dict(surrogate.real_eval_count))
print('Real evaluations per generation:', surrogate.dynamic_run_per_gen_history)
print('Real-evaluation ratio r per retraining:', [round(row[-1], 3) for row in surrogate.r_history])
print('Output transformation scale s per objective:', np.round(surrogate.output_scale, 4).tolist())
print('Periodic features added (input index, periods over the bounds):', surrogate.periodic_pairs)
print('Pareto front size of the last population:', len(es_hist['global_fitness']))
print('----------------------------------------------------------------')
