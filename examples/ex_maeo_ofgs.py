#---------------------------------------------------------------------------
# MAEO + OFGS: islands with guiding surrogates
# Four islands (2 NSGA-II, 2 NSGA-III) on DTLZ2 (3 objectives), each with its own OFGS surrogate
# (RBF, neural network, RBF, Gaussian process). MAEO runs all real fitness evaluations in one
# pool (ask/tell), gives all surrogates one common permanent test set, migrates only individuals
# with real fitness values and shares their data with the surrogate of the receiving island.
#---------------------------------------------------------------------------
import numpy as np
from neorl import MAEO, OFGS
from neorl.benchmarks.dtlz import DTLZ2   #Multi-objective benchmark

#parameters
NOBJ = 3   #number of objectives to optimize
nx = 7
problem = DTLZ2(n_var=nx, n_obj=NOBJ)
dtlz2 = problem.evaluate                #objective function: x (nx,) -> (NOBJ,)

#Setup the parameter space
BOUNDS={}
for i in range(1,nx+1):
    BOUNDS['x'+str(i)]=['float', 0, 1]

islands = [{'type': 'NSGAII', 'cxmode': 'blend', 'cxpb': 0.65, 'mutpb': 0.35},
           {'type': 'NSGAII', 'cxmode': 'cx2point', 'cxpb': 0.5, 'mutpb': 0.45},
           {'type': 'NSGAIII', 'cxmode': 'blend', 'cxpb': 0.65, 'mutpb': 0.35},
           {'type': 'NSGAIII', 'cxmode': 'cx2point', 'cxpb': 0.8, 'mutpb': 0.15}]

#one OFGS per island, used through ask/tell by MAEO: no fitness function needed here (fit_func=None),
#cold start from the island's first population. Every model uses the default output transformation
#(signed log, scale fitted to the initial data); the neural network also searches for periodic input
#features (default periodic_args); the RBF and GP islands do not use them
models = [{'model_type': 'Radial-Basis-Functions', 'min_retrain_size': 20},
          {'model_type': 'Neural-Network', 'hidden_layers': [16, 16], 'max_epochs': 30, 'min_retrain_size': 20},
          {'model_type': 'Radial-Basis-Functions', 'min_retrain_size': 20},
          {'model_type': 'Gaussian-Process', 'min_retrain_size': 20, 'n_restarts_optimizer': 0}]
surrogates = [OFGS(fit_func=None, mode='min', bounds=BOUNDS, Ngen=8, model_args=m,
                   init_args={'separate_initialization': False},
                   seed=i + 1, verbose=0)
              for i, m in enumerate(models)]

maeo = MAEO(mode='min', bounds=BOUNDS, fit=dtlz2, optimizers=islands, gen_per_cycle=2, n_obj=NOBJ,
            lambda_=20, ncores=1, seed=1, surrogate_models=surrogates)
maeo.run_joint_perma_test(30)   #one 30-point permanent test set for all surrogates, evaluated once
x_final, y_final, maeo_hist = maeo.evolute(max_cycles=4, conv_help=0.25, verbose=True)

#individuals recorded per generation: label 0 = surrogate prediction, 1 = real evaluation, 2 = reused real value
labels = np.bincount([rec['label'] for rec in maeo_hist['local_pop']], minlength=3)
print('------------------------ MAEO + OFGS Summary --------------------------')
print('Individuals evaluated by the islands:', len(maeo_hist['local_pop']))
print('Predicted / real / reused real values:', labels.tolist())
print('Real fitness evaluations (incl. the test set):', maeo_hist['total_real_evaluations'])
print('Real data points shared with each surrogate:',
      [sum(row[2] for row in sm.shared_data_history) for sm in surrogates])
print('Periodic features of the neural-network island (input index, periods):', surrogates[1].periodic_pairs)
print('Final population size:', len(y_final))
print('-----------------------------------------------------------------------')
