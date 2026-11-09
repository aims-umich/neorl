#---------------------------------------------------------------------------
# MAEO: Multi-objective Animorphic Ensemble Optimization (islands with migration)
# Four islands (2 NSGA-II, 2 NSGA-III with different settings) on DTLZ2 with 3 objectives.
# MAEO evaluates the points of all islands in one parallel pool (ncores) every generation;
# between cycles, individuals migrate between islands and island sizes change.
# Small problem: runs in a few seconds and checks that MAEO works after installation.
#---------------------------------------------------------------------------
import numpy as np
from neorl import MAEO
from neorl.benchmarks.dtlz import DTLZ2   #Multi-objective benchmark
from neorl.multi.tools import nondominated_fronts, hypervolume_nd

#parameters
NOBJ = 3   #number of objectives to optimize
nx = 7
problem = DTLZ2(n_var=nx, n_obj=NOBJ)
dtlz2 = problem.evaluate                #objective function: x (nx,) -> (NOBJ,)

#Setup the parameter space
BOUNDS={}
for i in range(1,nx+1):
    BOUNDS['x'+str(i)]=['float', 0, 1]

#one specification per island: the algorithm type and its own arguments
#(MAEO sets mode, bounds, fit, lambda_, ncores and seed)
islands = [{'type': 'NSGAII', 'cxmode': 'blend', 'cxpb': 0.65, 'mutpb': 0.35},
           {'type': 'NSGAII', 'cxmode': 'cx2point', 'cxpb': 0.5, 'mutpb': 0.45},
           {'type': 'NSGAIII', 'cxmode': 'blend', 'cxpb': 0.65, 'mutpb': 0.35},
           {'type': 'NSGAIII', 'cxmode': 'cx2point', 'cxpb': 0.8, 'mutpb': 0.15}]

#setup and evolute MAEO: 5 cycles of 5 generations, the last cycle (20 %) merges all islands
#into the best one (convergence help phase)
maeo = MAEO(mode='min', bounds=BOUNDS, fit=dtlz2, optimizers=islands, gen_per_cycle=5, n_obj=NOBJ,
            lambda_=30, ncores=1, seed=1)
x_final, y_final, maeo_hist = maeo.evolute(max_cycles=5, conv_help=0.2, verbose=True)

#Pareto front of the final population and its hypervolume (reference point 1.1 per objective;
#the optimal DTLZ2 front gives 1.1**3 - pi/6 = 0.8074)
y_final = np.array(y_final)
front = y_final[nondominated_fronts(y_final, 'min')[0]]
hv = hypervolume_nd(front.tolist(), [1.1] * NOBJ, mode='min')
print('------------------------ MAEO Summary --------------------------')
print('Real fitness evaluations:', maeo_hist['total_real_evaluations'])
print('Island sizes per cycle:', maeo_hist['island_size_history'])
print('Final population / Pareto front size: {} / {}'.format(len(y_final), len(front)))
print('Hypervolume of the final Pareto front: {:.4f}'.format(hv))
print('----------------------------------------------------------------')
