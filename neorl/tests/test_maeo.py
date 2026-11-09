import numpy as np
from neorl import MAEO
from neorl.benchmarks.dtlz import DTLZ2   #Multi-objective benchmark
from neorl.multi.tools import nondominated_fronts, hypervolume_nd

def test_maeo():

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
               {'type': 'NSGAII', 'cxmode': 'cx2point', 'cxpb': 0.5, 'mutpb': 0.45},
               {'type': 'NSGAIII', 'cxmode': 'blend', 'cxpb': 0.65, 'mutpb': 0.35},
               {'type': 'NSGAIII', 'cxmode': 'cx2point', 'cxpb': 0.8, 'mutpb': 0.15}]

    #setup and evolute MAEO: 4 cycles of 3 generations (migration after cycles 1 and 2, last cycle merged)
    maeo = MAEO(mode='min', bounds=BOUNDS, fit=dtlz2, optimizers=islands, gen_per_cycle=3, n_obj=NOBJ,
                lambda_=20, ncores=1, seed=1)
    x_final, y_final, maeo_hist = maeo.evolute(max_cycles=4, conv_help=0.25, verbose=False)

    #every evaluated point is recorded; island sizes change by migration; the last cycle has one island
    sizes = maeo_hist['island_size_history']
    assert maeo_hist['total_real_evaluations'] == 20 * len(islands) + 3 * sum(sum(row) for row in sizes)
    assert len(sizes) == 4 and sum(s > 0 for s in sizes[-1]) == 1
    y_final = np.array(y_final)
    assert y_final.shape == (len(x_final), NOBJ)
    front = y_final[nondominated_fronts(y_final, 'min')[0]]
    assert hypervolume_nd(front.tolist(), [1.1] * NOBJ, mode='min') > 0
