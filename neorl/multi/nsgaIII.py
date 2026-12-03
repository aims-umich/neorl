#    This file is part of NEORL.

#    Copyright (c) 2021 Exelon Corporation and MIT Nuclear Science and Engineering
#    NEORL is free software: you can redistribute it and/or modify
#    it under the terms of the MIT LICENSE

#    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
#    SOFTWARE.

# -*- coding: utf-8 -*-
#"""
#Created on Tues May 24 19:37:04 2022
#
#@author: Paul
#  The following implementation of NSGA-III is adapted to NEORL
#  from DEAP implementation: https://github.com/DEAP/deap/blob/master/deap/tools/emo.py#L15 
#"""

import random
import numpy as np
from collections import defaultdict
import copy
import joblib
from neorl.evolu.crossover import cxES2point, cxESBlend
from neorl.evolu.discrete import encode_grid_to_discrete, decode_discrete_to_grid
from neorl.utils.seeding import set_neorl_seed

from neorl.evolu.es import ES
from itertools import chain
from neorl.multi.tools import sortNondominated, sortLogNondominated, find_extreme_points, find_intercepts, associate_to_niche, niching, uniform_reference_points, pop_to_arrays
from neorl.utils.tools import get_population_nsga

class NSGAIII(ES):
    r"""
    Parallel Fast Non-dominated Sorting Gentic Algorithm - III
    
    Only the seleciton operator differ from classical GA implementation. Hence, we choose create a subclass
    of ES implementation

    :param mode: (str) problem type, either ``min`` for minimization problem or ``max`` for maximization
    :param bounds: (dict) input parameter type and lower/upper bounds in dictionary form. Example: ``bounds={'x1': ['int', 1, 4], 'x2': ['float', 0.1, 0.8], 'x3': ['float', 2.2, 6.2]}``
    :param lambda\_: (int) total number of individuals in the population. Use Combination(M + p - 1, p) for nicely spaced points on the pareto front.
    :param cxmode: (str): the crossover mode, either 'cx2point' or 'blend'
    :param alpha: (float) Extent of the blending between [0,1], the blend crossover randomly selects a child in the range [x1-alpha(x2-x1), x2+alpha(x2-x1)] (Only used for cxmode='blend')
    :param cxpb: (float) population crossover probability between [0,1]
    :param mutpb: (float) population mutation probability between [0,1] 
    :param smin: (float): minimum bound for the strategy vector
    :param smax: (float): maximum bound for the strategy vector
    :param ncores: (int) number of parallel processors
    :param seed: (int) random seed for sampling
    
    NSGA-III specific parameters:

    :param sorting: (str) sorting type, ``standard`` or ``log``. The latter should be faster and is used as default.#Paul
    :param: p: (int) number of divisions along each objective for the reference points. The number of reference points is Combination(M + p - 1, p), where M is the number of objective
    :param ref_points: (list) of user inputs reference points. If none the reference points are generated uniformly on the hyperplane intersecting each axis at 1.
    """
    def __init__ (self, mode, bounds, fit, lambda_=60, cxmode='cx2point', 
                  alpha=0.5, cxpb=0.6, mutpb=0.3, smin=0.01, smax=0.5, clip=True, ncores=1, seed=None, p = 4,ref_points = None,sorting = 'log', surrogate_model=None, **kwargs):  
        
        set_neorl_seed(seed)
        super().__init__(mode = mode, bounds = bounds, fit = fit, lambda_=lambda_, mu=lambda_, cxmode=cxmode, 
                  alpha=alpha, cxpb=cxpb, mutpb=mutpb, smin=smin, smax=smax, clip=clip, ncores=ncores, seed=seed)
        # new hyper-parameters #Paul
        self.sorting = sorting
        #NSGA-III specific
        self.p = p
        self.ref_points = ref_points
        # Optional surrogate model (an object with evolute(X) -> fitness (N, NOBJ), original sense, e.g. OFGS);
        # can also be given to evolute()
        self.surrogate_model = surrogate_model
        # ask/tell state: initial population set (``_started``), individuals waiting for tell() (``_pending``)
        self._started = False
        self._pending = None
        def fitness_wrapper(*args, **kwargs):
            fitness = fit(*args, **kwargs) 
            if isinstance(fitness,np.ndarray):
                if mode == 'max':
                    return fitness
                elif mode == 'min':
                    return -fitness
            elif isinstance(fitness,list):
                if mode == 'max':
                    return np.array(fitness)
                elif mode == 'min':
                    return -np.array(fitness)
            else:
                if mode == 'max':
                    return np.array([fitness])
                elif mode == 'min':
                    return -np.array([fitness])
        self.fit=fitness_wrapper   
    def fit_worker(self, x):
        #"""
        #Evaluates fitness of an individual.
        #"""
        
        
        #mir-grid
        if self.grid_flag:
            #decode the individual back to the int/float/grid mixed space
            x=decode_discrete_to_grid(x,self.orig_bounds,self.bounds_map) 
                    
        fitness = self.fit(x)
        return fitness
        
    def select(self,pop, k, ref_points, nd='standard', best_point=None,
             worst_point=None, extreme_points=None):
        """
        Implementation of NSGA-III selection

        :param pop: (dict) A list of pop to select from.
        :param k: (int) The number of pop to select.
        :param ref_points: (list) Reference points to use for niching.
        :param nd: (str) Specify the non-dominated algorithm to use: 'standard' or 'log'.
        :param best_point: (list) Best point found at previous generation. If not provided
            find the best point only from current pop.
        :param worst_point: (list) Worst point found at previous generation. If not provided
            find the worst point only from current pop.
        :param extreme_points: (list) Extreme points found at previous generation. If not provided
            find the extreme points only from current pop.
        :Returns best_dict: (dict) next population in dictionary structure
        
        """
        if nd == "standard":
            pareto_fronts = sortNondominated(pop, k)
        elif nd == 'log':
            pareto_fronts = sortLogNondominated(pop, k)
        else:
            raise Exception("NSGA3: The choice of non-dominated sorting "
                            "method '{0}' is invalid.".format(nd))
        # Extract fitnesses as a np array in the nd-sort order
        # Use * -1 to tackle always as a minimization problem. Necessary here as well
        fitnesses = np.array([ind[1][2] for f in pareto_fronts for ind in f])
        fitnesses *= -1
        # Get best and worst point of population, contrary to pymoo
        # we don't use memory
        if best_point is not None and worst_point is not None:
            best_point = np.min(np.concatenate((fitnesses, best_point), axis=0), axis=0)
            worst_point = np.max(np.concatenate((fitnesses, worst_point), axis=0), axis=0)
        else:
            best_point = np.min(fitnesses, axis=0)
            worst_point = np.max(fitnesses, axis=0)

        extreme_points = find_extreme_points(fitnesses, best_point, extreme_points)
        front_worst = np.max(fitnesses[:sum(len(f) for f in pareto_fronts), :], axis=0)
        intercepts = find_intercepts(extreme_points, best_point, worst_point, front_worst)
        niches, dist = associate_to_niche(fitnesses, ref_points, best_point, intercepts)
        
        # Get counts per niche for individuals in all front but the last
        niche_counts = np.zeros(len(ref_points), dtype=np.int64)
        index, counts = np.unique(niches[:-len(pareto_fronts[-1])], return_counts=True)
        niche_counts[index] = counts

        # Choose individuals from all fronts but the last
        chosen = list(chain(*pareto_fronts[:-1]))

        # Use niching to select the remaining individuals
        sel_count = len(chosen)
        n = k - sel_count
        selected = niching(pareto_fronts[-1], n, niches[sel_count:], dist[sel_count:], niche_counts)
        chosen.extend(selected)
        # re-cast into a dictionary to comply with NEORL 
        best_dict=defaultdict(list)
        index=0
        for key in chosen:
            best_dict[index] = key[1]
            index+=1
        
        return best_dict
    def GenOffspring(self, pop):
        #"""
        # 
        #This function generates the offspring by applying crossover, mutation **or** reproduction. 
        #The sum of both probabilities self.cxpb and self.mutpb must be in [0,1]
        #The reproduction probability is 1 - cxpb - mutpb
        #The new offspring goes for fitness evaluation
        
        #Inputs:
        #    pop (dict): population in dictionary structure
        #Returns:
        #    offspring (dict): new modified population in dictionary structure    
        #"""
        
        
        pop_indices=list(range(0,len(pop)))
        offspring = defaultdict(list)
        for i in range(self.lambda_):
            rn = random.random()
            #------------------------------
            # Crossover
            #------------------------------
            if rn < self.cxpb:            
                index1, index2 = random.sample(pop_indices,2)
                if self.cxmode.strip() =='cx2point':
                    ind1, ind2, strat1, strat2 = cxES2point(ind1=list(pop[index1][0]),ind2=list(pop[index2][0]), 
                                                            strat1=list(pop[index1][1]),strat2=list(pop[index2][1]))
                elif self.cxmode.strip() == 'blend':
                    ind1, ind2, strat1, strat2=cxESBlend(ind1=list(pop[index1][0]), ind2=list(pop[index2][0]), 
                                                                         strat1=list(pop[index1][1]),strat2=list(pop[index2][1]),
                                                                         alpha=self.alpha)
                else:
                    raise ValueError('--error: the cxmode selected (`{}`) is not available in ES, either choose `cx2point` or `blend`'.format(self.cxmode))
                
                ind1=self.ensure_bounds(ind1)
                ind2=self.ensure_bounds(ind2)
                
                ind1=self.ensure_discrete(ind1)  #check discrete variables after crossover
                ind2=self.ensure_discrete(ind2)  #check discrete variables after crossover
                
                offspring[i + len(pop)].append(ind1)
                offspring[i + len(pop)].append(strat1)
                #print('crossover is done for sample {} between {} and {}'.format(i,index1,index2))
            #------------------------------
            # Mutation
            #------------------------------
            elif rn < self.cxpb + self.mutpb:  # Apply mutation
                index = random.choice(pop_indices)
                ind, strat=self.mutES(ind=list(pop[index][0]), strat=list(pop[index][1]))
                offspring[i + len(pop)].append(ind)
                offspring[i + len(pop)].append(strat)
                #print('mutation is done for sample {} based on {}'.format(i,index))
            #------------------------------
            # Reproduction from population
            #------------------------------
            else:                         
                index=random.choice(pop_indices)
                pop[index][0]=self.ensure_discrete(pop[index][0])
                offspring[i + len(pop)].append(pop[index][0])
                offspring[i + len(pop)].append(pop[index][1])
                #print('reproduction is done for sample {} based on {}'.format(i,index))
                
        if self.clip:
            for item in offspring:
                offspring[item][1]=list(np.clip(offspring[item][1], self.smin, self.smax))
        
        return offspring
               
    def _decode(self, x):
        #"""Internal individual -> original variable space (grid/discrete variables decoded)."""
        return decode_discrete_to_grid(x, self.orig_bounds, self.bounds_map) if self.grid_flag else list(x)

    def _evaluate(self, pop):
        #"""
        #Append the fitness (internal sign: negated for ``min``) to every individual of pop ({key: [ind, strategy]}),
        #with the surrogate model if one is set, else with fit (serial, or parallel with ncores).
        #"""
        keys = list(pop.keys())
        if self.surrogate_model is not None:
            # surrogate_model.evolute: list (N, NDIM) -> (N, NOBJ), original sense
            F = np.asarray(self.surrogate_model.evolute([self._decode(pop[k][0]) for k in keys]), dtype=float)
            for k, f in zip(keys, F):
                pop[k].append(-f if self.mode == 'min' else f)
        elif self.ncores > 1:
            with joblib.Parallel(n_jobs=self.ncores) as parallel:
                fitness=parallel(joblib.delayed(self.fit_worker)(pop[k][0]) for k in keys)
            for k, f in zip(keys, fitness):
                pop[k].append(f)
        else: #serial calcs
            for k in keys:
                pop[k].append(self.fit_worker(pop[k][0]))

    def _start(self, pop):
        #"""Evaluated initial population -> current population; resets the history and the best trackers."""
        self.population = pop
        self._started = True
        self.es_hist={}
        self.es_hist['mean_strategy']=[]
        self.best_scores=[]
        self.best_indvs=[]
        nobj = len(next(iter(pop.values()))[2])
        self.y_opt=[-np.inf for i in range(nobj)]#Paul
        self.x_opt=[[] for i in range(nobj)]
        if nobj == 1:
            print("--warning: length of output is 1, the sorting method is changed to ``standard``.")
            self.sorting = "standard"
        # generate reference points
        if self.ref_points is None:
            self.ref_points = uniform_reference_points(nobj = nobj, p = self.p)

    def _next_generation(self, offspring):
        #"""Evaluated offspring + current population -> selection of the next population and bookkeeping."""
        # Select the next generation population
        offspring.update(self.population) # concatenate offspring and parents dictionnaries
        self.population = copy.deepcopy(self.select(pop=offspring, k=self.mu, ref_points = self.ref_points, nd = self.sorting))
        if self.RLmode:  #perform RL informed ES
            self.population=self.mix_population(self.population)
            
        #Paul many changes: simply provide the pareto front (add a layer of calculation)
        if self.sorting == "standard":#Paul
            pareto_front = sortNondominated(self.population, len(self.population))[0]
        elif self.sorting == 'log':
            pareto_front = sortLogNondominated(self.population, len(self.population))[0]  
        inds_par, rwd_par=[i[1][0] for i in pareto_front], [i[1][2] for i in pareto_front]
        self.best_scores.append(rwd_par)
        if self.grid_flag:
            temp_indvs = []
            for count,elem in enumerate(inds_par):
                temp_indvs.append(decode_discrete_to_grid(elem,self.orig_bounds,self.bounds_map))
            self.best_indvs.append(temp_indvs)
        else:
            self.best_indvs.append(inds_par)
        
        for fitn in range(len(np.min(rwd_par,axis=0))):
            if self.mode == 'min':
                if  - np.min(rwd_par,axis=0)[fitn] > self.y_opt[fitn]:
                    self.y_opt[fitn] = np.min(rwd_par,axis=0)[fitn]
                    self.x_opt[fitn]=copy.deepcopy(inds_par[np.argmin(rwd_par,axis=0)[fitn]])
            elif self.mode == 'max':
                if  np.min(rwd_par,axis=0)[fitn] > self.y_opt[fitn]:
                    self.y_opt[fitn] = np.min(rwd_par,axis=0)[fitn]
                    self.x_opt[fitn]=copy.deepcopy(inds_par[np.argmin(rwd_par,axis=0)[fitn]])
        #--mir
        if self.mode=='min':#Paul
            self.y_opt_correct=[- x for x in self.y_opt]
        else:
            self.y_opt_correct=self.y_opt

        #mir-grid
        if self.grid_flag:
            self.x_opt_correct = []
            for count,elem in enumerate([inds_par[x] for x in np.argmin(rwd_par,axis=0)]):
                self.x_opt_correct.append(decode_discrete_to_grid(elem,self.orig_bounds,self.bounds_map))#self>x_opt
        else:
            self.x_opt_correct=[inds_par[x] for x in np.argmin(rwd_par,axis=0)]#inds_par#self.x_opt
        
        mean_strategy=[np.mean(self.population[i][1]) for i in self.population]
        self.es_hist['mean_strategy'].append(np.mean(mean_strategy))
        self._front = (inds_par, rwd_par, mean_strategy)  # last Pareto front, for evolute()

    def evolute(self, ngen, x0=None, verbose=False, surrogate_model=None):
        """
        This function evolutes the NSGA-III algorithm for number of generations.
        
        :param ngen: (int) number of generations to evolute
        :param x0: (list of lists) the initial position of the swarm particles
        :param verbose: (bool) print statistics to screen
        :param surrogate_model: (object) optional surrogate model with ``evolute(X)`` -> fitness (N, NOBJ) in the original sense (e.g. OFGS); overrides the constructor value
        
        :return: (tuple) (best individual, best fitness, and a list of fitness history)
        """
        if surrogate_model is not None:
            self.surrogate_model = surrogate_model
        if self.surrogate_model is not None and not hasattr(self.surrogate_model, 'evolute'):
            raise AttributeError("surrogate_model must have an 'evolute' method (e.g. an OFGS object)")
        if x0:    
            assert len(x0) == self.lambda_, '--error: the length of x0 ({}) (initial population) must equal to the size of lambda ({})'.format(len(x0), self.lambda_)
            pop=self.init_pop(x0=x0, verbose=verbose, evaluate=False)
        else:
            pop=self.init_pop(verbose=verbose, evaluate=False)
        self._evaluate(pop)
        self._start(pop)
        # Begin the evolution process
        for gen in range(1, ngen + 1):
            # Vary the population and generate new offspring, evaluate them, select the next population
            offspring = self.GenOffspring(pop=self.population)
            self._evaluate(offspring)
            self._next_generation(offspring)
            inds_par, rwd_par, mean_strategy = self._front
            if verbose:
                print('##############################################################################')
                print('NSGA-III step {}/{}, CX={}, MUT={}, MU={}, LAMBDA={}, Ncores={}'.format(gen*self.lambda_,ngen*self.lambda_, np.round(self.cxpb,2), np.round(self.mutpb,2), self.mu, self.lambda_, self.ncores))
                print('##############################################################################')
                print('Statistics for generation {}'.format(gen))
                print('Best Fitness:', np.min(rwd_par,axis=0) if self.mode == 'max' else -np.min(rwd_par,axis=0))
                print('Best Individual(s):', self.x_opt_correct)
                print('Length of the pareto front / length of the population: {} / {}'.format(len(inds_par),len(self.population)))
                print('Max Strategy:', np.round(np.max(mean_strategy),3))
                print('Min Strategy:', np.round(np.min(mean_strategy),3))
                print('Average Strategy:', np.round(np.mean(mean_strategy),3))
                print('##############################################################################')
        if verbose:#Paul
            print('------------------------ NSGA-III Summary --------------------------')
            print('Best fitness (y) found:', self.y_opt_correct)
            print('Best individual (x) found:', self.x_opt_correct)
            print('--------------------------------------------------------------') 

        #---update final logger
        self.es_hist['last_pop'] = get_population_nsga(self.population,mode = self.mode)
        if self.mode == 'min':
            self.es_hist['global_fitness'] = [- x for x in rwd_par]
            self.best_scores=[-np.array(item) for item in self.best_scores]
        else:
            self.es_hist['global_fitness'] = rwd_par # pareto of last population
        self.es_hist['global_pop'] = inds_par
        self.es_hist['local_fitness'] = self.best_scores # full history of pareto front
        self.es_hist['local_pop'] = self.best_indvs
        
        return self.x_opt_correct, self.y_opt_correct, self.es_hist

    #---------------------------------------------------------------------------
    # Ask/tell interface: the caller evaluates the points (e.g. MAEO); evolute() is not used
    #---------------------------------------------------------------------------
    def ask(self):
        """
        Points to evaluate next. First call (no population yet, see ``warm_start``): a random initial
        population of lambda_ individuals. Later calls: the offspring of the current population.

        :return: (list of lists) points in the original variable space, shape (lambda_, NDIM)
        """
        if self._pending is not None:
            raise RuntimeError("tell() must be called before the next ask().")
        self._pending = self.GenOffspring(pop=self.population) if self._started else self.init_pop(evaluate=False)
        return [self._decode(self._pending[k][0]) for k in self._pending]

    def tell(self, fitness_values):
        """
        Fitness of the points of the last ``ask`` (same order, original sense, not negated). Completes the
        generation: the first call sets the initial population, later calls select the next population.

        :param fitness_values: (list of lists or np.ndarray) shape (lambda_, NOBJ)
        """
        if self._pending is None:
            raise RuntimeError("ask() must be called before tell().")
        if len(fitness_values) != len(self._pending):
            raise ValueError("tell: received {} fitness values but {} were asked.".format(len(fitness_values), len(self._pending)))
        F = np.asarray(fitness_values, dtype=float).reshape(len(self._pending), -1)  # (N, NOBJ)
        pop, self._pending = self._pending, None
        for k, f in zip(pop, F):
            pop[k].append(-f if self.mode == 'min' else f)
        if self._started:
            self._next_generation(pop)
        else:
            self._start(pop)

    def warm_start(self, x0, y0):
        """
        Start from a population with known fitness (no evaluation), e.g. after a migration in MAEO; continue
        with ``ask``/``tell``. Strategy vectors are drawn as in ``evolute(x0=...)``.

        :param x0: (list of lists) shape (lambda_, NDIM), original variable space
        :param y0: (list of lists or np.ndarray) shape (lambda_, NOBJ), original sense
        """
        assert len(x0) == self.lambda_, '--error: the length of x0 ({}) (initial population) must equal to the size of lambda ({})'.format(len(x0), self.lambda_)
        self._started = False
        self._pending = self.init_pop(x0=[list(x) for x in x0], evaluate=False)
        self.tell(y0)

    def get_population(self, encoded=False):
        """
        Current population as arrays.

        :param encoded: (bool) ``False``: X in the original variable space; with integer or grid variables an
            object array (integer variables as int, grid variables as their grid values). ``True``: X in the
            internal numeric space (grid variables as integer indices 0 .. n-1), float array
        :return: X (np.ndarray) shape (N, NDIM); F (np.ndarray) shape (N, NOBJ), original sense
        """
        X, F = pop_to_arrays(self.population, self.mode)
        X = np.asarray(X, dtype=float)
        if not encoded and 'int' in self.datatype:  # int or grid (grid is encoded as int)
            rows = [self._decode([int(round(v)) if t == 'int' else v for v, t in zip(x, self.datatype)])
                    for x in X.tolist()]
            X = np.empty((len(rows), self.nx), dtype=object)
            for i, row in enumerate(rows):
                X[i, :] = row
        return X, F
