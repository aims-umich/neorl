import time
import math
import random
import joblib
import numpy as np
from neorl.multi.nsgaII import NSGAII
from neorl.multi.nsgaIII import NSGAIII
from neorl.utils.seeding import set_neorl_seed
from neorl.evolu.discrete import encode_grid_to_discrete, decode_discrete_to_grid, encode_grid_indv_to_discrete
from neorl.multi.tools import nondominated_fronts, ind_performance_metric, hypervolume_nd, multinomial_sample, binomial_sample
# pymoo islands are not part of v30:
# from PyMoo_Wrappers_v2 import SPEA2Wrapper, SMSEMOAWrapper, CTAEAWrapper, AGEMOEA2Wrapper, RVEAWrapper, MOEADWrapper
    
class MAEO:
    # Island algorithms: 'type' of an optimizer specification -> NEORL class (ask/tell interface)
    OPTIMIZER_TYPES = {'NSGAII': NSGAII, 'NSGAIII': NSGAIII}
    # pymoo islands are not part of v30:
    # 'SPEA2': SPEA2Wrapper, 'SMSEMOA': SMSEMOAWrapper, 'AGEMOEA2': AGEMOEA2Wrapper, 'CTAEA': CTAEAWrapper,
    # 'RVEA': RVEAWrapper, 'MOEAD': MOEADWrapper
    # Arguments set by MAEO for every island; not allowed in an optimizer specification
    MAEO_SET_ARGS = {'mode', 'bounds', 'fit', 'lambda_', 'ncores', 'seed'}

    def __init__(self, bounds, fit, optimizers, gen_per_cycle, n_obj, ncores=1,
                 mode="min", seed=None, lambda_=25, surrogate_models=None, **kwargs):
        """
        Parameters
        ----------
        bounds : dict
            NEORL bounds, e.g. {'x1': ['float', 0.0, 1.0], ...}.
        fit : callable
            Fitness function x (NDIM,) -> objectives (NOBJ,), original sense. Evaluated by MAEO only.
        optimizers : list of dict
            One specification per island: {'type': 'NSGAII' or 'NSGAIII', <arguments of that NEORL class>}, e.g.
            {'type': 'NSGAII', 'cxmode': 'blend', 'cxpb': 0.65, 'mutpb': 0.35}. MAEO sets mode, bounds, fit,
            lambda_, ncores and seed. NSGA-III: p defaults by n_obj (12, 6, 3, 2 for n_obj <= 3, 5, 8, more).
        gen_per_cycle : int
            Generations per cycle (between migrations).
        n_obj : int
            Number of objectives.
        ncores : int
            Parallel workers for the fitness evaluations (one flat pool over all islands per generation).
        mode : str
            "min" or "max".
        seed : int or None
            Seeds NEORL's global random streams once at the start of evolute() (set_neorl_seed); islands are
            created with seed=None, so recreating them does not reseed.
        lambda_ : int
            Initial population size of every island.
        surrogate_models : list or None
            One entry per island (same order as optimizers): an OFGS object used through ask()/tell()
            (init_args['separate_initialization']=False; fit_func may be None), or None for an island without
            surrogate. Each OFGS starts cold from its island's first population. Real evaluations of all islands
            are made by MAEO (the ncores argument of OFGS is not used here). Optional: run_joint_perma_test(n) before evolute() gives all OFGS the same
            permanent test set.
        """
        self.bounds = bounds
        self.fit = fit
        self.gen_per_cycle = gen_per_cycle
        self.ncores = ncores
        self.mode = mode.lower()  # "min" or "max"
        self.seed = seed
        self.lambda_ = lambda_  # Initial population size
        self.kwargs = kwargs
        self.n_obj = n_obj

        # Optimizer specifications, one per island (island ID = position + 1)
        self.optimizers = [dict(spec) for spec in optimizers]
        for idx, spec in enumerate(self.optimizers):
            if spec.get('type') not in self.OPTIMIZER_TYPES:
                raise ValueError(f"optimizers[{idx}]: 'type' must be one of {sorted(self.OPTIMIZER_TYPES)} "
                                 f"(got {spec.get('type')!r})")
            fixed = self.MAEO_SET_ARGS & set(spec)
            if fixed:
                raise ValueError(f"optimizers[{idx}]: {sorted(fixed)} are set by MAEO and cannot be given")

        # Surrogate models, keyed by 1-based island ID (None entries dropped)
        if surrogate_models is not None:
            if len(surrogate_models) != len(self.optimizers):
                raise ValueError(f"surrogate_models length ({len(surrogate_models)}) must equal the number of "
                                 f"optimizers ({len(self.optimizers)}); use None for islands without surrogate.")
            for idx, sm in enumerate(surrogate_models):
                if sm is not None and not all(hasattr(sm, m) for m in ('ask', 'tell', 'set_perma_test',
                                                                       'add_real_data')):
                    raise TypeError(f"surrogate_models[{idx}] must be an OFGS object (ask, tell, set_perma_test, "
                                    f"add_real_data) or None (got {type(sm).__name__}).")
        self.surrogate_models = {i + 1: sm for i, sm in enumerate(surrogate_models or []) if sm is not None}
        self.perma_test = None  # {'X': (n, NDIM), 'y': (n, NOUT)} after run_joint_perma_test()

        # Variable space: grid variables are encoded as integer indices 0 .. n-1 (NEORL convention, as in ES).
        # MAEO works internally in this encoded, all-numeric space (populations, real-value records, migration)
        # and decodes points where they reach the user (warm_start of the islands, surrogates, results).
        self.grid_flag = any(b[0] == 'grid' for b in self.bounds.values())
        self.enc_bounds, self.bounds_map = (encode_grid_to_discrete(self.bounds) if self.grid_flag
                                            else (self.bounds, {}))
        self.int_mask = [b[0] == 'int' for b in self.enc_bounds.values()]  # (NDIM,) int or grid variable

        # Real values known to MAEO (from its own evaluations), keyed by tuple(encoded x):
        #   real_outputs:    all fitness outputs, (NOUT,), as returned by fit
        #   real_objectives: objectives as the islands see them, (NOBJ,), for individuals labelled real
        # An individual [x, f] is real when real_objectives[tuple(x)] == f (only real individuals migrate).
        self.real_outputs = {}
        self.real_objectives = {}

        # Initialize populations and tracking variables
        self.populations = []
        self.optimizer_instances = []  # Store instances to maintain state
        self.island_populations = []  # Store current populations for each island
        self.cumulative_history = []  # Island populations evaluated in each generation
        self.fitness_eval_history = []  # Real fitness function evaluations
        self.hv_history = []  # Store hypervolume history for each island
        self.theta_history = [] # Migration phase indicator
        self.phi_history = [] # Migration phase indicator
        self.window_size = 5  # Moving HV average window, if used
        self.reference_point = None

    def create_optimizer_instances(self, lambda_list=None, existing_island_ids=None):
        """
        Create the island optimizers from their specifications (self.optimizers) with population sizes
        lambda_list and persistent island IDs (existing_island_ids: 1-based IDs of the surviving islands;
        None: all islands 1 .. len(self.optimizers)).
        """
        if existing_island_ids is None:
            existing_island_ids = list(range(1, len(self.optimizers) + 1))
        if lambda_list is None:
            lambda_list = [self.lambda_] * len(existing_island_ids)

        instances = []
        for island_id, lambda_val in zip(existing_island_ids, lambda_list):
            spec = dict(self.optimizers[island_id - 1])
            cls = self.OPTIMIZER_TYPES[spec.pop('type')]
            if cls is NSGAIII and 'p' not in spec:
                spec['p'] = 12 if self.n_obj <= 3 else 6 if self.n_obj <= 5 else 3 if self.n_obj <= 8 else 2
            # ncores=1: MAEO evaluates the fitness; seed=None: NEORL streams are seeded once in evolute()
            algo = cls(mode=self.mode, bounds=self.bounds, fit=self.fit, lambda_=lambda_val,
                       ncores=1, seed=None, **spec)
            algo.island_id = island_id
            instances.append(algo)
        return instances

    # Island populations are pairs of arrays (X, F): X shape (N, NDIM), F shape (N, NOBJ), original sense,
    # one row per individual.

    def _encode(self, x):
        """Point in the original variable space -> encoded numeric point (list of floats; grid values as indices)."""
        if self.grid_flag:
            x = encode_grid_indv_to_discrete(list(x), self.bounds, self.bounds_map)
        return [float(v) for v in x]

    def _decode(self, x):
        """Encoded numeric point -> original variable space (int variables as int, grid variables as grid values)."""
        x = [int(round(v)) if is_int else float(v) for v, is_int in zip(x, self.int_mask)]
        return decode_discrete_to_grid(x, self.bounds, self.bounds_map) if self.grid_flag else x

    def _island_population(self, optimizer):
        """Current population of an island: (X (N, NDIM) encoded, F (N, NOBJ) original sense), float arrays."""
        X, F = optimizer.get_population(encoded=True)
        return np.asarray(X, dtype=float), np.asarray(F, dtype=float)

    def _real_mask(self, population):
        """Boolean array (N,): individuals of (X, F) that carry the real objective values of their x."""
        X, F = population
        return np.array([self.real_objectives.get(tuple(x)) == f for x, f in zip(X.tolist(), F.tolist())],
                        dtype=bool)

    def _share_real_data(self, island_id, points):
        """
        Give the real outputs of points (list of encoded x) to the island's surrogate (training pool, points in the
        original variable space); returns n added.
        """
        sm = self.surrogate_models.get(island_id)
        keys = [tuple(x) for x in points if tuple(x) in self.real_outputs]
        if sm is None or not keys:
            return 0
        return sm.add_real_data([self._decode(k) for k in keys], [self.real_outputs[k] for k in keys])

    def run_joint_perma_test(self, n):
        """
        Common permanent test set for all island surrogates: n points sampled uniformly at random within the
        bounds (generator seeded with the MAEO seed), evaluated in MAEO's pool (ncores) and inserted into every
        OFGS with set_perma_test(); their own perma_test_size is ignored. Call before evolute().

        Returns
        -------
        X : list of lists, shape (n, NDIM); y : list of lists, shape (n, NOUT)
        """
        if not self.surrogate_models:
            raise ValueError("run_joint_perma_test() needs at least one surrogate model (surrogate_models); "
                             "without surrogates the test set would be evaluated for nothing.")
        rng = np.random.default_rng(self.seed)
        X = []  # sampled in the encoded space (grid variables uniform over their indices), stored decoded
        for _ in range(int(n)):
            x = []
            for var_type, lo, hi in self.enc_bounds.values():
                x.append(int(rng.integers(lo, hi + 1)) if var_type == 'int' else float(rng.uniform(lo, hi)))
            X.append(self._decode(x))
        y = self._parallel_evaluate(X, self.ncores)
        for sm in self.surrogate_models.values():
            sm.set_perma_test(X, y)
        self.perma_test = {'X': X, 'y': y}
        return X, y

    def extract_pareto_front(self, population):
        """Non-dominated individuals of the population (X, F), as (X, F) (NEORL sorting)."""
        X, F = population
        if len(F) == 0:
            return X, F
        front = nondominated_fronts(F, self.mode)[0]
        return X[front], F[front]
    
    def calculate_hypervolume(self, pareto_front, reference_point):
        """Hypervolume of the front (X, F) against reference_point."""
        if len(pareto_front[1]) == 0 or reference_point is None:
            return 0.0
        return hypervolume_nd(pareto_front[1].tolist(), reference_point, self.mode)
    
    def update_reference_point(self, all_populations):
        """Set reference nadir point using worst discovered objectives from cumulative history"""
        
        #Uncomment this block if you want to set the reference once from first cycle data 
        #if self.reference_point is not None:
        #    return self.reference_point
        
        # Use all fitness values from cumulative history
        all_fitness = []
        
        # Extract fitness values from cumulative history
        for record in self.cumulative_history:
            all_fitness.append(record['fitness'])
        
        # If no history yet, fall back to current populations
        if not all_fitness:
            for pop in all_populations:
                all_fitness.extend(pop[1].tolist())
        
        if not all_fitness:
            return None
        
        all_fitness = np.array(all_fitness)
        
        if self.mode == "min":
            # For minimization: nadir point is worst (maximum) in each objective
            reference = np.max(all_fitness, axis=0)
        else:
            # For maximization: nadir point is worst (minimum) in each objective
            reference = np.min(all_fitness, axis=0)
        
        # Update reference point with worst discovered objectives
        self.reference_point = reference.copy()
        return self.reference_point

    def migration_phase_diagnostics(self, g_normalized, h_i, alpha):
        """Calculate and store migration matrix diagnostics (theta and phi indicators)."""
        
        I = len(self.populations)  # Number of islands
        N_i = np.array([len(pop[1]) for pop in self.populations])  # Population sizes
        M = np.zeros((I, I))
        
        # Calculate g_alpha
        g_alpha = g_normalized ** alpha
        sum_g_alpha = np.sum(g_alpha)
        
        for j in range(I):
            for i in range(I):
                if N_i[i] > 0:
                    # Kronecker delta
                    delta_ij = 1.0 if i == j else 0.0
                    
                    # OPTIMIZATION: The binomial sum equals the expected value
                    # E[X/n] for X ~ Binomial(n, p) is simply p
                    # So: sum_{k=0}^{N_i} (k/N_i * C(N_i, k) * h_i^k * (1-h_i)^(N_i-k)) = h_i[i]
                    expected_migration_rate = h_i[i]
                    
                    # Calculate M_{j,i}
                    if sum_g_alpha > 0:
                        M[j, i] = delta_ij + (g_alpha[j] / sum_g_alpha - delta_ij) * expected_migration_rate
                    else:
                        M[j, i] = delta_ij
                else:
                    # If N_i = 0
                    M[j, i] = 1.0 / I
        
        # Calculate theta and phi indicators
        try:
            eigenvalues = np.linalg.eigvals(M)
            eigenvalues_sorted = np.sort(np.abs(eigenvalues))[::-1]
            
            # theta = 1/lambda_2 (second largest eigenvalue)
            if len(eigenvalues_sorted) > 1 and eigenvalues_sorted[1] > 1e-10:
                theta = 1.0 / eigenvalues_sorted[1]
            else:
                theta = np.inf
            
            # phi = (I - tr(M)) / (I - 1)
            trace_M = np.trace(M)
            if I > 1:
                phi = (I - trace_M) / (I - 1)
            else:
                phi = 0.0
        except:
            # Fallback if eigenvalue computation fails
            theta = np.inf
            phi = 0.0
        
        # Append to history
        self.theta_history.append(theta)
        self.phi_history.append(phi)
        
        return M, theta, phi
    
    def select_individuals_to_migrate(self, population, num_to_remove):
        """
        Select the num_to_remove worst individuals of population (X, F) (performance score) to migrate.
        Returns (remaining, migrants), both (X, F); remaining keeps the population order.
        """
        X, F = population
        n = len(F)
        # Cap num_to_remove to leave at least one individual
        num_to_remove = min(num_to_remove, n - 1)
        if num_to_remove <= 0:
            return (X, F), (X[:0], F[:0])
        
        try:
            performance_scores = ind_performance_metric(F, self.mode)
            # Sort by performance (higher is better); worst performers migrate
            selected = np.argsort(-performance_scores)[-num_to_remove:]
        except Exception:
            # Fallback: random selection if performance metric fails
            indices = list(range(n))
            random.shuffle(indices)
            selected = np.array(indices[:num_to_remove], dtype=int)
        
        keep = np.ones(n, dtype=bool)
        keep[selected] = False
        return (X[keep], F[keep]), (X[selected], F[selected])

    def calculate_migration_parameters(self, hypervolume_improvements, previous_hypervolumes, cycle, max_cycles):
        """Calculate migration parameters from hypervolume improvements"""
        hv_impr = np.asarray(hypervolume_improvements, dtype=float)
        prev = np.asarray(previous_hypervolumes, dtype=float)

        n = hv_impr.size
        if n <= 1 or prev.size != n:
            g_normalized = np.full(n, 0.5, dtype=float)
        else:
            prev_max = float(np.max(prev))
            prev_min = float(np.min(prev))
            eps = 1e-12
            ratio_min = prev_min / (prev_max + eps) if prev_max > 0 else 1.0

            inc = hv_impr > 0.0

            w_pos = prev / (prev_max + eps)
            w_neg = (prev_max + prev_min - prev) / (prev_max + eps)

            w_pos = np.clip(w_pos, ratio_min, 1.0)
            w_neg = np.clip(w_neg, ratio_min, 1.0)

            weight = np.where(inc, w_pos, w_neg)
            signal = hv_impr * weight

            # Add check for zero variance for faster calculation
            mu = float(np.mean(signal))
            sigma = float(np.std(signal))
            if not np.isfinite(sigma) or sigma < 1e-10:
                g_normalized = np.full(n, 0.5, dtype=float)
            else:
                z = np.clip((signal - mu) / sigma, -4.0, 4.0)  # Clip to prevent overflow
                p = 0.5 * (1.0 + np.vectorize(math.erf)(z / np.sqrt(2.0)))
                A = 3.16712e-05
                B = 0.99997
                hv = prev + hv_impr
                g_normalized = (hv-min(hv))/(max(hv)-min(hv)) # np.clip((p - A) / (B - A), 0.0, 1.0) # 

        # alpha and q
        alpha = (cycle - 1) / (max_cycles - 1) if max_cycles > 1 else 0.0
        q = 2 * (1 - cycle) / (1 - max_cycles) - 1 if max_cycles > 1 else -1.0

        # h_i with numerical stability
        g_alpha = np.clip(g_normalized ** alpha, 1e-10, 1.0)  # Prevent exact zeros
        s = float(np.sum(g_alpha))
        h_i = (np.ones_like(g_alpha) / n) if s < 1e-10 else np.clip((0.5 - g_alpha / s) * q + 0.5, 0.0, 1.0)

        return g_normalized, h_i, alpha

    def disable_underpopulated_islands(self, optimizer_instances, populations, niche_size=3):
        """
        Disable islands whose population size is less than the given niching size.
        Migrates their remaining individuals to surviving islands.
        Preserves original island IDs in surviving optimizers.
        """
        updated_optimizers = []
        updated_populations = []
        rescued_individuals = []

        for i, (opt, pop) in enumerate(zip(optimizer_instances, populations)):
            if len(pop[1]) < niche_size:
                rescued_individuals.extend(zip(pop[0], pop[1]))  # rows (x, f)
                # Island is being disabled, but its ID is preserved in opt.island_id
            else:
                updated_optimizers.append(opt)  # opt.island_id is already stored
                updated_populations.append(pop)

        if rescued_individuals and updated_populations:
            num_islands = len(updated_populations)
            for k in range(num_islands):
                rows = rescued_individuals[k::num_islands]  # round robin
                if rows:
                    X, F = updated_populations[k]
                    updated_populations[k] = (np.vstack([X] + [r[0][None] for r in rows]),
                                              np.vstack([F] + [r[1][None] for r in rows]))

        return updated_optimizers, updated_populations
    
    def distribute_migrants(self, all_migrants, g_normalized, alpha):
        """Distribute migrants (X, F) to the islands using multinomial sampling; returns one (X, F) per island"""
        X, F = all_migrants
        K = len(F)
        if K == 0:
            return [(X, F) for _ in range(len(g_normalized))]
        
        # Calculate probabilities for multinomial distribution
        g_alpha = g_normalized ** alpha
        sum_g_alpha = np.sum(g_alpha)
        
        if sum_g_alpha == 0:
            probs = np.ones(len(g_normalized)) / len(g_normalized)
        else:
            probs = g_alpha / sum_g_alpha
        
        # Sample from multinomial distribution
        counts = multinomial_sample(K, probs)
        
        # Shuffle migrants and distribute
        order = list(range(K))
        random.shuffle(order)
        X, F = X[order], F[order]
        distributions = []
        start_idx = 0
        
        for count in counts:
            distributions.append((X[start_idx:start_idx + count], F[start_idx:start_idx + count]))
            start_idx += count
        
        return distributions

    def _parallel_evaluate(self, all_points, num_cores):
        """
        Evaluate a flat list of points with single-layer parallelism.

        Parameters
        ----------
        all_points : list of lists
            Points in the original variable space.
        num_cores : int
            Number of parallel workers (1 → serial).

        Returns
        -------
        list of lists
            Fitness values in the original sense, one entry per point.
        """
        if num_cores > 1 and len(all_points) > 1:
            with joblib.parallel_backend('loky', n_jobs=num_cores):
                results = joblib.Parallel(batch_size=1)(
                    joblib.delayed(self.fit)(x) for x in all_points
                )
        else:
            results = [self.fit(x) for x in all_points]

        # Normalise each result to a plain Python list
        normalised = []
        for r in results:
            if isinstance(r, np.ndarray):
                normalised.append(r.tolist())
            elif not isinstance(r, list):
                normalised.append([r])
            else:
                normalised.append(r)
        return normalised

    def _store_cumulative_history_manual(self, cycle, gen,
                                         island_ids, per_island_points,
                                         per_island_fitness, per_island_labels):
        """
        Append one generation's island population to self.cumulative_history.

        Records the full island population as seen by the island — for
        surrogate islands this includes both real and surrogate-predicted
        fitness values (mixed). For non-surrogate islands it is the real
        fitness of every evaluated point.

        Parameters
        ----------
        cycle : int
        gen : int
        island_ids : list of int
        per_island_points : list of list of lists
        per_island_fitness : list of list of lists
        per_island_labels : list of lists of int
            Per individual: 0 = surrogate prediction, 1 = real value evaluated in this generation,
            2 = real value reused (OFGS labels; always 1 for islands without surrogate).
        """
        for island_id, points, fitnesses, labels in zip(island_ids,
                                                         per_island_points,
                                                         per_island_fitness,
                                                         per_island_labels):
            for x, f, lab in zip(points, fitnesses, labels):
                self.cumulative_history.append({
                    'cycle':      cycle,
                    'island':     island_id,
                    'generation': gen,
                    'solution':   x if isinstance(x, list) else list(x),
                    'fitness':    f if isinstance(f, list) else list(f),
                    'label':      int(lab),
                })

    def _store_fitness_eval_history(self, cycle, gen,
                                    island_ids, per_island_real_points,
                                    per_island_real_fitness):
        """
        Append real fitness function evaluations to self.fitness_eval_history.

        For non-surrogate islands this is identical to the island population
        (every point was really evaluated). For surrogate islands this records
        only the subset of points actually run on the real fitness function
        (opt_points + adapt_points selected by the surrogate), not the full
        lambda_ population.

        Parameters
        ----------
        cycle : int
        gen : int
        island_ids : list of int
        per_island_real_points : list of list of lists
            Real-evaluated x vectors per island. For non-surrogate islands
            this equals per_island_requests; for surrogate islands these are
            the points returned by the island's OFGS ask().
        per_island_real_fitness : list of list of lists
            Corresponding real fitness values.
        """
        for island_id, points, fitnesses in zip(island_ids,
                                                 per_island_real_points,
                                                 per_island_real_fitness):
            for x, f in zip(points, fitnesses):
                self.fitness_eval_history.append({
                    'cycle':      cycle,
                    'island':     island_id,
                    'generation': gen,
                    'solution':   x if isinstance(x, list) else list(x),
                    'fitness':    f if isinstance(f, list) else list(f),
                })

    def _run_generation(self, optimizers, cycle, gen):
        """
        One generation of the given islands: every island asks its points; surrogate islands pass them to their
        OFGS, which asks for the points to evaluate really (selected population points, adaptive points; at its
        first call the initial population and, unless inserted, its test set). MAEO evaluates the real points of
        all islands in one flat parallel pool (self.ncores), tells each OFGS its real results and each island
        its (mixed) fitness. The first generation of a new island (gen 0) is its random initial population.
        """
        per_island_points = [opt.ask() for opt in optimizers]          # per island: (lambda_, NDIM)
        per_island_real_points = []                                    # per island: (n_real, NDIM)
        for opt, pts in zip(optimizers, per_island_points):
            sm = self.surrogate_models.get(opt.island_id)
            per_island_real_points.append(sm.ask(pts) if sm is not None else pts)
        flat_points = [x for pts in per_island_real_points for x in pts]
        flat_fitness = self._parallel_evaluate(flat_points, self.ncores)  # (n, NOUT)
        for x, y in zip(flat_points, flat_fitness):
            self.real_outputs[tuple(self._encode(x))] = y

        per_island_real_fitness, per_island_fitness, per_island_labels, offset = [], [], [], 0
        for opt, pts, real_pts in zip(optimizers, per_island_points, per_island_real_points):
            real_fit = flat_fitness[offset: offset + len(real_pts)]
            offset += len(real_pts)
            sm = self.surrogate_models.get(opt.island_id)
            if sm is not None:
                F, labels = sm.tell(real_fit, return_real=True)       # (lambda_, NOBJ), (lambda_,)
                fitness, labels = F.tolist(), labels.tolist()
            else:
                fitness, labels = real_fit, [1] * len(pts)
            opt.tell(fitness)
            for x, f, lab in zip(pts, fitness, labels):
                if lab > 0:
                    self.real_objectives[tuple(self._encode(x))] = list(f)
            per_island_real_fitness.append(real_fit)
            per_island_fitness.append(fitness)
            per_island_labels.append(labels)

        island_ids = [opt.island_id for opt in optimizers]
        self._store_cumulative_history_manual(cycle=cycle, gen=gen, island_ids=island_ids,
                                              per_island_points=per_island_points,
                                              per_island_fitness=per_island_fitness,
                                              per_island_labels=per_island_labels)
        self._store_fitness_eval_history(cycle=cycle, gen=gen, island_ids=island_ids,
                                         per_island_real_points=per_island_real_points,
                                         per_island_real_fitness=per_island_real_fitness)

    def evolute(self, max_cycles, verbose=False, migration_stats=False, conv_help=None):
        """
        Evolution loop with single-layer parallelism: in every generation all islands ask() their points,
        MAEO evaluates them together (ncores) and tell()s the islands. Islands start from their own random
        initial population (cold start).

        Parameters
        ----------
        max_cycles : int
            Total number of evolution cycles (including convergence-help cycles when conv_help is set).
        verbose : bool
            Print per-cycle statistics.
        migration_stats : bool
            Compute and print migration matrix diagnostics.
        conv_help : float or None
            Fraction of cycles to run as a single-island convergence-help phase (e.g. 0.2 means the last
            20 % of cycles merge all islands into the best-performing one).

        Returns
        -------
        [final_solutions, final_fitness, metadata]
        """
        # ── Cycle bookkeeping ─────────────────────────────────────────────
        conv_help_cycles = int(conv_help * max_cycles) if conv_help is not None else 0
        working_cycles = max_cycles - conv_help_cycles

        # ── Seeding: NEORL algorithms and MAEO draw from the global random / np.random streams ──
        set_neorl_seed(self.seed)

        # ── Island setup ──────────────────────────────────────────────────
        self.optimizer_instances  = self.create_optimizer_instances()
        num_total_islands         = len(self.optimizers)
        self.island_size_history  = []
        self.cumulative_history   = []
        self.fitness_eval_history = []
        self.real_outputs, self.real_objectives = {}, {}
        previous_hypervolumes     = [0.0] * len(self.optimizer_instances)

        # ── Initial populations (generation 0 of cycle 1) ─────────────────
        t_init = time.time()
        self._run_generation(self.optimizer_instances, cycle=1, gen=0)
        if verbose:
            print(f"Initial populations evaluated in {time.time() - t_init:.2f}s — "
                  f"{sum(opt.lambda_ for opt in self.optimizer_instances)} fitness calls across "
                  f"{len(self.optimizer_instances)} islands.")

        # ══════════════════════════════════════════════════════════════════
        # Main working cycles
        # ══════════════════════════════════════════════════════════════════
        for cycle in range(1, working_cycles + 1):

            t_cycle = time.time()

            # Record island sizes at the start of this cycle
            cycle_lambda_list = [0] * num_total_islands
            for opt in self.optimizer_instances:
                cycle_lambda_list[opt.island_id - 1] = opt.lambda_
            self.island_size_history.append(cycle_lambda_list)

            for gen in range(1, self.gen_per_cycle + 1):
                self._run_generation(self.optimizer_instances, cycle, gen)

            self.populations        = [self._island_population(opt) for opt in self.optimizer_instances]
            self.island_populations = [(X.copy(), F.copy()) for X, F in self.populations]

            # ── Reference point and hypervolumes ──────────────────────────
            self.reference_point = self.update_reference_point(self.populations)

            current_hypervolumes    = []
            hypervolume_improvements = []
            for i, pop in enumerate(self.populations):
                pareto_front = self.extract_pareto_front(pop)
                hv = (
                    self.calculate_hypervolume(pareto_front, self.reference_point)
                    if pareto_front and self.reference_point is not None
                    else 0.0
                )
                current_hypervolumes.append(hv)
                hypervolume_improvements.append(hv - previous_hypervolumes[i])

            if verbose:
                print(f"Cycle {cycle} - Elapsed: {time.time() - t_cycle:.2f}s")
                print(f"Cycle {cycle} - Reference Point: {self.reference_point}")
                print(f"Cycle {cycle} - Hypervolumes: "
                      f"{[f'{hv:.6f}' for hv in current_hypervolumes]}")

            # ── Migration (skip on the last working cycle) ─────────────────
            if cycle < working_cycles:
                g_normalized, h_i, alpha = self.calculate_migration_parameters(
                    hypervolume_improvements, previous_hypervolumes,
                    cycle, working_cycles
                )

                if migration_stats:
                    M, theta, phi = self.migration_phase_diagnostics(
                        g_normalized, h_i, alpha
                    )
                    if verbose:
                        print(f"Cycle {cycle} - g_normalized: {g_normalized}")
                        print(f"Cycle {cycle} - h_i: {h_i}")
                        print(f"Cycle {cycle} - theta: {theta:.6f}, phi: {phi:.6f}")

                # Collect migrants among the real individuals only (real data is shared) — track per-island
                # export counts for verbose
                all_migrants    = []
                new_populations = []
                exported_counts = {opt.island_id: 0 for opt in self.optimizer_instances}
                for opt, (X, F), h_val in zip(self.optimizer_instances, self.populations, h_i):
                    real = self._real_mask((X, F))
                    num_to_remove = binomial_sample(int(real.sum()), h_val)
                    (Xr, Fr), migrants = self.select_individuals_to_migrate(
                        (X[real], F[real]), num_to_remove
                    )
                    remaining = (np.vstack([Xr, X[~real]]), np.vstack([Fr, F[~real]]))  # real first, then virtual
                    assert len(remaining[1]) + len(migrants[1]) == len(F)
                    exported_counts[opt.island_id] = len(migrants[1])
                    new_populations.append(remaining)
                    all_migrants.append(migrants)

                # Distribute migrants — track per-island receive counts for verbose
                received_counts = {opt.island_id: 0 for opt in self.optimizer_instances}
                all_migrants = (np.vstack([m[0] for m in all_migrants]), np.vstack([m[1] for m in all_migrants]))
                if len(all_migrants[1]) > 0:
                    distributions = self.distribute_migrants(
                        all_migrants, g_normalized, alpha
                    )
                    for i, (opt, (Xm, Fm)) in enumerate(
                        zip(self.optimizer_instances, distributions)
                    ):
                        received_counts[opt.island_id] = len(Fm)
                        X, F = new_populations[i]
                        new_populations[i] = (np.vstack([X, Xm]), np.vstack([F, Fm]))

                self.populations = new_populations

                # Disable underpopulated islands
                self.optimizer_instances, self.populations = (
                    self.disable_underpopulated_islands(
                        self.optimizer_instances, self.populations, niche_size=2
                    )
                )

                self.island_populations = [(X.copy(), F.copy()) for X, F in self.populations]

                # Real individuals that arrived (migrants, or rescued from disabled islands) go to the island's
                # surrogate as training data (points already known to it are skipped)
                shared_counts = {opt.island_id: self._share_real_data(
                                     opt.island_id, pop[0][self._real_mask(pop)].tolist())
                                 for opt, pop in zip(self.optimizer_instances, self.populations)}

                # Recreate optimizer instances with new lambda values and
                # warm-start them with the post-migration populations (no evaluation).
                new_lambda_list     = [len(pop[1]) for pop in self.populations]
                existing_island_ids = [opt.island_id for opt in self.optimizer_instances]
                self.optimizer_instances = self.create_optimizer_instances(
                    new_lambda_list, existing_island_ids
                )
                for opt, (X, F) in zip(self.optimizer_instances, self.populations):
                    opt.warm_start([self._decode(x) for x in X.tolist()], F.tolist())

                if verbose:
                    total_ff_calls = [0] * num_total_islands
                    exported_list  = [0] * num_total_islands
                    received_list  = [0] * num_total_islands
                    for r in self.fitness_eval_history:
                        if r['cycle'] == cycle and r['generation'] > 0:
                            total_ff_calls[r['island'] - 1] += 1
                    for island_id in exported_counts:
                        exported_list[island_id - 1] = exported_counts[island_id]
                        received_list[island_id - 1] = received_counts[island_id]
                    print(f"Cycle {cycle} - Island sizes (full): {cycle_lambda_list}")
                    print(f"Cycle {cycle} - Total fitness function calls this cycle: {total_ff_calls}")
                    print(f"Cycle {cycle} - Individuals exported via migration: {exported_list}")
                    print(f"Cycle {cycle} - Individuals received via migration: {received_list}")
                    if self.surrogate_models:
                        shared_list = [0] * num_total_islands
                        for island_id, n in shared_counts.items():
                            shared_list[island_id - 1] = n
                        print(f"Cycle {cycle} - Real data points added to surrogates: {shared_list}")
                    print("")
                    for opt in self.optimizer_instances:
                        print(f"  Island ID: {opt.island_id} --- "
                              f"Type: {self.optimizers[opt.island_id - 1]['type']}")
                    print(f"********************* End of cycle {cycle} *********************\n")

            previous_hypervolumes = current_hypervolumes.copy()

        # ══════════════════════════════════════════════════════════════════
        # Convergence-help phase
        # ══════════════════════════════════════════════════════════════════
        if conv_help_cycles > 0:
            if verbose:
                print(f"\n{'=' * 60}")
                print(f"Starting Convergence Help Phase: {conv_help_cycles} cycles")
                print(f"{'=' * 60}\n")

            # Find the island with the highest hypervolume
            island_hypervolumes = [0.0] * num_total_islands
            for opt, pop in zip(self.optimizer_instances, self.populations):
                pareto_front = self.extract_pareto_front(pop)
                hv = (
                    self.calculate_hypervolume(pareto_front, self.reference_point)
                    if pareto_front and self.reference_point is not None
                    else 0.0
                )
                island_hypervolumes[opt.island_id - 1] = hv

            best_island_id = int(np.argmax(island_hypervolumes)) + 1

            if verbose:
                print(f"Best island: ID {best_island_id}, "
                      f"Type: {self.optimizers[best_island_id - 1]['type']}")
                print(f"Island hypervolumes: "
                      f"{[f'{hv:.6f}' for hv in island_hypervolumes]}")

            # Merge all populations into one; the best island's algorithm continues with it
            merged_population = (np.vstack([pop[0] for pop in self.populations]),
                                 np.vstack([pop[1] for pop in self.populations]))
            merged_lambda     = len(merged_population[1])

            if verbose:
                print(f"Merged population size: {merged_lambda}")

            conv_optimizer = self.create_optimizer_instances(
                lambda_list=[merged_lambda], existing_island_ids=[best_island_id]
            )[0]
            conv_optimizer.warm_start([self._decode(x) for x in merged_population[0].tolist()],
                                      merged_population[1].tolist())
            # The best island's surrogate gets all real evaluations of the other islands (training pool)
            n_shared = self._share_real_data(best_island_id, [self._encode(r['solution'])
                                                              for r in self.fitness_eval_history
                                                              if r['island'] != best_island_id])
            if verbose and best_island_id in self.surrogate_models:
                print(f"Real data points of the other islands added to the surrogate of island "
                      f"{best_island_id}: {n_shared}")
            self.optimizer_instances = [conv_optimizer]
            self.populations         = [merged_population]
            self.island_populations  = [(merged_population[0].copy(), merged_population[1].copy())]

            for conv_cycle in range(working_cycles + 1, max_cycles + 1):

                # Track island sizes
                cycle_lambda_list = [0] * num_total_islands
                cycle_lambda_list[best_island_id - 1] = len(self.island_populations[0][1])
                self.island_size_history.append(cycle_lambda_list)

                t_conv = time.time()

                for gen in range(1, self.gen_per_cycle + 1):
                    self._run_generation([conv_optimizer], conv_cycle, gen)

                self.populations        = [self._island_population(conv_optimizer)]
                self.island_populations = [(self.populations[0][0].copy(), self.populations[0][1].copy())]

                pareto_front = self.extract_pareto_front(self.populations[0])
                hv = (
                    self.calculate_hypervolume(pareto_front, self.reference_point)
                    if pareto_front and self.reference_point is not None
                    else 0.0
                )

                if verbose:
                    print(f"Convergence Cycle {conv_cycle} - "
                          f"Elapsed: {time.time() - t_conv:.2f}s")
                    print(f"Convergence Cycle {conv_cycle} - Hypervolume: {hv:.6f}")
                    print(f"Population size: {len(self.populations[0][1])}")
                    print(f"Island sizes (full): {cycle_lambda_list}")
                    print(f"**************** End of convergence cycle {conv_cycle} ****************\n")

        # ══════════════════════════════════════════════════════════════════
        # Final results
        # ══════════════════════════════════════════════════════════════════
        final_solutions = [self._decode(x) for x in np.vstack([pop[0] for pop in self.populations]).tolist()]  # (N, NDIM)
        final_fitness   = np.vstack([pop[1] for pop in self.populations]).tolist()  # (N, NOBJ)

        metadata = {
            'reference_point': (
                self.reference_point.tolist()
                if self.reference_point is not None else None
            ),
            'local_pop':                  self.cumulative_history,
            'fitness_eval_history':       self.fitness_eval_history,
            'mode':                       self.mode,
            'total_cycles':               max_cycles,
            'working_cycles':             working_cycles,
            'conv_help_cycles':           conv_help_cycles,
            'total_solutions_evaluated':  len(self.cumulative_history),
            'total_real_evaluations':     len(self.fitness_eval_history)
                                          + (len(self.perma_test['X']) if self.perma_test else 0),
            'perma_test':                 self.perma_test,
            'final_population_size':      len(final_solutions),
            'num_islands':                num_total_islands,
            'island_size_history':        self.island_size_history,
            'bounds':                     self.bounds,
            'optimizers':                 self.optimizers,
        }

        return [final_solutions, final_fitness, metadata]
