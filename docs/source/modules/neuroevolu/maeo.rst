.. _maeo:

.. automodule:: neorl.hybrid.maeo


Multiobjective Animorphic Ensemble Optimization (MAEO)
=======================================================

A module for the multiobjective island ensemble MAEO. Every island runs its own multiobjective algorithm (NSGA-II or NSGA-III, each with its own settings); after every cycle of generations, individuals migrate between the islands depending on the hypervolume performance of the islands, so that the islands share their solutions and the island sizes adapt to the islands that perform better. All fitness evaluations of all islands run in one parallel pool, and every island can be assisted by an OFGS surrogate model (see :ref:`OFGS <ofgs>`).

Original paper: Erdem, O. F., Price, D., Seurin, P., & Radaideh, M. I. (2026). MAEO: Scalable Multiobjective Animorphic Ensemble Optimization for large-scale optimization applications. Nuclear Engineering and Design, 458, 115156.


What can you use?
--------------------

-  Multi processing: ✔️
-  Discrete spaces: ✔️
-  Continuous spaces: ✔️
-  Mixed Discrete/Continuous spaces: ✔️

Parameters
----------

.. autoclass:: MAEO
  :members:
  :inherited-members:

Example
-------

MAEO with four NSGA-II/NSGA-III islands on the DTLZ2 benchmark:

.. literalinclude :: ../../scripts/ex_maeo.py
   :language: python

MAEO with an OFGS surrogate model on every island:

.. literalinclude :: ../../scripts/ex_maeo_ofgs.py
   :language: python

Notes
-----
- Every island is given by a dictionary in ``optimizers``, e.g. ``{'type': 'NSGAII', 'cxmode': 'blend', 'cxpb': 0.65, 'mutpb': 0.35}``. The same algorithm can be used for several islands with different settings. MAEO sets ``mode``, ``bounds``, ``fit``, ``lambda_``, ``ncores``, and ``seed`` of every island, so these keys cannot be given in an island dictionary.
- All islands start from their own random initial population of ``lambda_`` individuals (generation 0 of the first cycle).
- MAEO uses single-layer parallelism: in every generation, the points of all islands are collected and evaluated together in one pool of ``ncores`` processors, and the islands themselves run serially. For an efficient use of the processors, choose ``ncores`` such that the number of points per generation (about ``lambda_`` times the number of islands without surrogates) is a multiple of ``ncores``.
- A cycle consists of ``gen_per_cycle`` generations. After every cycle except the last working cycle, the hypervolume of every island is computed against a common reference point (the worst value of every objective found so far), and the normalized hypervolumes of the islands set how many individuals every island exports and where the migrants go. Islands that perform better receive more individuals as the cycles progress, so the island sizes change during the search. An island that falls below 2 individuals is disabled, and its individuals go to the remaining islands.
- After a migration, the islands are created again and started from their new populations with known fitness (``warm_start``), so no individual is evaluated twice. NSGA-II and NSGA-III keep no internal state besides their population, so recreating them does not affect their search.
- With ``conv_help``, the last ``int(conv_help*max_cycles)`` cycles form a convergence help phase: the populations of all islands are merged into the island with the best hypervolume, which continues alone with the merged population.
- ``seed`` seeds the NEORL random streams once at the start of ``evolute``; the islands are created without a seed of their own, so every cycle continues the same random stream and the run is reproducible.
- Surrogate models: give one ``OFGS`` object per island in ``surrogate_models`` (None for an island without surrogate). MAEO uses OFGS through ``ask``/``tell``: the island asks for its points, OFGS selects the points that need a real evaluation, MAEO evaluates them in the common pool, and OFGS returns real fitness for the evaluated points and predictions for the others. The OFGS objects therefore need ``init_args={'separate_initialization': False}`` and do not need a fitness function of their own (``fit_func=None``).
- ``run_joint_perma_test(n)``, called before ``evolute``, evaluates one permanent test set of ``n`` random points once and gives it to all surrogates, instead of every surrogate evaluating its own test set.
- With surrogates, only individuals with real fitness values migrate, and their real data is added to the training data of the surrogate of the receiving island, so that the surrogates share real data. At the start of the convergence help phase, the surrogate of the best island receives the real evaluations of all other islands.
- With a surrogate, an island evaluates about ``r*N`` points per generation with the real fitness function (``N`` the island size, ``r`` the real-evaluation ratio of its OFGS, see :ref:`OFGS <ofgs>`). Since migration changes the island sizes, it also changes the share of real evaluations of every island.
- Integer and grid variables are supported. Grid variables are handled internally as integer indices (NEORL convention); the fitness function always receives the values in the original space (int variables as ``int``, grid variables as their grid values).
- ``evolute`` returns ``[final solutions, final fitness, metadata]``. The final solutions and fitness are the populations at the end of the search. The metadata dictionary includes ``local_pop`` (every evaluated island individual with its cycle, island, generation, fitness, and ``label``: 0 for a surrogate prediction, 1 for a real evaluation, 2 for a reused real value), ``fitness_eval_history`` (every real fitness evaluation), ``island_size_history`` (island sizes per cycle), ``total_real_evaluations``, and ``reference_point``.
- Without surrogates, the total number of fitness evaluations is ``lambda_`` times the number of islands, plus the sum of the island sizes over all generations of all cycles.
