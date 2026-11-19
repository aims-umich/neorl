.. _ofgs:

.. automodule:: neorl.hybrid.ofgs


Optimization Framework with Guiding Surrogates (OFGS)
=====================================================

A module for online surrogate-assisted evolutionary optimization of expensive problems. OFGS sits in the evaluation step of a population-based optimizer: in every generation, only a share of the population is evaluated with the real fitness function, and the rest is predicted by a surrogate model (neural network, radial basis functions, or Gaussian process) that is trained online on the real evaluations. The share of real evaluations follows the accuracy of the surrogate. OFGS can be used with the NEORL NSGA-II and NSGA-III algorithms, or with :ref:`MAEO <maeo>` on every island.

Original paper: Erdem, O. F. & Radaideh, M. I. (2027). An Online Surrogate-Assisted Framework for Evolutionary Optimization of Expensive Multi-Objective Problems. (In Journal Review).


What can you use?
--------------------

-  Multi processing: ✔️
-  Discrete spaces: ✔️
-  Continuous spaces: ✔️
-  Mixed Discrete/Continuous spaces: ✔️

Parameters
----------

.. autoclass:: OFGS
  :members: add_real_data, set_perma_test, evolute

Example
-------

NSGA-III with an OFGS surrogate model (neural network) on the DTLZ2 benchmark:

.. literalinclude :: ../../scripts/ex_ofgs.py
   :language: python

For OFGS on the islands of MAEO, see the second example of :ref:`MAEO <maeo>`.

Notes
-----
- Standalone use: pass the OFGS object as ``surrogate_model`` to NSGA-II or NSGA-III. The optimizer then calls ``evolute`` with every population (including the initial one), and OFGS evaluates the selected points with ``fit_func`` (in parallel with ``ncores``). Use with MAEO: OFGS is driven through ``ask``/``tell``, MAEO evaluates the points, and ``fit_func`` can be None.
- Every ``OFGS.evolute(solutions)`` call is one "surrogate generation". With ``N`` individuals and the real-evaluation ratio ``r``, OFGS evaluates ``n_real = max(1, round(r*N))`` points: a share ``opt_samp_ratio`` of them are population individuals chosen by their predicted performance, and the rest are adaptive sampling points chosen in the input space (``adap_samp_type``). The returned fitness is the real value for the evaluated individuals and the surrogate prediction for the others.
- The surrogate evaluation ratio ``r`` starts at ``r_start`` and follows the trust rule at every retraining: the local accuracy (on the most recent real population points) and the global accuracy (R² on the permanent test set) are mapped to a ratio between ``r_start`` (accuracy at or below ``R2_start``) and ``r_end`` (accuracy at or above ``R2_end``). With ``trust_update='two_way'``, ``r`` also increases again when the accuracy drops; with ``'one_way'`` it only decreases.
- The surrogate is retrained when ``min_retrain_size`` new real population points have been collected (held set); these points measure the local accuracy before they enter the training data.
- Initialization: with ``separate_initialization=True``, OFGS evaluates its own initial sample of ``init_samp_size`` points before the first generation; with ``False`` (cold start), the first population is evaluated completely and becomes the initial training set. The permanent test set of ``perma_test_size`` random points is evaluated in both cases, unless it is given with ``set_perma_test`` (MAEO gives all islands one common test set with ``run_joint_perma_test``).
- Surrogate model: by default (``model_type=None``) OFGS selects the neural network. To use radial basis function interpolation for small budgets, set ``auto_model_threshold`` to a number of expected real evaluations: below this limit OFGS selects radial basis functions (the expected number is computed from ``Ngen``, which is then needed). A model can also be set directly with ``model_type='Radial-Basis-Functions'`` or ``model_type='Gaussian-Process'`` (Kriging); the Gaussian process is never selected automatically.
- Output transformation: with ``model_args['output_transformation']='automatic'`` (default), every objective, and with ``const_args['output_transform_constraints']=True`` (default) every constraint output, is modeled through the signed logarithm ``z = sign(u)*log10(1 + |u|/s)``, ``u = y - c``, which compresses long-tailed outputs that span several orders of magnitude. The center ``c`` is set by ``output_transform_center`` (``'zero'`` (default), ``'median'`` or ``'low'``), and the scale ``s`` is chosen so that the ratio of the range to the interquartile range of the transformed initial data is closest to ``output_transform_target_iqr`` (default 2). Both are fitted once and stay fixed for the run.
- Periodic input features (``periodic_args``, neural network with ``input_transforms`` only): before every training, as long as an input has a free slot, a least-squares periodogram of a random sample of at most 4000 training points searches every input for a sinusoidal dependence with ``periodic_k_min`` to ``periodic_k_max`` periods over the input's bounds. A frequency is accepted when its power exceeds a permutation threshold (``periodic_confidence``, ``periodic_n_permutations``), when it is found at ``periodic_persistence`` consecutive checks, and when the out-of-fold error of a ridge model falls by at least 15 % with the new features (``periodic_gate``). An accepted frequency ``k`` adds ``sin(2*pi*k*x_i)`` and ``cos(2*pi*k*x_i)`` of input ``x_i`` to the input transformation layer with zero starting weights, at most ``periodic_max_per_input`` pairs per input.
- Local accuracy floor (``metric_args['local_metric_floor']``): the local R² is computed with a floor on its denominator, so that a converged population with a very small spread does not make the local R² negative. With ``'cumulative_data'`` (default), the floor follows the spread of all real evaluations so far; with ``'perma_test'``, the spread of the permanent test set.
- Adaptive sampling points are chosen from a pool of scrambled Sobol candidates. Without ``N_candidates``, the pool size is ``clip(max(1500*NDIM, 200*n_adapt), 5000, 50000)``; when all variables are integers, it is at most the number of distinct points.
- Individuals that already have a real result (exact duplicates, or within ``delta_conv`` with ``skip_close_evals=True``) are not evaluated again; their real value is reused.
- Constraints (``const_args``): every fitness output is modeled. Penalty constraints add penalties to the objectives, and individuals that breach an elimination constraint get the reference point (nadir) as their objectives and are not chosen for a real evaluation.
- The number of real fitness evaluations is counted in ``real_eval_count``, separately for the initial sample (or first population), the permanent test set, the population points, and the adaptive points.
- The histories of a run are written to CSV files by the printing functions, each with a ``filename`` argument: ``optimization_population_history_print`` writes every individual returned to the optimizer in every generation with its (mixed real/surrogate) fitness; ``fitness_function_run_history_print`` writes every real fitness evaluation with its generation (generation 0: initialization); ``error_print`` writes the local and global accuracy, the trust-rule values, the ratio ``r``, and the share of new real values within the linear range of the output transformation at every retraining; ``convergence_history_print`` writes the hypervolume (best fitness for one objective) of every generation, its running best, and the convergence flag; ``training_history_print`` writes the training periods of the neural network (data sizes, epochs, validation losses, learning rates, and the periodic features in use); ``periodic_history_print`` writes every periodic candidate that reached the gate, accepted or rejected (generation, input, slot, frequency, power, threshold, outputs, gate gain); and ``constraint_history_print`` writes the breaches and predictions of every constraint in every generation (with ``const_args``).