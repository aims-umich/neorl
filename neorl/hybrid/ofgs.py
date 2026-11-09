import numpy as np
from scipy.stats import qmc
from scipy.interpolate import RBFInterpolator
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import r2_score
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
import tensorflow as tf
from joblib import Parallel, delayed
from neorl.multi.tools import ind_performance_metric, hypervolume_nd
from neorl.evolu.discrete import encode_grid_to_discrete, decode_discrete_to_grid, encode_grid_indv_to_discrete
import warnings
import math
import itertools
import time
import json
import csv
import re

class PerInputTransform(tf.keras.layers.Layer):
    """
    Input transformation layer of the Neural-Network (model_args['input_transforms']).

    Input: shape (batch, NDIM), every variable scaled to [0, 1] by its bounds. Output: shape (batch, NDIM x T), T = number
    of transforms; for every input x_i, in the order of TYPES:
        
           x_i                                   (fixed)
        warp       1 - (1 - x_i^a_i)^b_i                 (Kumaraswamy distribution function; start a = b = 1: x_i)
        sigmoid    1 / (1 + exp(-(x_i - c_i) / tau_i))   (smooth step; start c = 0.5, tau = sigmoid_width)
        gaussian   exp(-((x_i - mu_i) / s_i)^2)          (peak; start mu = 0.5, s = gaussian_width)
    Each feature depends on its own input only (a feature of a combination of inputs, e.g. a threshold in x1 + x2, has to be
    built by the dense layers). Every feature z in [0, 1] is passed on as 2 z - 1 (centered on 0 for the first dense
    layer). Positive parameters are stored as logarithms, clipped to [-log_limit, log_limit]; the widths tau and s are kept
    >= min_width (in units of the scaled input) and the positions c and mu within [-margin, 1 + margin].
    """
    TYPES = ("identity", "warp", "sigmoid", "gaussian")

    def __init__(self, transforms, min_width=0.002, log_limit=5.0, margin=0.25, sigmoid_width=0.25,
                 gaussian_width=0.5, **kwargs):
        super().__init__(**kwargs)
        self.transforms = [t for t in self.TYPES if t in transforms]
        self.min_width, self.log_limit, self.margin = float(min_width), float(log_limit), float(margin)
        self.sigmoid_width, self.gaussian_width = float(sigmoid_width), float(gaussian_width)

    def build(self, input_shape):
        d = int(input_shape[-1])
        if "warp" in self.transforms:
            self.log_a = self.add_weight(name="log_a", shape=(d,), initializer="zeros")
            self.log_b = self.add_weight(name="log_b", shape=(d,), initializer="zeros")
        if "sigmoid" in self.transforms:
            self.c = self.add_weight(name="c", shape=(d,), initializer=tf.keras.initializers.Constant(0.5))
            self.log_tau = self.add_weight(name="log_tau", shape=(d,),
                                           initializer=tf.keras.initializers.Constant(np.log(self.sigmoid_width)))
        if "gaussian" in self.transforms:
            self.mu = self.add_weight(name="mu", shape=(d,), initializer=tf.keras.initializers.Constant(0.5))
            self.log_s = self.add_weight(name="log_s", shape=(d,),
                                         initializer=tf.keras.initializers.Constant(np.log(self.gaussian_width)))

    def _params(self):
        """Effective (clipped) parameters, each of shape (NDIM,)"""
        p = {}
        L, lw = self.log_limit, float(np.log(self.min_width))
        if "warp" in self.transforms:
            p["a"] = tf.exp(tf.clip_by_value(self.log_a, -L, L))
            p["b"] = tf.exp(tf.clip_by_value(self.log_b, -L, L))
        if "sigmoid" in self.transforms:
            p["c"] = tf.clip_by_value(self.c, -self.margin, 1.0 + self.margin)
            p["tau"] = tf.exp(tf.clip_by_value(self.log_tau, lw, L))
        if "gaussian" in self.transforms:
            p["mu"] = tf.clip_by_value(self.mu, -self.margin, 1.0 + self.margin)
            p["s"] = tf.exp(tf.clip_by_value(self.log_s, lw, L))
        return p

    def parameters(self):
        """Learned parameters for the training log: {name: list of NDIM floats}"""
        return {k: np.asarray(v).astype(float).round(6).tolist() for k, v in self._params().items()}

    def call(self, x):
        eps = 1e-6
        p = self._params()
        feats = []  # each (batch, NDIM), in [0, 1]
        for t in self.transforms:
            if t == "identity":
                feats.append(x)
            elif t == "warp":
                xa = tf.pow(tf.clip_by_value(x, eps, 1.0 - eps), p["a"])
                feats.append(1.0 - tf.pow(tf.clip_by_value(1.0 - xa, eps, 1.0), p["b"]))
            elif t == "sigmoid":
                feats.append(tf.sigmoid((x - p["c"]) / p["tau"]))
            elif t == "gaussian":
                feats.append(tf.exp(-tf.square((x - p["mu"]) / p["s"])))
        z = tf.stack(feats, axis=2)  # (batch, NDIM, T)
        return tf.reshape(2.0 * z - 1.0, (-1, x.shape[-1] * len(self.transforms)))


class OFGS:
    """
    Optimization Framework with Guiding Surrogates (OFGS)

    *OFGS Major Parameters*

    :param fit_func: (function) the fitness function, returns all outputs of one individual (objectives and constrained outputs). May be None when OFGS is used through ``ask``/``tell`` (e.g. in MAEO)
    :param mode: (str) problem type, either ``min`` for minimization problem or ``max`` for maximization
    :param bounds: (dict) input parameter type and lower/upper bounds in dictionary form. Example: ``bounds={'x1': ['int', 1, 4], 'x2': ['float', 0.1, 0.8], 'x3': ['grid', ('blue', 'red')]}``
    :param Ngen: (int) number of optimizer generations to be run (initial population not counted), used only for the automatic model selection
    :param model_args: (dict) surrogate model settings. Common keys: ``model_type`` (None for automatic, ``Neural-Network``, ``Radial-Basis-Functions``, or ``Gaussian-Process``), ``auto_model_threshold`` (8000 expected real evaluations: RBF below, NN above), ``retrain_mode`` (``full`` or ``replay_buffer`` for NN), ``min_retrain_size`` (128 held population points before a retraining), ``local_val_perc`` (0.5, NN). Model keys: NN ``hidden_layers`` ([256, 256, 256, 256]), ``activation_func`` (``silu``), ``learning_rate`` (1e-3), ``retrain_learning_rate`` (1.25e-4), ``max_epochs`` (1000), ``batch_size_calculation`` (``auto_increase``), ``dropout_rate`` (0.0), ``input_transforms`` (per-input feature layer); RBF ``kernel`` (``cubic``), ``smoothing`` (0.0); GP ``kernel`` (Matern, nu=1.5), ``alpha`` (1e-10), ``n_restarts_optimizer`` (10)
    :param adap_samp_args: (dict) adaptive sampling settings: ``adap_samp_type`` (``Maximin-Distance``, ``Maximin-Distance-Bests``, ``kNN-Residual-Error``, ``Expected-Improvement`` and ``Error-Maximization`` for GP, ``Dropout-Epistemic-Uncertainty`` for NN with dropout), ``opt_samp_ratio`` (0.8 of the real evaluations go to population points, the rest to adaptive points), ``N_candidates`` (None: ``clip(max(1500*NDIM, 200*n_adapt), 5000, 50000)`` Sobol candidates)
    :param metric_args: (dict) real-evaluation ratio and trust rule: ``r_start`` (0.5), ``r_end`` (0.05), ``R2_start`` (0.75), ``R2_end`` (0.9999), ``local_metric`` (``R2`` or ``spearman``), ``trust_rule`` (``min_metric``, ``average``, or ``local``), ``trust_update`` (``two_way`` or ``one_way``), ``delta_conv`` (0.001), ``gen_conv`` (10) (See **Notes** below)

    *OFGS Auxiliary Parameters*

    :param init_args: (dict) initialization settings: ``separate_initialization`` (True: OFGS evaluates its own initial sample of ``init_samp_size`` (400) points designed with ``init_samp`` (``Sobol`` or ``Latin-Hypercube``); False: the first population is evaluated completely and becomes the initial training set), ``perma_test_size`` (200 points of the permanent test set for the global accuracy)
    :param fit_eval_args: (dict) choice of the population points that get a real evaluation: ``real_eval_type`` (``gaussian``: random by rank with Gaussian weights of width ``gauss_k`` (5.0); ``best``: the top-ranked points), ``skip_close_evals`` (False; True also reuses real results within ``delta_conv`` of an evaluated point)
    :param const_args: (dict) constraint handling (None: every output is an objective): ``obj_const_list`` (``obj`` or ``not_obj`` per output), ``const_limits`` (``{'y<k>': [lower, upper]}``), ``const_eliminate`` (constraints whose breach eliminates an individual), ``const_penalty`` (``{'y<k>': penalty function}``)

    *OFGS Misc. Parameters*

    :param ncores: (int) number of parallel processors for the real fitness evaluations made by OFGS itself (``evolute``); not used with ``ask``/``tell``
    :param seed: (int) random seed for sampling
    :param verbose: (int) print statistics to screen, 0: no print, 1: OFGS print
    """
    # Optimization Framework with Guiding Surrogates (renamed from SurrogateModel, SurrogateModel_v14.py)
    MODEL_TYPES = ["Gaussian-Process", "Neural-Network", "Radial-Basis-Functions"]
    ADAP_TYPES = ["Expected-Improvement", "Error-Maximization", "Maximin-Distance", "kNN-Residual-Error",
                  "Dropout-Epistemic-Uncertainty", "Maximin-Distance-Bests"]
    GP_ONLY_ADAP_TYPES = ["Expected-Improvement", "Error-Maximization"]  # need GP uncertainty
    NN_ONLY_ADAP_TYPES = ["Dropout-Epistemic-Uncertainty"]  # need MC dropout (model_args['dropout_rate'] > 0)
    BATCH_SIZE_CALCULATIONS = ["constant", "auto_increase"]  # NN model_args['batch_size_calculation']
    # model_args keys that apply to every model type (defaults)
    MODEL_COMMON = {'model_type': None, 'auto_model_threshold': 8000, 'retrain_mode': 'full',
                    'min_retrain_size': 128, 'local_val_perc': 0.5}
    # adap_samp_args keys that apply to every sampling type (defaults)
    ADAP_COMMON = {'adap_samp_type': 'Maximin-Distance', 'opt_samp_ratio': 0.8}

    def __init__(self, fit_func, mode="min", bounds=None, Ngen=None,
                 init_args=None, model_args=None, metric_args=None,
                 adap_samp_args=None, fit_eval_args=None, const_args=None,
                 ncores=1, seed=None, verbose=1):

        # Store all parameters
        self.fit_func = fit_func
        self.mode = mode
        # Ngen: number of optimizer generations to be run (the optimizer's generation 0, its initial
        # population, is not counted). Only used for the automatic model selection.
        self.Ngen = Ngen

        # Dictionary arguments: keys that are not given take the defaults; unknown keys are rejected.
        # init_args:
        #   init_samp_size            size of the separate initial sample (used when separate_initialization=True)
        #   perma_test_size           size of the permanent test set (generated unless set_perma_test() is used;
        #                             global R²)
        #   init_samp                 "Sobol" or "Latin-Hypercube" (separate initial sample)
        #   separate_initialization   True: the class evaluates its own initial sample before the first
        #                             generation. False: the first population passed to evolute is evaluated
        #                             completely and becomes the initial training set.
        self.init_args = self._merge_args("init_args", init_args, {
            'init_samp_size': 400, 'perma_test_size': 200, 'init_samp': 'Sobol', 'separate_initialization': True})
        self.init_samp_size = self.init_args['init_samp_size']
        self.perma_test_size = self.init_args['perma_test_size']
        self.init_samp = self.init_args['init_samp']
        self.separate_initialization = self.init_args['separate_initialization']
        # metric_args:
        #   r_start, r_end      real-evaluation ratio r = n_real / N (N = len(solutions) in each evolute call);
        #                       r starts at r_start and never goes below r_end
        #   R2_start, R2_end    trust-rule anchors: r = r_start at R²_min <= R2_start, r = r_end at
        #                       R²_min >= R2_end, log-interpolated in (1 - R²) in between
        #   delta_conv          relative tolerance of the convergence flag, +-range (standardized inputs) of
        #                       skip_close_evals, and local R² floor tolerance (local_metric='R2')
        #   gen_conv            generations over which the convergence flag looks for improvement
        #   local_metric        how the surrogate is judged on the held population points (local):
        #                       'spearman': (rho + 1) / 2 per objective, rho = Spearman rank correlation, so the
        #                                   value lies in [0, 1] with 1 = perfect order (scale-free; judges the
        #                                   order of the individuals, which is what selection uses)
        #                       'R2': R² with a floored total variance, SST_eff_j = max(SST_j, n * sigma_tol_j^2),
        #                             sigma_tol_j = delta_conv * std of objective j over the permanent test set
        #                       Default 'R2' for single- and multi-objective problems (Spearman gives false
        #                       alarms once a population has converged: it ranks differences below any meaningful
        #                       scale).
        #                       Global quality is always R² on the permanent test set.
        #   trust_rule          which quality value R the trust rule maps to r (R2_start / R2_end anchors):
        #                       'min_metric': R = min(local, global) (default)
        #                       'average':    R = (local + global) / 2
        #                       'local':      R = local only (global R² is still computed and recorded)
        #                       local = min over objectives of local_metric, global = min over objectives of R²
        #   trust_update        how r follows the trust rule at each retraining event:
        #                       'two_way': r_t = clip(r_{t-1}, r(R_max), r(R_min)), R_min = min(local, global),
        #                                  R_max = max(local, global): r falls when both metrics are good enough
        #                                  (r(R_min) < r_{t-1}) and rises when both are worse than the level of the
        #                                  current r (r(R_max) > r_{t-1}); otherwise r is kept (default)
        #                       'one_way': r_t = min(r_{t-1}, r(R)), r never increases
        #                       'two_way' needs trust_rule='min_metric'; with 'local' or 'average' it falls back
        #                       to 'one_way' with a warning
        self.metric_args = self._merge_args("metric_args", metric_args, {
            # r_end 0.05 and R2_end 0.9999 (user decision 2026-10-25; SurrogateModel_v12: 0.1 and 0.999)
            'r_start': 0.5, 'r_end': 0.05, 'R2_start': 0.75, 'R2_end': 0.9999, 'delta_conv': 0.001, 'gen_conv': 10,
            'local_metric': 'R2', 'trust_rule': 'min_metric', 'trust_update': 'two_way'})
        self.r_start = self.metric_args['r_start']
        self.r_end = self.metric_args['r_end']
        self.R2_start = self.metric_args['R2_start']
        self.R2_end = self.metric_args['R2_end']
        self.delta_conv = self.metric_args['delta_conv']
        self.gen_conv = self.metric_args['gen_conv']
        self.local_metric = self.metric_args['local_metric']
        self.trust_rule = self.metric_args['trust_rule']
        self.trust_update = self.metric_args['trust_update']
        # fit_eval_args (which individuals get a real evaluation):
        #   real_eval_type      "gaussian": the best eligible individual is always chosen; the rest are drawn at
        #                       random without replacement with weight w = exp(-0.5 (gauss_k d)^2),
        #                       d = position / (N - 1) in the score order (best d = 0, last d = 1 at gauss_k sigma);
        #                       "best": the top-scored individuals
        #   gauss_k             width parameter of the "gaussian" selection
        #   skip_close_evals    points that already have a real evaluation are never evaluated again (exact
        #                       duplicates); True also reuses an old real result when every standardized input of
        #                       the point lies within +-delta_conv of that old point
        self.fit_eval_args = self._merge_args("fit_eval_args", fit_eval_args, {
            'real_eval_type': 'gaussian', 'gauss_k': 5.0, 'skip_close_evals': False})
        self.real_eval_type = self.fit_eval_args['real_eval_type']
        self.gauss_k = self.fit_eval_args['gauss_k']
        self.skip_close_evals = self.fit_eval_args['skip_close_evals']
        # const_args (constraint handling; None = no constraints, every fitness output is an objective). Every
        # fitness output y_k (k = 0 .. NOUT-1, the k-th return value of fit_func) is modeled by the surrogate.
        #   obj_const_list   list of NOUT strings, "obj" or "not_obj" (None: all "obj"). Only "obj" outputs are
        #                    returned to the optimizer and used for scores, hypervolume and the reference point
        #   const_limits     {"y<k>": [lower, upper]}, either bound may be None (one-sided). y_k breaches the
        #                    constraint when y_k < lower or y_k > upper; violation v_k = max(0, lower - y_k, y_k - upper)
        #   const_eliminate  ["y<k>", ...]: elimination constraints (keys of const_limits). An individual breaching
        #                    one gets the nadir (reference point) as its returned objectives and is not chosen for
        #                    a real evaluation, except as fallback when fewer than n_opt eligible individuals
        #                    remain (smallest sum of v_k / scaler_y std_k over the elimination constraints first)
        #   const_penalty    {"y<k>": f}: penalty constraints (keys of const_limits, not in const_eliminate).
        #                    f(y) receives all NOUT outputs of one individual (np.ndarray) and returns NOUT values
        #                    >= 0, nonzero only at "obj" positions; called only when y_k breaches its limits. The
        #                    values of all breached penalty constraints are summed and make the objectives worse
        #                    (added for mode="min", subtracted for mode="max")
        #   A const_limits key that is neither eliminating nor penalizing is only recorded (constraint_history).
        #   Constraints act on the values returned to the optimizer (real or predicted) and on the selection of
        #   real evaluations; training data, scalers and the reference point use the unconstrained real values.
        self._validate_const_args(const_args)
        # model_args and adap_samp_args: common keys (MODEL_COMMON, ADAP_COMMON) + keys of the model /
        # sampling type. The model type is fixed at the first evolute call (_resolve_model_settings), where the
        # type-specific defaults are filled in and checked:
        #   model_type            None (automatic) or one of MODEL_TYPES. Automatic: Ngen None -> Neural-Network;
        #                         Ngen given -> expected real evaluations = n_initial + N * r_start * Ngen
        #                         (N = len(solutions) at the first evolute call, n_initial = init_samp_size or N);
        #                         <= auto_model_threshold -> Radial-Basis-Functions, above -> Neural-Network.
        #                         GP is never chosen automatically (RBF trains faster with similar accuracy).
        #   auto_model_threshold  8000 expected evaluations (RBF kernel matrix of ~512 MB)
        #   retrain_mode          "full": train on the whole training pool. "replay_buffer" (NN only): train on
        #                         the points that entered the pool since the last training + a random replay
        #                         sample from the rest of the pool of size max(len(current data), initial number
        #                         of real evaluations per generation)
        #   min_retrain_size      held population points needed for local R² and retraining
        #   local_val_perc        NN only: share of the generation released from the held set that serves as
        #                         local validation for the current training (randomly chosen); the rest enters
        #                         the training pool directly, the validation part right after the training
        #   adap_samp_type        one of ADAP_TYPES (Expected-Improvement and Error-Maximization need a GP;
        #                         Dropout-Epistemic-Uncertainty needs a Neural-Network with dropout_rate > 0):
        #                         Maximin-Distance: greedy maximin (largest distance to the evaluated points);
        #                         Dropout-Epistemic-Uncertainty: candidates with the largest MC-dropout spread of
        #                         the prediction (mc_passes stochastic forward passes);
        #                         Maximin-Distance-Bests: greedy maximin shortlist of shortlist_factor x n_adapt
        #                         candidates, then the n_adapt of them with the best predicted performance
        #   opt_samp_ratio        population share of n_real; 1 - opt_samp_ratio goes to adaptive sampling
        self._model_args_given = dict(model_args or {})
        self._adap_samp_args_given = dict(adap_samp_args or {})
        # Grid variables ['grid', (value1, value2, ...)] (NEORL convention): encoded as integer indices 0 .. n-1
        # (encode_grid_to_discrete). The class works in this encoded space (self.bounds, histories, models); points
        # are encoded where they enter (evolute, ask, set_perma_test, add_real_data) and decoded where they leave
        # (fit_func calls, points returned by ask, CSV prints). self.orig_bounds keeps the bounds as given.
        self.orig_bounds = bounds
        self.grid_flag = bool(bounds) and any(b[0] == 'grid' for b in bounds.values())
        self.bounds_map = {}
        if self.grid_flag:
            for key, b in bounds.items():
                if b[0] == 'grid' and (len(b) != 2 or len(b[1]) < 2):
                    raise ValueError(f"bounds['{key}'] must have format ['grid', (value1, value2, ...)] with at "
                                     f"least 2 values")
            bounds, self.bounds_map = encode_grid_to_discrete(bounds)
        self.bounds = bounds
        self.ncores = ncores
        self.verbose = verbose
        # Set at the first evolute call by _resolve_model_settings
        self.model_type = None
        self.model_args = None
        self.adap_samp_type = None
        self.adap_samp_args = None
        self.opt_samp_ratio = None
        self.retrain_mode = None
        self.min_retrain_size = None
        self.local_val_perc = None
        self.model_selection = None  # how the model type was chosen (dict)
        # Replay sample size floor: real evaluations of the first generation (its budget when
        # separate_initialization=True; the whole first population when False)
        self.initial_n_real = None
        # Convergence flag: True when the running best of the generation performance (hypervolume of the
        # returned population, or its best fitness for a single objective) improved by no more than a
        # delta_conv ratio over the last gen_conv generations. Re-evaluated every generation.
        self.is_converged = False
        self._pool_size_at_last_training = 0  # pool entries beyond this index are new since the last training
        # All randomness of the class goes through self.rng; seed=None gives a non-reproducible run.
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        # --- Checks that do not need the model type -------------------------------------------------
        if Ngen is not None and (int(Ngen) != Ngen or Ngen < 1):
            raise ValueError("Ngen must be None or an integer >= 1")
        all_model_keys = set(self.MODEL_COMMON)
        for mt in self.MODEL_TYPES:
            all_model_keys |= set(self._default_model_args(mt))
        unknown = set(self._model_args_given) - all_model_keys
        if unknown:
            raise ValueError(f"Unknown keys in model_args: {sorted(unknown)}. Allowed keys: {sorted(all_model_keys)}")
        common_m = {**self.MODEL_COMMON, **{k: v for k, v in self._model_args_given.items() if k in self.MODEL_COMMON}}
        if common_m['model_type'] is not None and common_m['model_type'] not in self.MODEL_TYPES:
            raise ValueError(f"model_args['model_type'] must be None or one of {self.MODEL_TYPES}. Got: {common_m['model_type']}")
        if not common_m['auto_model_threshold'] > 0:
            raise ValueError("model_args['auto_model_threshold'] must be positive")
        if common_m['retrain_mode'] not in ["full", "replay_buffer"]:
            raise ValueError(f"model_args['retrain_mode'] must be 'full' or 'replay_buffer'. Got: {common_m['retrain_mode']}")
        if int(common_m['min_retrain_size']) != common_m['min_retrain_size'] or common_m['min_retrain_size'] < 16:
            raise ValueError("model_args['min_retrain_size'] must be an integer >= 16")
        if not 0 <= common_m['local_val_perc'] <= 1:
            raise ValueError("model_args['local_val_perc'] must be between 0 and 1")
        if self._model_args_given.get('batch_size_calculation', 'auto_increase') not in self.BATCH_SIZE_CALCULATIONS:
            raise ValueError(f"model_args['batch_size_calculation'] must be one of {self.BATCH_SIZE_CALCULATIONS}. "
                             f"Got: {self._model_args_given['batch_size_calculation']}")
        all_adap_keys = set(self.ADAP_COMMON)
        for at in self.ADAP_TYPES:
            all_adap_keys |= set(self._default_adap_samp_args(at))
        unknown = set(self._adap_samp_args_given) - all_adap_keys
        if unknown:
            raise ValueError(f"Unknown keys in adap_samp_args: {sorted(unknown)}. Allowed keys: {sorted(all_adap_keys)}")
        common_a = {**self.ADAP_COMMON, **{k: v for k, v in self._adap_samp_args_given.items() if k in self.ADAP_COMMON}}
        if common_a['adap_samp_type'] not in self.ADAP_TYPES:
            raise ValueError(f"adap_samp_args['adap_samp_type'] must be one of {self.ADAP_TYPES}. Got: {common_a['adap_samp_type']}")
        if not 0 <= common_a['opt_samp_ratio'] <= 1:
            raise ValueError("adap_samp_args['opt_samp_ratio'] must be between 0 and 1")
        # An explicitly chosen model type that conflicts with an explicit setting is the user's own choice: error
        if common_m['model_type'] is not None:
            self._check_model_conflicts(common_m['model_type'], explicit=True)
        # Validate initial sampling type
        if self.init_samp not in ["Latin-Hypercube", "Sobol"]:
            raise ValueError(f"init_samp must be one of: 'Latin-Hypercube', 'Sobol'. Got: {self.init_samp}")
        # Validate bounds format
        if bounds is None or len(bounds) == 0:
            raise ValueError("bounds must be provided and non-empty")

        for key, bound_info in bounds.items():
            if len(bound_info) != 3:
                raise ValueError(f"bounds['{key}'] must have format ['type', lower, upper]")
            var_type, lower, upper = bound_info
            if var_type not in ['int', 'float']:
                raise ValueError(f"Variable type must be 'int', 'float' or 'grid', got '{var_type}' for {key}")
            if upper <= lower:
                raise ValueError(f"Upper bound must be greater than lower bound for {key}")
        
        # Validate numerical parameters
        if int(self.init_samp_size) != self.init_samp_size or self.init_samp_size < 3:
            raise ValueError("init_args['init_samp_size'] must be an integer >= 3")
        if int(self.perma_test_size) != self.perma_test_size or self.perma_test_size < 2:
            raise ValueError("init_args['perma_test_size'] must be an integer >= 2")
        if not isinstance(self.separate_initialization, bool):
            raise ValueError("init_args['separate_initialization'] must be True or False")
        if not 0 < self.r_end <= self.r_start <= 1:
            raise ValueError("metric_args: r_start and r_end must satisfy 0 < r_end <= r_start <= 1")
        if not self.R2_start < self.R2_end < 1:
            raise ValueError("metric_args: R2_start and R2_end must satisfy R2_start < R2_end < 1")
        if self.real_eval_type not in ["gaussian", "best"]:
            raise ValueError(f"fit_eval_args['real_eval_type'] must be 'gaussian' or 'best'. Got: {self.real_eval_type}")
        if self.gauss_k <= 0:
            raise ValueError("fit_eval_args['gauss_k'] must be positive")
        if not isinstance(self.skip_close_evals, bool):
            raise ValueError("fit_eval_args['skip_close_evals'] must be True or False")
        if int(self.gen_conv) != self.gen_conv or self.gen_conv < 1:
            raise ValueError("metric_args['gen_conv'] must be an integer >= 1")
        if self.delta_conv <= 0:
            raise ValueError("metric_args['delta_conv'] must be positive")
        if self.local_metric not in ['spearman', 'R2']:
            raise ValueError(f"metric_args['local_metric'] must be 'spearman' or 'R2'. Got: {self.local_metric}")
        if self.trust_rule not in ['local', 'min_metric', 'average']:
            raise ValueError(f"metric_args['trust_rule'] must be 'local', 'min_metric' or 'average'. Got: {self.trust_rule}")
        if self.trust_update not in ['one_way', 'two_way']:
            raise ValueError(f"metric_args['trust_update'] must be 'one_way' or 'two_way'. Got: {self.trust_update}")
        if self.trust_update == 'two_way' and self.trust_rule != 'min_metric':
            warnings.warn(f"metric_args['trust_update']='two_way' needs trust_rule='min_metric'; "
                          f"using 'one_way' with trust_rule='{self.trust_rule}'")
            self.trust_update = 'one_way'

        # Initialize class variables
        self.model = None
        self.scaler_X = None
        self.scaler_y = None
        self.NDIM = len(bounds) if bounds else None
        self.NOUT = None  # number of fitness outputs (all modeled), set at the first evaluation
        self.NOBJ = None  # number of objectives ("obj" outputs), returned to the optimizer
        self.obj_idx = None  # output indices of the objectives, shape (NOBJ,)
        self.perma_test_set = None
        self.perma_test_fitness = None
        # Data containers, pairwise disjoint. Points: lists of shape (n, NDIM); fitnesses: (n, NOUT).
        #   training_X/y       training pool
        #   held               unseen population points, grouped by generation (list of dicts
        #                      {'generation', 'X', 'y'}); used for local R² only
        #   val_local_X/y      NN only: local_val_perc share of the generation released from held at a
        #                      retraining; validation for that training, then enters the training pool
        #   val_adapt_X/y      NN only: adaptive points of a retraining generation; validation for that
        #                      training, then enter the training pool (adaptive points of the other
        #                      generations enter the training pool directly)
        #   val_init_X/y       NN only: fixed share of the initial sample; validation in every training, never trained
        #   perma_test_set     permanent test set; global R² only
        self.training_X = []
        self.training_y = []
        self.held = []
        self.val_local_X, self.val_local_y = [], []
        self.val_adapt_X, self.val_adapt_y = [], []
        self.val_init_X, self.val_init_y = [], []
        self.generation = 0
        self.reference_point = None
        self.r_current = self.r_start  # current real-evaluation ratio r

        # History tracking
        self.optimization_population_history = []
        # [generation, [[point, real fitness], ...]]; generation 0 = initialization (initial training set + permanent test set)
        self.fitness_function_run_history = []
        # Error histories: [generation, n_points, min over objectives, [value per objective]]; local value =
        # local_metric (Spearman rho or floored R²), global value = R² on the permanent test set
        self.local_error_history = []
        self.global_error_history = []
        self.hypervolume_history = []  # [generation, hypervolume] (multi-objective) or [generation, best fitness] (single)
        # [generation, performance value, running best, relative improvement over the last gen_conv generations
        #  (None until gen_conv + 1 generations exist), is_converged]
        self.convergence_history = []
        self.training_history = []  # one dict per NN training period (learning-rate log, best epoch, losses)
        self.retrain_event_history = []  # one dict per retraining event (container sizes)
        self.dynamic_run_per_gen_history = []  # n_real per generation
        # [generation, R²_local_min, R²_global_min, R_min (trust value per trust_rule), r(R_min),
        #  R_max = max(local, global), r(R_max) (used by trust_update='two_way' only), r after the update]
        self.r_history = []
        # [generation, n_new_population_evals, n_reused_from_earlier_evals, n_reused_within_generation]
        self.reuse_history = []
        # Number of real fitness-function calls per source; looked-up (reused) results are not counted.
        # Total real evaluations = sum(self.real_eval_count.values())
        self.real_eval_count = {'initial': 0, 'perma_test': 0, 'optimization': 0, 'adaptive': 0}
        # Constraint handling (const_limits given): one dict per generation and constraint, see _record_constraints
        self.constraint_history = []
        # [generation, all outputs of the returned population, shape (N, NOUT), mixed real/surrogate, unconstrained]
        self.optimization_output_history = []

        # State passed from _select_points() to _update_and_mix() within one generation (None outside a generation)
        self._generation_state = None
        # ask/tell: (initial training points, permanent test points) returned by the first ask(), waiting for tell()
        self._pending_init = None
        # add_real_data(): [generation, points given, points added to the training pool]
        self.shared_data_history = []

    def _validate_const_args(self, const_args):
        """
        Check const_args (see __init__) and store it in parsed form: self.obj_const_list (list or None),
        self.const_limits {k: (lower, upper)} with None -> -inf / +inf, self.const_eliminate [k],
        self.const_penalty {k: f}; k = output index. Index range checks that need NOUT are done in
        _check_outputs at the first evaluation when obj_const_list is None.
        """
        self.const_args = const_args
        self.obj_const_list, self.const_limits, self.const_eliminate, self.const_penalty = None, {}, [], {}
        if const_args is None:
            return
        if not isinstance(const_args, dict):
            raise ValueError("const_args must be None or a dict")
        allowed = {'obj_const_list', 'const_limits', 'const_eliminate', 'const_penalty'}
        unknown = set(const_args) - allowed
        if unknown:
            raise ValueError(f"Unknown keys in const_args: {sorted(unknown)}. Allowed keys: {sorted(allowed)}")

        ocl = const_args.get('obj_const_list')
        if ocl is not None:
            if not isinstance(ocl, (list, tuple)) or len(ocl) == 0:
                raise ValueError("const_args['obj_const_list'] must be None or a non-empty list of 'obj' / 'not_obj'")
            bad = [v for v in ocl if v not in ("obj", "not_obj")]
            if bad:
                raise ValueError(f"const_args['obj_const_list'] may only contain 'obj' or 'not_obj'. Got: {bad}")
            if "obj" not in ocl:
                raise ValueError("const_args['obj_const_list'] needs at least one 'obj'")
            self.obj_const_list = list(ocl)

        def index_of(key, where):
            if not isinstance(key, str) or re.fullmatch(r"y(0|[1-9][0-9]*)", key) is None:
                raise ValueError(f"const_args['{where}']: keys must be 'y<index>' (e.g. 'y2'). Got: {key!r}")
            k = int(key[1:])
            if self.obj_const_list is not None and k >= len(self.obj_const_list):
                raise ValueError(f"const_args['{where}']: '{key}' does not exist; the fitness function has "
                                 f"{len(self.obj_const_list)} outputs (y0 .. y{len(self.obj_const_list) - 1})")
            return k

        limits = const_args.get('const_limits') or {}
        if not isinstance(limits, dict):
            raise ValueError("const_args['const_limits'] must be None or a dict {'y<index>': [lower, upper]}")
        for key, lim in limits.items():
            k = index_of(key, 'const_limits')
            if not isinstance(lim, (list, tuple)) or len(lim) != 2:
                raise ValueError(f"const_args['const_limits']['{key}'] must be [lower, upper] (either may be None)")
            lo, hi = lim
            for b in (lo, hi):
                if b is not None and (isinstance(b, bool) or not isinstance(b, (int, float, np.integer, np.floating))
                                      or not np.isfinite(b)):
                    raise ValueError(f"const_args['const_limits']['{key}']: bounds must be finite numbers or None. Got: {lim}")
            if lo is None and hi is None:
                raise ValueError(f"const_args['const_limits']['{key}']: at least one bound must be given")
            if lo is not None and hi is not None and not lo < hi:
                raise ValueError(f"const_args['const_limits']['{key}']: lower bound must be below the upper bound. Got: {lim}")
            self.const_limits[k] = (-np.inf if lo is None else float(lo), np.inf if hi is None else float(hi))

        elim = const_args.get('const_eliminate') or []
        if not isinstance(elim, (list, tuple)):
            raise ValueError("const_args['const_eliminate'] must be None or a list of 'y<index>' keys")
        for key in elim:
            k = index_of(key, 'const_eliminate')
            if k not in self.const_limits:
                raise ValueError(f"const_args['const_eliminate']: '{key}' has no entry in const_limits")
            if k in self.const_eliminate:
                raise ValueError(f"const_args['const_eliminate']: '{key}' is given twice")
            self.const_eliminate.append(k)

        pen = const_args.get('const_penalty') or {}
        if not isinstance(pen, dict):
            raise ValueError("const_args['const_penalty'] must be None or a dict {'y<index>': function}")
        for key, f in pen.items():
            k = index_of(key, 'const_penalty')
            if k not in self.const_limits:
                raise ValueError(f"const_args['const_penalty']: '{key}' has no entry in const_limits")
            if k in self.const_eliminate:
                raise ValueError(f"const_args['const_penalty']: '{key}' is also an elimination constraint")
            if not callable(f):
                raise ValueError(f"const_args['const_penalty']['{key}'] must be a function f(y)")
            self.const_penalty[k] = f

    def _check_outputs(self, n_out):
        """
        Set NOUT, NOBJ and obj_idx at the first evaluation (n_out = number of fitness outputs) and check
        const_args against it.
        """
        if self.obj_const_list is not None and len(self.obj_const_list) != n_out:
            raise ValueError(f"const_args['obj_const_list'] has {len(self.obj_const_list)} entries but the fitness "
                             f"function returns {n_out} values")
        too_large = [k for k in self.const_limits if k >= n_out]
        if too_large:
            raise ValueError(f"const_args: {['y' + str(k) for k in too_large]} do not exist; the fitness function "
                             f"returns {n_out} values (y0 .. y{n_out - 1})")
        self.NOUT = n_out
        ocl = self.obj_const_list or ["obj"] * n_out
        self.obj_idx = np.array([k for k, t in enumerate(ocl) if t == "obj"], dtype=int)
        self.NOBJ = len(self.obj_idx)

    def _penalty_vector(self, k, y):
        """
        Penalty of constraint k for one individual: const_penalty[k](y), y : np.ndarray (NOUT,), all outputs.
        Checked: NOUT finite values, >= 0, zero at the non-objective positions. Returns np.ndarray (NOUT,).
        """
        p = np.asarray(self.const_penalty[k](np.array(y, dtype=float)), dtype=float).ravel()
        if p.shape != (self.NOUT,):
            raise ValueError(f"const_penalty['y{k}'] must return {self.NOUT} values (one per fitness output). Got {p.size}")
        if not np.all(np.isfinite(p)) or np.any(p < 0):
            raise ValueError(f"const_penalty['y{k}'] must return finite values >= 0 (the class applies the sign "
                             f"for mode='{self.mode}'). Got: {p.tolist()}")
        not_obj = np.setdiff1d(np.arange(self.NOUT), self.obj_idx)
        if np.any(p[not_obj] != 0):
            raise ValueError(f"const_penalty['y{k}'] returned nonzero values at non-objective outputs "
                             f"{['y' + str(j) for j in not_obj if p[j] != 0]}")
        return p

    def _violations(self, y):
        """
        Violation of every constraint, y : array (n, NOUT). Returns dict k -> np.ndarray (n,),
        v_k = max(0, lower_k - y_k, y_k - upper_k); v_k > 0 means breached.
        """
        y = np.asarray(y, dtype=float).reshape(-1, self.NOUT)
        return {k: np.maximum(0.0, np.maximum(lo - y[:, k], y[:, k] - hi)) for k, (lo, hi) in self.const_limits.items()}

    def _apply_constraints(self, y):
        """
        Constrained objectives of a population; y : array (n, NOUT), all outputs (real or predicted).

        :return: (tuple) (obj, eliminated, elim_violation, feasible): obj (np.ndarray (n, NOBJ)) objectives (columns obj_idx) with the summed penalties of the breached penalty constraints (added for mode="min", subtracted for "max"), individuals breaching an elimination constraint get the reference point (nadir) instead; eliminated (np.ndarray (n,) bool) breaches at least one elimination constraint; elim_violation (np.ndarray (n,)) sum over the elimination constraints of v_k / scaler_y std_k; feasible (np.ndarray (n,) bool) breaches no constraint of const_limits
        """
        y = np.asarray(y, dtype=float).reshape(-1, self.NOUT)
        n = len(y)
        obj = y[:, self.obj_idx].copy()
        eliminated = np.zeros(n, dtype=bool)
        elim_violation = np.zeros(n)
        feasible = np.ones(n, dtype=bool)
        if not self.const_limits:
            return obj, eliminated, elim_violation, feasible
        viol = self._violations(y)
        for v in viol.values():
            feasible &= v <= 0
        if self.const_penalty:
            total = np.zeros((n, self.NOUT))
            for k in self.const_penalty:
                for i in np.flatnonzero(viol[k] > 0):
                    total[i] += self._penalty_vector(k, y[i])
            obj += (1.0 if self.mode == "min" else -1.0) * total[:, self.obj_idx]
        for k in self.const_eliminate:
            eliminated |= viol[k] > 0
            elim_violation += viol[k] / self.scaler_y.scale_[k]
        obj[eliminated] = np.asarray(self.reference_point, dtype=float)
        return obj, eliminated, elim_violation, feasible

    def _record_constraints(self, real_y, n_opt, pred_opt, pop_pred, n_fallback):
        """
        Constraint history of one generation (only with const_limits): one dict per constraint plus one for
        'any' (at least one constraint breached).
        real_y : (n_opt + n_adapt, NOUT) real outputs of this generation's evaluations (population points first);
        pred_opt : (n_opt, NOUT) their predictions at selection; pop_pred : (N, NOUT) predictions of the whole
        population at selection; n_fallback : population points chosen although predicted eliminated.
        Columns: n_opt / n_adapt real evaluations and how many breached; mean violation over all real evaluations;
        among the population points, predicted feasible but really breached (false_feasible) and predicted
        breached but really feasible (false_infeasible); population individuals predicted breached.
        """
        if not self.const_limits:
            return
        real_y = np.asarray(real_y, dtype=float).reshape(-1, self.NOUT)
        if len(real_y) == 0:
            return
        v_real = self._violations(real_y)
        v_pred = self._violations(pred_opt)
        v_pop = self._violations(pop_pred)
        names = {k: "y" + str(k) for k in self.const_limits}
        rows = [(names[k], ("eliminate" if k in self.const_eliminate else "penalty" if k in self.const_penalty
                            else "record"), v_real[k] > 0, v_pred[k] > 0, v_pop[k] > 0, v_real[k])
                for k in self.const_limits]
        any_of = lambda v: np.any(np.stack(list(v.values())) > 0, axis=0)
        rows.append(("any", "-", any_of(v_real), any_of(v_pred), any_of(v_pop), None))
        n_adapt = len(real_y) - n_opt
        for name, action, br_real, br_pred, br_pop, v in rows:
            br_opt, br_adapt = br_real[:n_opt], br_real[n_opt:]
            self.constraint_history.append({
                'generation': self.generation, 'constraint': name, 'action': action,
                'n_opt': n_opt, 'n_opt_breached': int(br_opt.sum()),
                'opt_breach_ratio': float(br_opt.mean()) if n_opt else None,
                'n_adapt': n_adapt, 'n_adapt_breached': int(br_adapt.sum()),
                'adapt_breach_ratio': float(br_adapt.mean()) if n_adapt else None,
                'mean_violation': None if v is None else float(v.mean()),
                'n_opt_pred_feasible': int((~br_pred).sum()), 'false_feasible': int((~br_pred & br_opt).sum()),
                'n_opt_pred_breached': int(br_pred.sum()), 'false_infeasible': int((br_pred & ~br_opt).sum()),
                'n_pop_pred_breached': int(br_pop.sum()), 'n_fallback': n_fallback})

    def _check_model_conflicts(self, model_type, explicit):
        """
        Settings given by the user that do not fit model_type. explicit=True (model_type given by the user):
        ValueError. explicit=False (automatic choice): warning; the caller falls back to the default.
        Returns the list of conflicting keys as (dictionary, key).
        """
        gm, ga = self._model_args_given, self._adap_samp_args_given
        specific = set(self._default_model_args(model_type))
        conflicts = []
        for k in gm:
            if k not in self.MODEL_COMMON and k not in specific:
                conflicts.append(('model_args', k, f"model_args['{k}'] does not apply to {model_type}"))
        if 'kernel' in gm:
            ok = (isinstance(gm['kernel'], str) if model_type == "Radial-Basis-Functions" else
                  not isinstance(gm['kernel'], str) if model_type == "Gaussian-Process" else True)
            if not ok:
                conflicts.append(('model_args', 'kernel', f"model_args['kernel'] = {gm['kernel']!r} is not a "
                                  f"{'scipy RBF kernel name' if model_type == 'Radial-Basis-Functions' else 'sklearn kernel'}"))
        if gm.get('retrain_mode') == 'replay_buffer' and model_type != "Neural-Network":
            conflicts.append(('model_args', 'retrain_mode', "retrain_mode='replay_buffer' needs a Neural-Network "
                              "(GP and RBF are refitted from scratch on the full training pool)"))
        if ga.get('adap_samp_type') in self.GP_ONLY_ADAP_TYPES and model_type != "Gaussian-Process":
            conflicts.append(('adap_samp_args', 'adap_samp_type',
                              f"adap_samp_type='{ga['adap_samp_type']}' needs a Gaussian-Process (uncertainty)"))
        if ga.get('adap_samp_type') in self.NN_ONLY_ADAP_TYPES and model_type != "Neural-Network":
            conflicts.append(('adap_samp_args', 'adap_samp_type',
                              f"adap_samp_type='{ga['adap_samp_type']}' needs a Neural-Network (MC dropout)"))
        for _, _, msg in conflicts:
            if explicit:
                raise ValueError(f"{msg} (model_type='{model_type}' was given explicitly)")
            warnings.warn(f"{msg}; the default for {model_type} is used instead (model_type chosen automatically)")
        return [(d, k) for d, k, _ in conflicts]

    def _resolve_model_settings(self, N):
        """
        Fix the model type at the first evolute call (N = len(solutions)) and fill in / check the model and
        adaptive sampling settings of that type.
        """
        gm, ga = self._model_args_given, self._adap_samp_args_given
        common_m = {**self.MODEL_COMMON, **{k: v for k, v in gm.items() if k in self.MODEL_COMMON}}
        explicit = common_m['model_type'] is not None
        expected = None
        if explicit:
            model_type, reason = common_m['model_type'], "given"
        elif self.Ngen is None:
            model_type, reason = "Neural-Network", "automatic (Ngen not given)"
        else:
            n_initial = self.init_samp_size if self.separate_initialization else N
            expected = n_initial + N * self.r_start * self.Ngen
            model_type = ("Radial-Basis-Functions" if expected <= common_m['auto_model_threshold']
                          else "Neural-Network")
            reason = (f"automatic: expected evaluations {expected:.0f} = {n_initial} + {N} x {self.r_start} x "
                      f"{self.Ngen} {'<=' if expected <= common_m['auto_model_threshold'] else '>'} "
                      f"{common_m['auto_model_threshold']}")
        self.model_type = model_type
        dropped = set(self._check_model_conflicts(model_type, explicit))

        # Model settings: common keys + defaults of the type + the given keys that fit the type
        specific_given = {k: v for k, v in gm.items()
                          if k not in self.MODEL_COMMON and ('model_args', k) not in dropped}
        common_m['model_type'] = model_type
        if ('model_args', 'retrain_mode') in dropped:
            common_m['retrain_mode'] = self.MODEL_COMMON['retrain_mode']
        self.model_args = {**common_m, **self._default_model_args(model_type), **specific_given}
        self.retrain_mode = self.model_args['retrain_mode']
        self.min_retrain_size = self.model_args['min_retrain_size']
        self.local_val_perc = self.model_args['local_val_perc']
        if 'local_val_perc' in gm and model_type != "Neural-Network":
            warnings.warn(f"model_args['local_val_perc'] applies to the Neural-Network only; ignored for {model_type}")
        self._validate_model_args()

        # Adaptive sampling settings: common keys + defaults of the sampling type + given keys of that type
        common_a = {**self.ADAP_COMMON, **{k: v for k, v in ga.items() if k in self.ADAP_COMMON}}
        if ('adap_samp_args', 'adap_samp_type') in dropped:
            common_a['adap_samp_type'] = self.ADAP_COMMON['adap_samp_type']
        self.adap_samp_type = common_a['adap_samp_type']
        self.opt_samp_ratio = common_a['opt_samp_ratio']
        type_defaults = self._default_adap_samp_args(self.adap_samp_type)
        specific_given = {}
        for k, v in ga.items():
            if k in self.ADAP_COMMON:
                continue
            if k in type_defaults:
                specific_given[k] = v
            elif ('adap_samp_args', 'adap_samp_type') in dropped:
                warnings.warn(f"adap_samp_args['{k}'] does not apply to {self.adap_samp_type}; ignored")
            else:
                raise ValueError(f"adap_samp_args['{k}'] does not apply to adap_samp_type='{self.adap_samp_type}'")
        self.adap_samp_args = {**common_a, **type_defaults, **specific_given}
        if self.opt_samp_ratio != 1:
            self._validate_adap_samp_args()

        self.model_selection = {'model_type': model_type, 'reason': reason, 'expected_evaluations': expected,
                                'auto_model_threshold': common_m['auto_model_threshold'], 'Ngen': self.Ngen,
                                'population_size': N}
        if self.verbose:
            print(f"Surrogate model: {model_type} ({reason})")

    @staticmethod
    def _merge_args(name, given, defaults):
        """Defaults updated with the given dictionary; keys not in the defaults are rejected."""
        merged = dict(defaults)
        if given:
            unknown = set(given) - set(defaults)
            if unknown:
                raise ValueError(f"Unknown keys in {name}: {sorted(unknown)}. Allowed keys: {sorted(defaults)}")
            merged.update(given)
        return merged

    def _validate_model_args(self):
        """Check values of the model settings that the merge cannot check"""
        if self.model_type == "Neural-Network":
            a = self.model_args
            allowed_act = ['relu', 'softmax', 'tanh', 'silu', 'sigmoid']
            if a['activation_func'] not in allowed_act:
                raise ValueError(f"model_args['activation_func'] must be one of {allowed_act}. Got: {a['activation_func']}")
            if not 0 < a['min_learning_rate'] <= a['retrain_learning_rate']:
                raise ValueError("model_args: need 0 < min_learning_rate <= retrain_learning_rate")
            if not a['min_learning_rate'] <= a['learning_rate']:
                raise ValueError("model_args: need min_learning_rate <= learning_rate")
            for k in ('batch_size', 'batch_min', 'batch_max'):
                if int(a[k]) != a[k] or a[k] < 1:
                    raise ValueError(f"model_args['{k}'] must be an integer >= 1. Got: {a[k]}")
            if not a['batch_min'] <= a['batch_max']:
                raise ValueError("model_args: need batch_min <= batch_max")
            if not a['batch_target'] > 0:
                raise ValueError("model_args['batch_target'] must be positive")
            if not 0 <= a['dropout_rate'] < 1:
                raise ValueError(f"model_args['dropout_rate'] must be in [0, 1). Got: {a['dropout_rate']}")
            t = a['input_transforms']
            if t is not None:
                if (isinstance(t, str) or not hasattr(t, '__iter__') or len(list(t)) == 0
                        or any(v not in PerInputTransform.TYPES for v in t) or len(set(t)) != len(list(t))):
                    raise ValueError(f"model_args['input_transforms'] must be None or a non-empty list of distinct "
                                     f"values from {list(PerInputTransform.TYPES)}. Got: {t!r}")
                if not 0 < a['input_transform_min_width'] <= min(a['input_transform_sigmoid_width'],
                                                                 a['input_transform_gaussian_width']):
                    raise ValueError("model_args: need 0 < input_transform_min_width <= input_transform_sigmoid_width "
                                     "and <= input_transform_gaussian_width")
                if not a['input_transform_log_limit'] > 0 or not a['input_transform_margin'] >= 0:
                    raise ValueError("model_args: need input_transform_log_limit > 0 and input_transform_margin >= 0")
        # RBF without a shape parameter (epsilon): only the scale-free kernels are allowed
        rbf_kernels = ['linear', 'thin_plate_spline', 'cubic', 'quintic']
        if self.model_type == "Radial-Basis-Functions" and self.model_args['kernel'] not in rbf_kernels:
            raise ValueError(f"RBF kernel must be one of {rbf_kernels}. Got: {self.model_args['kernel']}")

    def _validate_adap_samp_args(self):
        """Check values of the adaptive sampling settings"""
        n_cand = self.adap_samp_args['N_candidates']
        if n_cand is not None and (int(n_cand) != n_cand or n_cand <= 0):
            raise ValueError("adap_samp_args['N_candidates'] must be None (automatic size) or a positive integer")
        if self.adap_samp_type == "kNN-Residual-Error":
            if int(self.adap_samp_args['knn_k']) <= 0:
                raise ValueError("adap_samp_args['knn_k'] must be positive")
            if not 0 <= self.adap_samp_args['knn_error_weight'] <= 1:
                raise ValueError("adap_samp_args['knn_error_weight'] must be between 0 and 1")
        if self.adap_samp_type == "Dropout-Epistemic-Uncertainty":
            if int(self.adap_samp_args['mc_passes']) != self.adap_samp_args['mc_passes'] or self.adap_samp_args['mc_passes'] < 2:
                raise ValueError("adap_samp_args['mc_passes'] must be an integer >= 2")
            if not self.model_args['dropout_rate'] > 0:
                raise ValueError("adap_samp_type='Dropout-Epistemic-Uncertainty' needs model_args['dropout_rate'] > 0")
        if self.adap_samp_type == "Maximin-Distance-Bests" and not self.adap_samp_args['shortlist_factor'] >= 1:
            raise ValueError("adap_samp_args['shortlist_factor'] must be >= 1")

    def _default_adap_samp_args(self, adap_samp_type=None):
        """Default type-specific adaptive sampling settings (without the common keys of ADAP_COMMON)"""
        adap_samp_type = adap_samp_type or self.adap_samp_type
        # N_candidates: size of the candidate pool (scrambled Sobol points) the adaptive points are chosen from;
        # None: clip(max(1500 * NDIM, 200 * n_adapt), 5000, 50000), see _n_candidates()
        args = {'N_candidates': None}
        if adap_samp_type == "kNN-Residual-Error":
            args.update({
                'knn_k': 5,               # Number of neighbors to consider
                'knn_error_weight': 1.0   # Weight of the kNN residual vs. model uncertainty in the score
            })
        elif adap_samp_type == "Dropout-Epistemic-Uncertainty":
            args.update({
                'mc_passes': 50,          # stochastic forward passes (dropout active) per candidate
                'mc_chunk_size': 10000    # candidates per forward pass (memory: chunk x widest layer floats)
            })
        elif adap_samp_type == "Maximin-Distance-Bests":
            args.update({
                'shortlist_factor': 4.0   # maximin shortlist size = ceil(shortlist_factor x n_adapt)
            })
        return args

    def _validate_bounds(self, points):
        """Validate that points are within bounds"""
        for point in points:
            for j, (key, bound_info) in enumerate(self.bounds.items()):
                var_type, lower, upper = bound_info
                if not (lower <= point[j] <= upper):
                    raise ValueError(f"Point {point} violates bounds for {key}: [{lower}, {upper}]")
                    
    def _default_model_args(self, model_type=None):
        """Default type-specific model settings (without the common keys of MODEL_COMMON)"""
        model_type = model_type or self.model_type
        if model_type == "Gaussian-Process":
            return {
                'kernel': Matern(length_scale=1.0, nu=1.5),  # once differentiable: follows sharper minima than nu=2.5
                'alpha': 1e-10,  # noise variance (scaled units): fine resolution for deterministic fitness functions
                'n_restarts_optimizer': 10
            }
        elif model_type == "Neural-Network":
            return {
                'hidden_layers': [256, 256, 256, 256],
                'activation_func': 'silu',  # hidden layers only (relu, softmax, tanh, silu, sigmoid); output layer is linear
                'optimizer': 'adam',
                'learning_rate': 1e-3,      # starting learning rate of the first training (initial training set)
                'retrain_learning_rate': 1.25e-4,  # starting learning rate of every retraining (warm-started model)
                'batch_size': 32,           # mini-batch size with batch_size_calculation='constant'
                'batch_size_calculation': 'auto_increase',  # 'constant': batch_size in every training; 'auto_increase':
                                            # b = clip(2^round(log2(n / batch_target)), batch_min, batch_max) from the
                                            # n samples trained on in that training (_batch_size_for)
                'batch_target': 250,        # 'auto_increase': target number of steps per epoch
                'batch_min': 4,             # 'auto_increase': smallest batch size
                'batch_max': 256,           # 'auto_increase': largest batch size
                'max_epochs': 1000,         # maximum epochs per training period
                'lr_patience': 30,          # epochs without validation improvement before halving the learning rate
                'min_learning_rate': 5e-5,  # stop when the next halving would go below this
                'validation_split': 0.2,    # share of the initial sample kept out of training as fixed validation
                'dropout_rate': 0.0,        # Dropout layer after every hidden layer, active in training only (0: none);
                                            # needed > 0 by adap_samp_type 'Dropout-Epistemic-Uncertainty' (MC dropout)
                'input_transforms': ['identity', 'warp', 'sigmoid', 'gaussian'],  # first layer with these features
                                            # per input (PerInputTransform.TYPES; default: all four, 4 x NDIM features,
                                            # user decision 2026-10-21); the network then gets every input scaled to
                                            # [0, 1] by its bounds (other parts of the class keep using the standardized
                                            # inputs: adaptive sampling, skip_close_evals, GP, RBF). None: no layer,
                                            # inputs standardized (the behavior of SurrogateModel_v12)
                'input_transform_min_width': 0.002,  # smallest sigmoid / Gaussian width (scaled input units)
                'input_transform_log_limit': 5.0,    # log a, log b, log tau, log s clipped to [-5, 5]
                'input_transform_margin': 0.25,      # sigmoid / Gaussian positions kept within [-0.25, 1.25]
                'input_transform_sigmoid_width': 0.25,   # starting sigmoid width tau (start position 0.5)
                'input_transform_gaussian_width': 0.5    # starting Gaussian width s (start position 0.5)
            }
        elif model_type == "Radial-Basis-Functions":
            return {
                'kernel': 'cubic',  # Options: 'linear', 'thin_plate_spline', 'cubic', 'quintic'
                'smoothing': 0.0  # Smoothing parameter (0: exact interpolation)
            }
    
    def _generate_initial_samples(self):
        """Generate initial samples using specified sampling method"""
        if self.verbose:
            print(f"Generating {self.init_samp_size} initial samples using {self.init_samp}")
        
        samples = []
        
        if self.init_samp == "Latin-Hypercube":
            sampler = qmc.LatinHypercube(d=self.NDIM, seed=self.rng)
            unit_samples = sampler.random(n=self.init_samp_size)
        elif self.init_samp == "Sobol":
            sampler = qmc.Sobol(d=self.NDIM, scramble=True, seed=self.rng)
            unit_samples = sampler.random(n=self.init_samp_size)
        
        # Transform unit samples to actual bounds
        for i in range(self.init_samp_size):
            sample = []
            for j, (key, bound_info) in enumerate(self.bounds.items()):
                var_type, lower, upper = bound_info
                val = unit_samples[i, j] * (upper - lower) + lower
                if var_type == "int":
                    val = int(round(val))
                sample.append(val)
            samples.append(sample)
        
        self._validate_bounds(samples) 
        return samples
    
    def _generate_permanent_test_set(self):
        """Generate permanent test set for global error calculation"""
        if self.verbose:
            print(f"Generating permanent test set of {self.perma_test_size} points")
        
        test_samples = []

        for _ in range(self.perma_test_size):
            sample = []
            for key, bound_info in self.bounds.items():
                var_type, lower, upper = bound_info
                if var_type == "int":
                    val = int(self.rng.integers(lower, upper + 1))
                else:
                    val = self.rng.uniform(lower, upper)
                sample.append(val)
            test_samples.append(sample)
        
        self._validate_bounds(test_samples)
        return test_samples
    
    def _run_fitness_function(self, solutions):
        """Run fitness function on solutions with parallel processing if ncores > 1"""
        try:
            solutions = self._decode_points(solutions)  # fit_func works in the original variable space
            if self.ncores == 1:
                results = []
                for sol in solutions:
                    results.append(self.fit_func(sol))
            else:
                results = Parallel(n_jobs=self.ncores, backend='loky')(
                    delayed(self.fit_func)(sol) for sol in solutions
                )
        except Exception as e:
            raise RuntimeError(f"Fitness function evaluation failed: {str(e)}")
        return self._as_fitness(results)

    def _encode_points(self, X):
        """Points in the original variable space (list of lists) -> encoded (grid values as indices); no grid: X."""
        if not self.grid_flag:
            return X
        return [encode_grid_indv_to_discrete(list(x), self.orig_bounds, self.bounds_map) for x in X]

    def _decode_points(self, X):
        """Encoded points (list of lists) -> original variable space (grid values, int variables as int); no grid: X."""
        if not self.grid_flag:
            return X
        types = [b[0] for b in self.bounds.values()]
        return [decode_discrete_to_grid([int(round(v)) if t == 'int' else v for v, t in zip(x, types)],
                                        self.orig_bounds, self.bounds_map) for x in X]

    def _as_fitness(self, results):
        """
        Fitness returns (from fit_func, or given to tell()) -> list of lists, shape (n, NOUT), floats.
        A scalar return (single objective) becomes [y].
        """
        out = [[float(v) for v in np.atleast_1d(r)] for r in results]
        # Every call: all points return the same number of outputs, NOUT once it is known
        expected = self.NOUT if self.NOUT is not None else (len(out[0]) if out else None)
        bad = [i for i, y in enumerate(out) if len(y) != expected]
        if bad:
            raise ValueError(f"Fitness function returned {len(out[bad[0]])} values for point {bad[0]}, expected "
                             f"{expected}" + (" (length of const_args['obj_const_list'])" if self.obj_const_list else ""))
        return out
    
    def _create_model(self):
        """Create surrogate model based on model_type"""
        if self.model_type == "Gaussian-Process":
            p = self.model_args
            # Optimizer restarts are seeded from self.rng, so runs are reproducible
            self.model = GaussianProcessRegressor(kernel=p['kernel'], alpha=p['alpha'],
                                                  n_restarts_optimizer=p['n_restarts_optimizer'],
                                                  random_state=int(self.rng.integers(2**31 - 1)))
        elif self.model_type == "Neural-Network":
            self.model = self._create_neural_network()
        elif self.model_type == "Radial-Basis-Functions":
            # RBF will be created during training since it needs the data
            self.model = None
    
    def _create_neural_network(self):
        """Create TensorFlow neural network model"""
        model = tf.keras.Sequential()

        # Weight initializers seeded from self.rng so that the initial weights are reproducible
        def _init():
            return tf.keras.initializers.GlorotUniform(seed=int(self.rng.integers(2**31 - 1)))

        # Input: shape (batch, NDIM)
        model.add(tf.keras.Input(shape=(self.NDIM,)))

        # Optional input transformation layer: (batch, NDIM) inputs scaled to [0, 1] -> (batch, NDIM x T) features
        a = self.model_args
        if a['input_transforms'] is not None:
            model.add(PerInputTransform(a['input_transforms'], min_width=a['input_transform_min_width'],
                                        log_limit=a['input_transform_log_limit'], margin=a['input_transform_margin'],
                                        sigmoid_width=a['input_transform_sigmoid_width'],
                                        gaussian_width=a['input_transform_gaussian_width'], name="input_transform"))

        # Hidden layers, each followed by Dropout when dropout_rate > 0 (masks seeded from self.rng; active only
        # when the model is called with training=True: training steps and MC dropout sampling)
        rate = float(self.model_args['dropout_rate'])
        for units in self.model_args['hidden_layers']:
            model.add(tf.keras.layers.Dense(units, activation=self.model_args['activation_func'],
                                            kernel_initializer=_init()))
            if rate > 0:
                model.add(tf.keras.layers.Dropout(rate, seed=int(self.rng.integers(2**31 - 1))))

        # Output layer: linear, shape (batch, NOUT)
        model.add(tf.keras.layers.Dense(self.NOUT, activation='linear', kernel_initializer=_init()))
        
        # Compile model (MSE loss on standardized outputs)
        optimizer = tf.keras.optimizers.Adam(learning_rate=self.model_args['learning_rate'])
        model.compile(optimizer=optimizer, loss='mse')
        
        return model
    
    def _nn_inputs(self, X):
        """
        Inputs of the Neural-Network, shape (n, NDIM): standardized with scaler_X, or, with an input transformation
        layer (model_args['input_transforms']), scaled to [0, 1] by the variable bounds.
        """
        X = np.asarray(X, dtype=float)
        if self.model_args.get('input_transforms') is None:
            return self.scaler_X.transform(X)
        lower = np.array([b[1] for b in self.bounds.values()], dtype=float)  # (NDIM,)
        upper = np.array([b[2] for b in self.bounds.values()], dtype=float)
        return (X - lower) / (upper - lower)

    def _input_transform_parameters(self):
        """Learned parameters of the input transformation layer ({name: list of NDIM floats}), or None"""
        if self.model_type != "Neural-Network" or self.model is None:
            return None
        for layer in self.model.layers:
            if isinstance(layer, PerInputTransform):
                return layer.parameters()
        return None

    def _fit_scalers(self, X, y):
        """
        Fit the input and output standard scalers. Called once, on the initial training set and the
        permanent test set.

        X : list of lists, shape (n, NDIM); y : list of lists, shape (n, NOUT).
        Each column (variable / objective) gets its own mean and standard deviation.
        """
        self.scaler_X = StandardScaler().fit(np.array(X))
        self.scaler_y = StandardScaler().fit(np.array(y))
        if self.verbose:
            print(f"Scalers fitted on {len(X)} initial samples "
                  f"(y mean: {self.scaler_y.mean_}, y std: {self.scaler_y.scale_})")

    @property
    def held_X(self):
        """All held points, oldest generation first; shape (n_held, NDIM)"""
        return [x for g in self.held for x in g['X']]

    @property
    def held_y(self):
        """Real fitnesses of the held points; shape (n_held, NOUT)"""
        return [y for g in self.held for y in g['y']]

    def _all_evaluated(self):
        """All really evaluated points except the permanent test set: (X (n, NDIM), y (n, NOUT)) lists"""
        X = self.training_X + self.held_X + self.val_local_X + self.val_adapt_X + self.val_init_X
        y = self.training_y + self.held_y + self.val_local_y + self.val_adapt_y + self.val_init_y
        return X, y

    def _real_value_lookup(self):
        """
        Lookup of real results over all really evaluated points (all containers + permanent test set).

        Returns a function f(X) -> list with, for each point of X (shape (n, NDIM)), the stored real
        fitness (list of length NOUT) or None. A point matches an exact duplicate; with
        skip_close_evals=True it also matches the nearest old point whose standardized inputs all
        lie within +-delta_conv (Chebyshev distance on scaler_X-standardized inputs).
        """
        arch_X, arch_y = self._all_evaluated()
        arch_X = arch_X + list(self.perma_test_set or [])
        arch_y = arch_y + list(self.perma_test_fitness or [])
        exact = {tuple(float(v) for v in x): list(y) for x, y in zip(arch_X, arch_y)}
        tree = None
        if self.skip_close_evals and arch_X:
            tree = cKDTree(self.scaler_X.transform(np.array(arch_X, dtype=float)))

        def lookup(X):
            out = [exact.get(tuple(float(v) for v in x)) for x in X]
            if tree is not None:
                missing = [k for k, v in enumerate(out) if v is None]
                if missing:
                    Xs = self.scaler_X.transform(np.array([X[k] for k in missing], dtype=float))
                    dist, idx = tree.query(Xs, k=1, p=np.inf)  # Chebyshev distance, standardized units
                    for k, d, j in zip(missing, dist, idx):
                        if d <= self.delta_conv:
                            out[k] = list(arch_y[j])
            return out
        return lookup

    def _train_model(self, first_run=False, n_current=0):
        """
        Train the surrogate model on the training pool (self.training_X, self.training_y).

        :param first_run: (bool) True only for the very first training on the initial sample (always the whole pool).
        :param n_current: (int) Number of points that entered the training pool since the last training; they are the last n_current entries of the pool. Used by retrain_mode="replay_buffer".
        """
        train_X = self.training_X
        train_y = self.training_y
        self._last_train_composition = {'n_current': len(train_X), 'n_replay': 0}

        if self.retrain_mode == "replay_buffer" and not first_run:
            # Current data = the last n_current pool entries; replay = random sample of the rest
            n_rest = len(train_X) - n_current
            n_replay = min(max(n_current, self.initial_n_real or 0), n_rest)
            replay_idx = self.rng.choice(n_rest, size=n_replay, replace=False)
            train_X = list(train_X[n_rest:]) + [train_X[i] for i in replay_idx]
            train_y = list(train_y[n_rest:]) + [train_y[i] for i in replay_idx]
            self._last_train_composition = {'n_current': n_current, 'n_replay': n_replay}

        if self.verbose:
            comp = self._last_train_composition
            what = (f"{comp['n_current']} current + {comp['n_replay']} replay"
                    if self.retrain_mode == "replay_buffer" and not first_run else "whole pool")
            print(f"Training {self.model_type} model with {len(train_X)} samples "
                  f"({'first run' if first_run else 'retrain gen ' + str(self.generation)}; {what})")
        if len(train_X) < 2:
            raise ValueError("Need at least 2 training samples to train model")
        
        try:
            X = np.array(train_X)  # shape (n_train, NDIM)
            y = np.array(train_y)  # shape (n_train, NOUT)

            # Shuffle training data
            indices = self.rng.permutation(len(X))
            X = X[indices]
            y = y[indices]

            # Scale data with the scalers fitted once on the initial sample (never refitted here)
            if self.scaler_X is None or self.scaler_y is None:
                raise RuntimeError("Scalers are not fitted; _fit_scalers() must run on the initial sample first")
            X_scaled = self.scaler_X.transform(X)
            y_scaled  = self.scaler_y.transform(y)

            if self.model_type == "Gaussian-Process":
                self.model.fit(X_scaled, y_scaled)
            elif self.model_type == "Neural-Network":
                # Validation: unseen points only, three sources concatenated without weighting
                val_sources = {}
                for name, (vX, vy) in [("local", (self.val_local_X, self.val_local_y)),
                                       ("adapt", (self.val_adapt_X, self.val_adapt_y)),
                                       ("init", (self.val_init_X, self.val_init_y))]:
                    if len(vX) > 0:
                        val_sources[name] = (self._nn_inputs(np.array(vX)),
                                             self.scaler_y.transform(np.array(vy)))
                self._train_neural_network(self._nn_inputs(X), y_scaled, val_sources, first_run=first_run)
            elif self.model_type == "Radial-Basis-Functions":
                # RBF interpolation can produce a singular system when training
                # points are nearly identical (e.g. after many migration
                # injections or adaptive sampling in a tight region).
                # We retry with progressively larger smoothing (regularization)
                # before giving up, so a single cycle does not crash the run.
                self.model = []
                base_smoothing = self.model_args['smoothing']

                for obj in range(self.NOUT):
                    rbf = None
                    # Retry schedule: try base smoothing first, then escalate.
                    smoothing_schedule = [
                        base_smoothing,
                        max(base_smoothing, 1e-6),
                        max(base_smoothing, 1e-4),
                        max(base_smoothing, 1e-2),
                        max(base_smoothing, 0.1),
                        max(base_smoothing, 1.0),
                    ]
                    # Deduplicate while preserving order
                    seen = []
                    for s in smoothing_schedule:
                        if s not in seen:
                            seen.append(s)
                    smoothing_schedule = seen

                    last_exc = None
                    for smoothing_val in smoothing_schedule:
                        try:
                            rbf = RBFInterpolator(
                                X_scaled,
                                y_scaled[:, obj],
                                kernel=self.model_args['kernel'],
                                smoothing=smoothing_val,
                            )
                            if smoothing_val > base_smoothing and self.verbose:
                                print(
                                    f"  RBF obj {obj}: singular matrix resolved "
                                    f"with smoothing={smoothing_val:.2e}"
                                )
                            break  # success
                        except Exception as exc:
                            last_exc = exc
                            continue

                    if rbf is None:
                        # All smoothing values failed — deduplicate training
                        # data as a last resort and try once more with max
                        # smoothing.
                        unique_X, unique_idx = np.unique(
                            X_scaled, axis=0, return_index=True
                        )
                        unique_y = y_scaled[unique_idx, obj]
                        if len(unique_X) < 2:
                            raise RuntimeError(
                                f"RBF training failed for objective {obj}: "
                                f"fewer than 2 unique training points after "
                                f"deduplication. Original error: {last_exc}"
                            )
                        try:
                            rbf = RBFInterpolator(
                                unique_X,
                                unique_y,
                                kernel=self.model_args['kernel'],
                                smoothing=smoothing_schedule[-1],
                            )
                            if self.verbose:
                                print(
                                    f"  RBF obj {obj}: trained on "
                                    f"{len(unique_X)} deduplicated points "
                                    f"(original: {len(X_scaled)})."
                                )
                        except Exception as exc:
                            raise RuntimeError(
                                f"RBF training failed for objective {obj} "
                                f"after all retries: {exc}"
                            )
                    self.model.append(rbf)
        except Exception as e:
            raise RuntimeError(f"Model training failed: {str(e)}")
    
    @staticmethod
    def _auto_batch_size(n, batch_target, batch_min, batch_max):
        """b = clip(2^round(log2(n / batch_target)), batch_min, batch_max); halves rounded up (monotone in n)"""
        if n < 1:
            return int(batch_min)
        k = math.floor(math.log2(n / batch_target) + 0.5)
        return int(min(max(2 ** k, batch_min), batch_max))

    def _batch_size_for(self, n):
        """NN mini-batch size of a training on n samples (model_args['batch_size_calculation'])"""
        p = self.model_args
        if p['batch_size_calculation'] == "auto_increase":
            return self._auto_batch_size(n, p['batch_target'], p['batch_min'], p['batch_max'])
        return int(p['batch_size'])

    def _train_neural_network(self, X_scaled, y_scaled, val_sources, first_run=False):
        """
        One NN training period, warm-started from the current weights.

        X_scaled : np.ndarray, shape (n_train, NDIM); y_scaled : np.ndarray, shape (n_train, NOUT),
        both standardized; all of it is used for training.
        val_sources : dict, source name ('local', 'adapt', 'init') -> (X (n_s, NDIM), y (n_s, NOUT)),
        standardized, unseen by every earlier training; concatenated without weighting.
        The learning rate starts at learning_rate (first training) or retrain_learning_rate (retraining) and is halved after lr_patience epochs without
        validation improvement; training stops when the next halving would go below
        min_learning_rate, or at max_epochs. The weights with the lowest validation loss are kept,
        including the starting weights (epoch 0).
        """
        p = self.model_args
        if not val_sources:
            raise RuntimeError("NN training needs a validation set (no validation source available)")

        names = list(val_sources.keys())
        sizes = [len(val_sources[k][0]) for k in names]
        bounds_ = np.cumsum([0] + sizes)
        slices = {k: slice(bounds_[i], bounds_[i + 1]) for i, k in enumerate(names)}
        X_val = tf.constant(np.concatenate([val_sources[k][0] for k in names]), dtype=tf.float32)  # (n_val, NDIM)
        y_val = tf.constant(np.concatenate([val_sources[k][1] for k in names]), dtype=tf.float32)  # (n_val, NOUT)
        X_tr = X_scaled.astype(np.float32)  # (n_tr, NDIM)
        y_tr = y_scaled.astype(np.float32)  # (n_tr, NOUT)

        # Fresh optimizer every training period (learning rate restarts, Adam moments reset: the training data
        # change between periods); weights are kept. The first training starts at learning_rate, every
        # retraining of the warm-started model at retrain_learning_rate.
        lr = float(p['learning_rate'] if first_run else p['retrain_learning_rate'])
        optimizer = tf.keras.optimizers.get({'class_name': p['optimizer'], 'config': {'learning_rate': lr}})
        optimizer.build(self.model.trainable_variables)
        model = self.model

        @tf.function(reduce_retracing=True)
        def train_step(xb, yb):
            with tf.GradientTape() as tape:
                loss = tf.reduce_mean(tf.square(model(xb, training=True) - yb))  # MSE
            grads = tape.gradient(loss, model.trainable_variables)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))

        @tf.function(reduce_retracing=True)
        def val_point_errors():
            # Squared error averaged over objectives, per validation point; shape (n_val,)
            return tf.reduce_mean(tf.square(model(X_val, training=False) - y_val), axis=1)

        def val_losses():
            e = val_point_errors().numpy()
            return float(e.mean()), {k: float(e[sl].mean()) for k, sl in slices.items()}

        # Epoch 0: the starting weights are the first candidate for the best weights
        best_loss, start_per_source = val_losses()
        start_loss, best_per_source = best_loss, start_per_source
        best_weights = model.get_weights()
        best_epoch, best_lr = 0, lr
        lr_log = [(0, lr)]  # (epoch at which this learning rate starts, learning rate)
        epochs_since_improvement = 0
        batch_size = self._batch_size_for(len(X_tr))
        epoch = 0
        t_start = time.perf_counter()

        for epoch in range(1, int(p['max_epochs']) + 1):
            order = self.rng.permutation(len(X_tr))  # reshuffled every epoch
            for start in range(0, len(order), batch_size):
                idx = order[start:start + batch_size]
                train_step(X_tr[idx], y_tr[idx])

            loss, per_source = val_losses()
            if loss < best_loss:
                best_loss, best_per_source = loss, per_source
                best_weights, best_epoch, best_lr = model.get_weights(), epoch, lr
                epochs_since_improvement = 0
            else:
                epochs_since_improvement += 1

            if epochs_since_improvement >= int(p['lr_patience']):
                if lr / 2.0 < float(p['min_learning_rate']):
                    break  # the next halving would go below the minimum learning rate
                lr /= 2.0
                optimizer.learning_rate.assign(lr)
                lr_log.append((epoch, lr))
                epochs_since_improvement = 0

        model.set_weights(best_weights)
        train_time = time.perf_counter() - t_start  # epoch loop only (wall clock; not used in any decision)

        record = {'generation': self.generation, 'n_train': len(X_tr), 'batch_size': batch_size,
                  'input_transform_params': self._input_transform_parameters(),
                  'train_time_s': train_time, 'n_val': int(sum(sizes)),
                  'n_val_per_source': dict(zip(names, sizes)),
                  'epochs_run': epoch, 'best_epoch': best_epoch, 'lr_at_best': best_lr,
                  'epoch0_won': best_epoch == 0,
                  'val_loss_start': start_loss, 'val_loss_best': best_loss,
                  'val_loss_start_per_source': start_per_source, 'val_loss_best_per_source': best_per_source,
                  'lr_log': lr_log}
        self.training_history.append(record)
        if self.verbose:
            lr_text = " -> ".join(f"{l:.3g}@{e}" for e, l in lr_log)
            src_text = ", ".join(f"{k} {n}: {start_per_source[k]:.3g}->{best_per_source[k]:.3g}"
                                 for k, n in zip(names, sizes))
            print(f"  NN training: {len(X_tr)} train, batch {batch_size}, {epoch} epochs ({train_time:.1f} s), best epoch {best_epoch} (lr {best_lr:.3g}), "
                  f"val loss {start_loss:.4g} -> {best_loss:.4g} [{src_text}], lr: {lr_text}")

    def _predict(self, X):
        """Predict using surrogate model"""
        X = np.array(X)
        X_scaled = self.scaler_X.transform(X)
        
        if self.model_type == "Gaussian-Process":
            y_pred_scaled, std = self.model.predict(X_scaled, return_std=True)
            # sklearn returns shape (n,) for a single objective; keep (n, NOUT)
            y_pred_scaled = np.asarray(y_pred_scaled).reshape(len(X_scaled), -1)
            y_pred = self.scaler_y.inverse_transform(y_pred_scaled)
            # std back to original units: shape (n, NOUT) multiplies per objective, shape (n,) only when NOUT == 1
            std = std * self.scaler_y.scale_ if std.ndim == 2 else std * self.scaler_y.scale_[0]
            return y_pred, std
        elif self.model_type == "Neural-Network":
            y_pred_scaled = self.model.predict(self._nn_inputs(X), verbose=0)
            y_pred = self.scaler_y.inverse_transform(y_pred_scaled)
            return y_pred, None
        elif self.model_type == "Radial-Basis-Functions":
            # Predict using each RBF model
            y_pred_scaled = np.zeros((X_scaled.shape[0], self.NOUT))
            for obj in range(self.NOUT):
                y_pred_scaled[:, obj] = self.model[obj](X_scaled)
            
            y_pred = self.scaler_y.inverse_transform(y_pred_scaled)
            return y_pred, None  # RBF doesn't provide uncertainty estimates
    
    def _adaptive_sampling(self, n_points, selected_opt_points=None):
        """
        Select points for adaptive sampling.

        :param n_points: (int) Number of adaptive points to return.
        :param selected_opt_points: (list of lists, shape (n_opt, NDIM), or None) Population points selected for real evaluation in this generation. Used by Maximin-Distance as part of the reference set.
        """
        if self.verbose:
            print(f"Performing {self.adap_samp_type} adaptive sampling for {n_points} points")
        
        # Candidate pool: float array, shape (n_candidates, NDIM)
        candidates = self._candidate_pool(self._n_candidates(n_points))
        
        if self.adap_samp_type == "Expected-Improvement":
            selected_points = self._expected_improvement_sampling(candidates, n_points)
        elif self.adap_samp_type == "Error-Maximization":
            selected_points = self._error_maximization_sampling(candidates, n_points)
        elif self.adap_samp_type == "Maximin-Distance":
            selected_points = self._maximin_distance_sampling(candidates, n_points, selected_opt_points)
        elif self.adap_samp_type == "kNN-Residual-Error":
            selected_points = self._knn_residual_error_sampling(candidates, n_points)
        elif self.adap_samp_type == "Dropout-Epistemic-Uncertainty":
            selected_points = self._dropout_uncertainty_sampling(candidates, n_points)
        elif self.adap_samp_type == "Maximin-Distance-Bests":
            selected_points = self._maximin_distance_bests_sampling(candidates, n_points, selected_opt_points)

        # Selected rows -> points in the original variable space (int variables as Python int)
        selected_points = [self._to_point(x) for x in selected_points]
        self._validate_bounds(selected_points)
        return selected_points

    def _n_candidates(self, n_points):
        """
        Size of the candidate pool for n_points adaptive points: adap_samp_args['N_candidates'] when given, else
        clip(max(1500 * NDIM, 200 * n_points), 5000, 50000); at least n_points. When all variables are integers,
        at most the number of distinct points.
        """
        given = self.adap_samp_args['N_candidates']
        if given is not None:
            n = int(given)
        else:
            n = int(np.clip(max(1500 * self.NDIM, 200 * n_points), 5000, 50000))
        n = max(n, n_points)
        if all(b[0] == 'int' for b in self.bounds.values()):
            n = min(n, math.prod(int(b[2]) - int(b[1]) + 1 for b in self.bounds.values()))
        return n

    def _candidate_pool(self, n):
        """
        Candidate points for adaptive sampling, float array of shape (n, NDIM): the first n points of a scrambled
        Sobol sequence (self.rng) scaled to the bounds; integer variables take each of their values with equal
        probability. When all variables are integers and n equals the number of distinct points, all of them.
        """
        bounds = list(self.bounds.values())
        lower = np.array([b[1] for b in bounds], dtype=float)  # (NDIM,)
        upper = np.array([b[2] for b in bounds], dtype=float)
        is_int = np.array([b[0] == 'int' for b in bounds])
        if is_int.all() and n == math.prod(int(b[2]) - int(b[1]) + 1 for b in bounds):
            return np.array(list(itertools.product(*[range(int(b[1]), int(b[2]) + 1) for b in bounds])), dtype=float)
        u = qmc.Sobol(d=self.NDIM, scramble=True, seed=self.rng).random_base2(int(math.ceil(math.log2(max(n, 2)))))[:n]
        X = lower + u * (upper - lower)
        X[:, is_int] = np.minimum(np.floor(lower[is_int] + u[:, is_int] * (upper[is_int] - lower[is_int] + 1)),
                                  upper[is_int])
        return X

    def _to_point(self, x):
        """Row of a candidate array -> list in the original variable space (int variables as Python int)."""
        return [int(round(v)) if b[0] == 'int' else float(v) for v, b in zip(x, self.bounds.values())]
    
    def _expected_improvement_sampling(self, candidates, n_points):
        """Expected Improvement sampling strategy"""
        if self.model_type != "Gaussian-Process":
            raise ValueError("Expected Improvement sampling can only be used with Gaussian-Process")
        
        pred_mean, pred_std = self._predict(candidates)
        
        # Calculate current best (considering mode); shape (NOUT,), only the objective columns obj_idx are used
        if self.mode == "min":
            current_best = np.min(self.training_y, axis=0)
        else:
            current_best = np.max(self.training_y, axis=0)
        
        # Calculate EI for each objective (simple sum for multi-objective)
        ei_scores = []
        for i in range(len(candidates)):
            ei_total = 0
            for obj in self.obj_idx:
                if self.mode == "min":
                    improvement = current_best[obj] - pred_mean[i, obj]
                else:
                    improvement = pred_mean[i, obj] - current_best[obj]
                
                # Handle multi-objective case - pred_std might be 2D, depending on the model type.
                if pred_std.ndim == 2:
                    std_val = pred_std[i, obj] if pred_std.shape[1] > obj else pred_std[i, 0]
                else:
                    std_val = pred_std[i]

                if std_val > 1e-6:
                    z = improvement / std_val
                    ei = improvement * self._normal_cdf(z) + std_val * self._normal_pdf(z)
                    ei_total += max(0, ei)
            
            ei_scores.append(ei_total)
        
        # Select top n_points
        selected_indices = np.argsort(ei_scores)[-n_points:]
        return [candidates[i] for i in selected_indices]
    
    def _error_maximization_sampling(self, candidates, n_points):
        """Error Maximization sampling strategy"""
        if self.model_type != "Gaussian-Process":
            raise ValueError("Error maximization sampling can only be used with Gaussian-Process")

        pred_mean, pred_std = self._predict(candidates)
        
        if pred_std is not None:
            # Standardized units (scaler_y), so outputs with different ranges weigh equally in the mean
            pred_std = pred_std / (self.scaler_y.scale_ if pred_std.ndim == 2 else self.scaler_y.scale_[0])
            # Use prediction uncertainty for GP
            if pred_std.ndim == 2:
                # Multi-objective case - average uncertainty across objectives
                uncertainty_scores = np.mean(pred_std, axis=1)
            else:
                # Single objective or scalar uncertainty
                uncertainty_scores = pred_std
        
        # Select top n_points with highest uncertainty
        selected_indices = np.argsort(uncertainty_scores)[-n_points:]
        return [candidates[i] for i in selected_indices]

    def _maximin_distance_sampling(self, candidates, n_points, selected_opt_points=None):
        """
        Space-filling adaptive sampling, one point at a time (greedy maximin).

        Reference set = all evaluated points except the permanent test set (training pool, held,
        validation points) + this generation's selected population points. Each candidate is scored by its distance to the nearest reference point; the
        candidate with the largest score is chosen and joins the reference set before the next
        pick. Unchosen candidates are never compared with each other. Distances are measured
        on standardized inputs (self.scaler_X).

        candidates : np.ndarray (float), shape (n_candidates, NDIM)
        selected_opt_points : list of lists, shape (n_opt, NDIM), or None
        """
        ref_points, _ = self._all_evaluated()  # training pool, held and validation points
        ref_points = list(ref_points)
        if selected_opt_points:
            ref_points += list(selected_opt_points)

        cand_s = self.scaler_X.transform(np.array(candidates, dtype=float))  # (n_candidates, NDIM)

        # Distance of every candidate to its nearest reference point; shape (n_candidates,)
        if ref_points:
            ref_s = self.scaler_X.transform(np.array(ref_points, dtype=float))  # (n_ref, NDIM)
            min_dist, _ = cKDTree(ref_s).query(cand_s, k=1)
        else:
            min_dist = np.full(len(candidates), np.inf)

        selected_indices = []
        for _ in range(n_points):
            best = int(np.argmax(min_dist))
            selected_indices.append(best)
            # The chosen point joins the reference set: update every candidate's nearest distance
            min_dist = np.minimum(min_dist, np.linalg.norm(cand_s - cand_s[best], axis=1))
            min_dist[best] = -np.inf  # never choose the same candidate twice

        if self.verbose:
            print(f"Maximin: {len(ref_points)} reference points, {len(candidates)} candidates")
        return [candidates[i] for i in selected_indices]

    def _mc_dropout_std(self, X):
        """
        MC-dropout spread of the NN prediction. X : list of lists, shape (n, NDIM).
        mc_passes forward passes with dropout active (training=True; the weights are not changed), each with new
        dropout masks. Returns the standard deviation over the passes of the standardized prediction,
        shape (n, NOUT).
        """
        T = int(self.adap_samp_args['mc_passes'])
        chunk = int(self.adap_samp_args['mc_chunk_size'])
        X_s = self._nn_inputs(np.array(X, dtype=float)).astype(np.float32)  # (n, NDIM)
        model = self.model
        forward = tf.function(lambda xb: model(xb, training=True), reduce_retracing=True)
        std = np.empty((len(X_s), self.NOUT))
        for start in range(0, len(X_s), chunk):
            xb = tf.constant(X_s[start:start + chunk])
            passes = np.stack([forward(xb).numpy() for _ in range(T)])  # (T, n_chunk, NOUT)
            std[start:start + len(xb)] = passes.std(axis=0)
        return std

    def _dropout_uncertainty_sampling(self, candidates, n_points):
        """
        Maximum dropout epistemic uncertainty: the n_points candidates with the largest MC-dropout spread
        (standard deviation over mc_passes stochastic passes, standardized outputs, mean over objectives).
        candidates : np.ndarray (float), shape (n_candidates, NDIM)
        """
        if self.model_type != "Neural-Network" or self.model_args['dropout_rate'] <= 0:
            raise ValueError("Dropout-Epistemic-Uncertainty sampling needs a Neural-Network with dropout_rate > 0")
        uncertainty = self._mc_dropout_std(candidates).mean(axis=1)  # (n_candidates,)
        selected_indices = np.argsort(-uncertainty, kind="stable")[:n_points]
        if self.verbose:
            print(f"Dropout uncertainty: chosen {uncertainty[selected_indices].min():.4g} .. "
                  f"{uncertainty[selected_indices].max():.4g}, candidate median {np.median(uncertainty):.4g}")
        return [candidates[i] for i in selected_indices]

    def _maximin_distance_bests_sampling(self, candidates, n_points, selected_opt_points=None):
        """
        Greedy maximin shortlist, then the best predicted: _maximin_distance_sampling chooses
        ceil(shortlist_factor x n_points) candidates (same reference set), the surrogate predicts them, and the
        n_points with the highest performance score (_performance_scores: ind_performance_metric over the
        shortlist for several objectives, the fitness for one; constrained objectives, _apply_constraints) are returned.
        candidates : np.ndarray (float), shape (n_candidates, NDIM)
        """
        n_short = min(len(candidates), max(n_points, int(math.ceil(self.adap_samp_args['shortlist_factor'] * n_points))))
        shortlist = self._maximin_distance_sampling(candidates, n_short, selected_opt_points)
        pred, _ = self._predict(shortlist)                  # (n_short, NOUT), original sense
        scores = self._performance_scores(self._apply_constraints(pred)[0])  # (n_short,), higher is better
        selected_indices = np.argsort(-scores, kind="stable")[:n_points]
        if self.verbose:
            print(f"Maximin bests: {n_points} best predicted of a maximin shortlist of {n_short}")
        return [shortlist[i] for i in selected_indices]

    def _knn_residual_error_sampling(self, candidates, n_points):
        """kNN residual-based error sampling strategy"""
        knn_k = int(self.adap_samp_args['knn_k'])
        knn_error_weight = self.adap_samp_args['knn_error_weight']
        if len(self.training_X) < knn_k:
            # Fall back to error maximization if not enough training points
            if self.verbose:
                print(f"Not enough training points for kNN (need {knn_k}, have {len(self.training_X)}). Using error maximization.")
            return self._error_maximization_sampling(candidates, n_points)
        
        # Get predictions and calculate residuals for training data
        training_pred, training_std = self._predict(self.training_X)
        training_actual = np.array(self.training_y)
        
        # Calculate residuals (absolute errors for each output), standardized (scaler_y) so outputs with
        # different ranges weigh equally
        residuals = np.abs(training_actual - training_pred) / self.scaler_y.scale_
        # Use mean absolute error across objectives as residual score
        residual_scores = np.mean(residuals, axis=1)
        
        # Fit kNN model on training data
        X_train = np.array(self.training_X)
        knn = NearestNeighbors(n_neighbors=min(knn_k, len(X_train)), 
                            metric='euclidean')
        knn.fit(X_train)
        
        # Score candidates based on kNN residual analysis
        candidate_scores = []
        candidates_array = np.array(candidates)
        
        # Get predictions for candidates
        candidate_pred, candidate_std = self._predict(candidates)
        if candidate_std is not None:  # standardized units, as the residuals
            candidate_std = candidate_std / (self.scaler_y.scale_ if candidate_std.ndim == 2 else self.scaler_y.scale_[0])
        
        # k nearest training neighbors of all candidates in one call; shapes (n_candidates, k)
        all_distances, all_neighbor_indices = knn.kneighbors(candidates_array)
        
        for i in range(len(candidates_array)):
            # Calculate weighted residual score based on neighbors
            neighbor_residuals = residual_scores[all_neighbor_indices[i]]
            neighbor_distances = all_distances[i]
            
            # Weight residuals by inverse distance (closer neighbors have more influence)
            # Add small epsilon to avoid division by zero
            epsilon = 1e-8
            weights = 1.0 / (neighbor_distances + epsilon)
            weights = weights / np.sum(weights)  # Normalize weights
            
            # Weighted average of neighbor residuals
            local_error_potential = np.sum(weights * neighbor_residuals)
            
            # Add model uncertainty if available (for GP models)
            uncertainty_score = 0.0
            if candidate_std is not None:
                if candidate_std.ndim == 2:
                    # Multi-objective case - average uncertainty across objectives
                    uncertainty_score = np.mean(candidate_std[i])
                else:
                    # Single objective or scalar uncertainty
                    uncertainty_score = candidate_std[i]
            
            # Combine local error potential with model uncertainty
            total_score = (knn_error_weight * local_error_potential + 
                        (1 - knn_error_weight) * uncertainty_score)
            
            candidate_scores.append(total_score)
        
        # Select top n_points with highest scores
        candidate_scores = np.array(candidate_scores)
        selected_indices = np.argsort(candidate_scores)[-n_points:]
        
        if self.verbose:
            print(f"Selected points with scores: {[candidate_scores[i] for i in selected_indices]}")
        
        return [candidates[i] for i in selected_indices]
    
    def _normal_cdf(self, x):
        """Normal cumulative distribution function"""
        return 0.5 * (1 + math.erf(x / math.sqrt(2)))
    
    def _normal_pdf(self, x):
        """Normal probability density function"""
        return math.exp(-0.5 * x**2) / math.sqrt(2 * math.pi)
    
    def _trust_ratio(self, R_min):
        """
        Trust rule: real-evaluation ratio r for a given quality value R_min (from _trust_value, per trust_rule;
        min(R²_eff,local, R²_eff,global) for the default 'min_metric').

        r = clip(r_start - (r_start - r_end) * ln[(1 - R2_start)/(1 - R_min)] / ln[(1 - R2_start)/(1 - R2_end)],
                 r_end, r_start)
        R_min <= R2_start gives r_start; R_min >= R2_end gives r_end (also avoids ln of 1 - R_min <= 0).
        """
        if R_min <= self.R2_start:
            return self.r_start
        if R_min >= self.R2_end:
            return self.r_end
        frac = np.log((1 - self.R2_start) / (1 - R_min)) / np.log((1 - self.R2_start) / (1 - self.R2_end))
        return float(np.clip(self.r_start - (self.r_start - self.r_end) * frac, self.r_end, self.r_start))

    def _trust_value(self, local_min, global_min):
        """
        Quality value the trust rule maps to r, from the local and global quality (each the minimum over objectives):
        'min_metric': min(local, global); 'average': (local + global) / 2; 'local': local.
        """
        if self.trust_rule == 'min_metric':
            return min(local_min, global_min)
        if self.trust_rule == 'average':
            return 0.5 * (local_min + global_min)
        return local_min  # 'local'

    def _update_trust_ratio(self, local_r2, global_r2):
        """
        Update of self.r_current from the latest local and global R²_eff (arrays of shape (NOUT,)); no smoothing.
        R_min = _trust_value(local, global) (trust_rule), R_max = max(local, global).
        'one_way':  r_t = min(r_{t-1}, r(R_min)).
        'two_way':  r_t = clip(r_{t-1}, r(R_max), r(R_min)) (trust_rule='min_metric' only): r falls as in
                    'one_way'; r rises to r(R_max) when even the better metric is worse than the level of r_{t-1}.
        Skipped when the local R² is not available.
        """
        if local_r2 is None or global_r2 is None:
            return
        local_min, global_min = float(np.min(local_r2)), float(np.min(global_r2))
        R_min = self._trust_value(local_min, global_min)
        R_max = max(local_min, global_min)
        r_down, r_up = self._trust_ratio(R_min), self._trust_ratio(R_max)  # r_up <= r_down
        r_old = self.r_current
        self.r_current = min(r_old, r_down)
        if self.trust_update == 'two_way':
            self.r_current = max(self.r_current, r_up)
        self.r_history.append([self.generation, local_min, global_min, R_min, r_down, R_max, r_up, self.r_current])
        if self.verbose:
            up_text = f", R_max {R_max:.4f} -> r(R_max) {r_up:.3f}" if self.trust_update == 'two_way' else ""
            print(f"Trust rule: R_min {R_min:.4f} -> r(R_min) {r_down:.3f}{up_text}; "
                  f"r {r_old:.3f} -> {self.r_current:.3f}")

    def set_perma_test(self, X, y):
        """
        Inserts an already evaluated permanent test set, before the first generation. OFGS then neither generates nor evaluates its own test set and ``init_args['perma_test_size']`` is ignored. Used by MAEO to give all islands the same test set.

        :param X: (list of lists) test points, shape (n_test, NDIM) with ``n_test >= 2``, in the original variable space
        :param y: (list of lists) real fitness of ``X``, all outputs of the fitness function, shape (n_test, NOUT)
        """
        if self.model is not None:
            raise RuntimeError("set_perma_test() must be called before the first evolute call.")
        X = [[float(v) for v in x] for x in self._encode_points(X)]
        y = [[float(v) for v in f] for f in y]
        if len(X) < 2 or len(X) != len(y):
            raise ValueError(f"set_perma_test: X and y must have the same length >= 2 (got {len(X)} and {len(y)})")
        if any(len(x) != self.NDIM for x in X):
            raise ValueError(f"set_perma_test: every point in X must have {self.NDIM} values")
        if len({len(f) for f in y}) != 1 or not np.all(np.isfinite(y)):
            raise ValueError("set_perma_test: y rows must have equal length and finite values")
        self._validate_bounds(X)
        self.perma_test_set = X
        self.perma_test_fitness = y
        self.perma_test_size = len(X)

    def add_real_data(self, X, y):
        """
        Adds real evaluations made elsewhere (e.g. real individuals migrating from other MAEO islands) to the training pool: they are used at the next retraining and reused as real values. Points that already have a real result in OFGS are skipped. Call between generations, after the first one.

        :param X: (list of lists) points, shape (n, NDIM), in the original variable space
        :param y: (list of lists) real fitness of ``X``, all outputs of the fitness function, shape (n, NOUT)

        :return: (int) number of points added to the training pool
        """
        if self.model is None:
            raise RuntimeError("add_real_data() needs an initialized surrogate (after the first generation).")
        if self._generation_state is not None:
            raise RuntimeError("add_real_data() cannot be called between ask() and tell().")
        X = [[float(v) for v in x] for x in self._encode_points(X)]
        y = self._as_fitness(y)  # (n, NOUT), checked against NOUT
        if len(X) != len(y):
            raise ValueError(f"add_real_data: X and y must have the same length (got {len(X)} and {len(y)})")
        if any(len(x) != self.NDIM for x in X):
            raise ValueError(f"add_real_data: every point in X must have {self.NDIM} values")
        if not np.all(np.isfinite(y)):
            raise ValueError("add_real_data: y must be finite")
        self._validate_bounds(X)
        arch_X, _ = self._all_evaluated()
        known = {tuple(float(v) for v in x) for x in arch_X + list(self.perma_test_set or [])}
        n_added = 0
        for x, f in zip(X, y):
            key = tuple(x)
            if key not in known:
                known.add(key)
                self.training_X.append(x)
                self.training_y.append(f)
                n_added += 1
        self.shared_data_history.append([self.generation, len(X), n_added])
        if self.verbose:
            print(f"add_real_data: {n_added} of {len(X)} points added to the training pool")
        return n_added

    def evolute(self, solutions, return_real=False):
        """
        This function runs one generation of surrogate-assisted evaluation and is called by the optimization algorithm with its population. OFGS selects the points that get a real evaluation (population points and adaptive points), evaluates them with ``fit_func`` (in parallel with ``ncores``), updates the surrogate, and returns real fitness for the evaluated individuals and predictions for the rest. The first call initializes the surrogate (cold start from the population when ``separate_initialization=False``).

        :param solutions: (list of lists) the population, shape (N, NDIM), in the original variable space
        :param return_real: (bool) if True, also return the labels of the individuals

        :return: (np.ndarray) fitness of the population, shape (N, NOBJ), original sense; with ``return_real=True`` a tuple (fitness, labels), labels of shape (N,): 0 = surrogate prediction, 1 = real value evaluated in this generation, 2 = real value reused
        """
        if self.fit_func is None:
            raise ValueError("evolute() needs fit_func; with fit_func=None use ask() and tell().")
        points_to_evaluate = self._select_points(self._encode_points(solutions))

        if self.verbose:
            print(f"Running fitness function on {len(points_to_evaluate)} points")
        real_fitnesses = self._run_fitness_function(points_to_evaluate)
        if self.verbose:
            print("Fitness function evaluation completed")

        return self._update_and_mix(real_fitnesses, return_real)

    def ask(self, solutions):
        """
        First half of a generation for an external evaluator (ask/tell, e.g. MAEO): returns the points that need a real evaluation. The caller evaluates them with the fitness function and passes the results to ``tell``. Requires ``init_args={'separate_initialization': False}``.

        :param solutions: (list of lists) the population of the optimizer, shape (N, NDIM), in the original variable space

        :return: (list of lists) points to evaluate: at the first call the unique points of the population (initial training set), followed by the permanent test set unless it was inserted with ``set_perma_test``; later the selected population points followed by the adaptive points
        """
        if self.model is None and self.separate_initialization:
            raise ValueError("ask()/tell() requires init_args['separate_initialization']=False")
        return self._decode_points(self._select_points(self._encode_points(solutions), external=True))

    def tell(self, real_fitnesses, return_real=False):
        """
        Second half of a generation for an external evaluator: receives the real fitness of the points returned by the last ``ask``, in the same order, and returns the fitness of the population as ``evolute`` does.

        :param real_fitnesses: (list of lists or np.ndarray) all outputs of the fitness function for the asked points, shape (n_eval, NOUT)
        :param return_real: (bool) if True, also return the labels of the individuals

        :return: (np.ndarray) fitness of the population, shape (N, NOBJ); with ``return_real=True`` a tuple (fitness, labels) (see ``evolute``)
        """
        real_fitnesses = self._as_fitness(real_fitnesses)
        if self._pending_init is not None:
            init_X, perma_X = self._pending_init
            if len(real_fitnesses) != len(init_X) + len(perma_X):
                raise ValueError(f"tell: received {len(real_fitnesses)} fitness values but "
                                 f"{len(init_X) + len(perma_X)} were requested.")
            self._pending_init = None
            self._initialize(None, points=(init_X, perma_X), fitnesses=real_fitnesses)
            real_fitnesses = []  # the first generation evaluates nothing beyond the initialization
        return self._update_and_mix(real_fitnesses, return_real)

    def _select_points(self, solutions, external=False):
        """
        First half of a generation: choose the points that need a real evaluation.
        external=True (ask): at the first call the initialization points are returned instead of being
        evaluated here.

        :param solutions: (list of lists, shape (N, NDIM))

        :return: points_to_evaluate (list of lists, shape (n_opt + n_adapt, NDIM)) Selected population points first (n_opt), then adaptive points (n_adapt).
        """
        if self._generation_state is not None:
            raise RuntimeError("_update_and_mix() must be called before the next _select_points().")

        # Validate solutions format
        if not solutions or not isinstance(solutions, list):
            raise ValueError("solutions must be a non-empty list")
        if not all(isinstance(sol, list) and len(sol) == self.NDIM for sol in solutions):
            raise ValueError(f"All solutions must be lists of length {self.NDIM}")
        # Check for NaN/inf in solutions
        for i, sol in enumerate(solutions):
            if not all(np.isfinite(val) for val in sol):
                raise ValueError(f"Solution {i} contains NaN or infinite values: {sol}")

        self.generation += 1
        if self.verbose:
            tag = " (first call: optimizer's initial population)" if self.generation == 1 else ""
            print(f"\n=== Generation {self.generation}{tag} ===")
        
        # Initialize if first call: fix the model type (now that N = len(solutions) is known), then build
        # the initial training set and train the model
        if self.model is None:
            self._resolve_model_settings(len(solutions))
            if external:
                self._pending_init = self._init_points(solutions)  # evaluated by the caller, see tell()
            else:
                self._initialize(solutions)
            if not self.separate_initialization:
                # The whole first population was evaluated and is the initial training set: no surrogate
                # selection and no adaptive points in this generation; every individual gets its real value
                n_init = len(self._pending_init[0]) if external else self.real_eval_count['initial']
                self.dynamic_run_per_gen_history.append(n_init)
                self.initial_n_real = n_init
                self._generation_state = {
                    "solutions": solutions,
                    "opt_indices": np.array([], dtype=int),
                    "points": [],
                    "known_before": [True] * len(solutions),
                    "initial_population": True,  # real values come from the initial evaluation, not reuse
                }
                return self._pending_init[0] + self._pending_init[1] if external else []

        # Real-evaluation budget: n_real = round(r * N), N = len(solutions)
        N = len(solutions)
        n_real = max(1, round(self.r_current * N))
        self.dynamic_run_per_gen_history.append(n_real)
        if self.initial_n_real is None:
            self.initial_n_real = n_real
        
        # Run solutions on surrogate model
        if self.verbose:
            print("Running solutions on surrogate model")
        
        pred_fitnesses, _ = self._predict(solutions)  # shape (N, NOUT)
        
        # Calculate performance scores and select top individuals
        if self.verbose:
            print("Selecting points from optimization algorithm")
        
        # Scores of the constrained objectives (penalties applied, eliminated individuals at the nadir)
        constrained_obj, eliminated, elim_violation, _ = self._apply_constraints(pred_fitnesses)
        scores = self._performance_scores(constrained_obj)
        n_opt_points = round(n_real * self.opt_samp_ratio)

        # Individuals that already have a real result (exact duplicate, or within +-delta_conv when
        # skip_close_evals=True) are not evaluated again; the budget goes to new points only.
        known = self._real_value_lookup()(solutions)
        opt_indices = self._choose_population_points(solutions, scores, known, n_opt_points,
                                                     eliminated, elim_violation)
        opt_points = [solutions[i] for i in opt_indices]
        n_fallback = int(eliminated[opt_indices].sum()) if len(opt_indices) else 0
        if self.verbose and self.const_eliminate:
            print(f"Elimination constraints: {int(eliminated.sum())} of {N} individuals predicted eliminated; "
                  f"{n_fallback} chosen as fallback")
        
        # Adaptive sampling uses the rest of the real-evaluation budget
        n_adapt_points = n_real - n_opt_points
        adapt_points = self._adaptive_sampling(n_adapt_points, opt_points) if n_adapt_points > 0 else []

        if self.verbose:
            print(f"Budget: {n_real} real evaluations — {len(opt_points)} population + "
                  f"{len(adapt_points)} adaptive")
        
        points_to_evaluate = opt_points + adapt_points

        self._generation_state = {
            "solutions": solutions,             # (N, NDIM)
            "opt_indices": opt_indices,         # (n_opt,) indices into solutions
            "points": points_to_evaluate,       # (n_opt + n_adapt, NDIM)
            "known_before": [k is not None for k in known],  # (N,) real result existed before this generation
            "pred": np.asarray(pred_fitnesses, dtype=float),  # (N, NOUT) predictions at selection
            "n_fallback": n_fallback,           # population points chosen although predicted eliminated
        }
        return points_to_evaluate

    def _update_convergence(self, value):
        """
        Update self.is_converged from this generation's performance value.

        Higher is better for the hypervolume (multi-objective) and for mode="max"; lower is better
        for the best fitness with mode="min". The running best is kept over all generations;
        is_converged = True when the running best improved by no more than a delta_conv ratio
        (relative to the running best gen_conv generations ago) over the last gen_conv generations.
        """
        higher_better = self.NOBJ > 1 or self.mode == "max"
        prev = self.convergence_history[-1][2] if self.convergence_history else None
        if prev is None:
            best = value
        else:
            best = max(prev, value) if higher_better else min(prev, value)

        rel_impr = None
        if len(self.convergence_history) >= self.gen_conv:
            old = self.convergence_history[-self.gen_conv][2]  # running best gen_conv generations ago
            gain = (best - old) if higher_better else (old - best)
            rel_impr = gain / max(abs(old), 1e-12)
            self.is_converged = bool(rel_impr <= self.delta_conv)
        self.convergence_history.append([self.generation, value, best, rel_impr, self.is_converged])
        if self.verbose and rel_impr is not None:
            print(f"Convergence: running best {best:.6g}, improvement over the last {self.gen_conv} generations "
                  f"{rel_impr:.3%} (delta_conv {self.delta_conv:.3%}) -> is_converged={self.is_converged}")

    def _performance_scores(self, fitnesses):
        """
        Score per individual, higher is better. fitnesses : array (N, NOBJ), original sense.
        Multi-objective: ind_performance_metric. Single objective: the fitness value itself
        (negated for mode="min").
        """
        fitnesses = np.asarray(fitnesses, dtype=float)
        if self.NOBJ == 1:
            f = fitnesses[:, 0]
            return -f if self.mode == "min" else f
        return np.asarray(ind_performance_metric(fitnesses.tolist(), self.mode))

    def _choose_population_points(self, solutions, scores, known, n_opt, eliminated=None, violation=None):
        """
        Choose up to n_opt population individuals for real evaluation.

        solutions : list of lists, shape (N, NDIM); scores : array (N,), from _performance_scores
        (higher is better); known : list (N,), stored real result or None; eliminated : bool array (N,),
        predicted to breach an elimination constraint (None: none); violation : array (N,), their summed
        normalized violation.
        Individuals with a known result are not eligible; eliminated individuals are not eligible either.
        Fallback: if fewer than n_opt individuals could be chosen, eliminated individuals are added in order of
        increasing violation (deterministic), with the same duplicate / close-point removal. After an individual is chosen, its exact
        duplicates (and, with skip_close_evals, individuals within +-delta_conv in standardized
        inputs) are no longer eligible in this generation.
        real_eval_type "best": the highest-scored eligible individual each time.
        real_eval_type "gaussian": the best eligible individual first (always evaluated); then random
        draws, probability proportional to w = exp(-0.5 (gauss_k d)^2) among the eligible individuals,
        d = position / (N - 1) in the score order (best d = 0).
        Returns np.ndarray of indices into solutions, in the order chosen.
        """
        N = len(solutions)
        order = np.argsort(scores)[::-1]          # best score first
        position = np.empty(N)
        position[order] = np.arange(N)
        d = position / max(N - 1, 1)             # 0 for the best, 1 for the last
        weights = np.exp(-0.5 * (self.gauss_k * d) ** 2)  # one-sided Gaussian, last individual at gauss_k sigma

        keys = [tuple(float(v) for v in x) for x in solutions]
        sol_s = self.scaler_X.transform(np.array(solutions, dtype=float))  # (N, NDIM), standardized
        if eliminated is None:
            eliminated = np.zeros(N, dtype=bool)
        eligible = [int(i) for i in order if known[i] is None and not eliminated[i]]
        fallback = ([int(i) for i in np.argsort(violation, kind="stable") if known[i] is None and eliminated[i]]
                    if eliminated.any() else [])
        chosen = []

        def remove(i, candidates):
            # Remove i, its exact duplicates and (skip_close_evals) its close neighbours
            close = np.zeros(N, dtype=bool)
            if self.skip_close_evals:
                close = np.max(np.abs(sol_s - sol_s[i]), axis=1) <= self.delta_conv
            return [j for j in candidates if j != i and keys[j] != keys[i] and not close[j]]

        while len(chosen) < n_opt and eligible:
            if self.real_eval_type == "best" or not chosen:
                i = eligible[0]  # "best", or the first pick of "gaussian": the best eligible individual
            else:
                w = weights[eligible]
                i = eligible[int(self.rng.choice(len(eligible), p=w / w.sum()))]
            chosen.append(i)
            eligible, fallback = remove(i, eligible), remove(i, fallback)
        while len(chosen) < n_opt and fallback:
            i = fallback[0]  # smallest violation of the elimination constraints first
            chosen.append(i)
            fallback = remove(i, fallback)
        return np.array(chosen, dtype=int)

    def _update_and_mix(self, real_fitnesses, return_real=False):
        """
        Second half of a generation: store the real evaluations, update the model and return the mixed real/surrogate fitnesses for the population given to _select_points().

        :param real_fitnesses: (list of lists, shape (n_opt + n_adapt, NOUT)) real fitness of the points returned by _select_points(), in the same order
        :param return_real: (bool) True: also return the labels

        :return: final_mixed_fitnesses (np.ndarray, shape (N, NOBJ)): objectives (columns obj_idx) of the mixed real/surrogate outputs, constrained (_apply_constraints); with return_real=True also labels (np.ndarray of int, shape (N,)), the source of each individual's outputs before constraints: 0 = surrogate prediction, 1 = real value evaluated in this generation (selected population point, or the initial population), 2 = real value reused (exact duplicate, or within +-delta_conv if skip_close_evals, of an earlier or a same-generation evaluation)
        """
        if self._generation_state is None:
            raise RuntimeError("_select_points() must be called before _update_and_mix().")

        solutions          = self._generation_state["solutions"]
        opt_indices        = self._generation_state["opt_indices"]
        points_to_evaluate = self._generation_state["points"]

        if len(real_fitnesses) != len(points_to_evaluate):
            raise ValueError(f"_update_and_mix: received {len(real_fitnesses)} fitness values but "
                             f"{len(points_to_evaluate)} were requested.")
        
        n_opt = len(opt_indices)
            
        # Store fitness function run history
        generation_runs = []
        for i, point in enumerate(points_to_evaluate):
            generation_runs.append([point, real_fitnesses[i]])
        self.fitness_function_run_history.append([self.generation, generation_runs])
        
        # This generation's population points join the held set as one group
        if n_opt > 0:
            self.held.append({'generation': self.generation,
                              'X': [list(x) for x in points_to_evaluate[:n_opt]],
                              'y': [list(y) for y in real_fitnesses[:n_opt]]})
        adapt_X = [list(x) for x in points_to_evaluate[n_opt:]]  # (n_adapt, NDIM)
        adapt_y = [list(y) for y in real_fitnesses[n_opt:]]      # (n_adapt, NOUT)
        self.real_eval_count['optimization'] += n_opt
        self.real_eval_count['adaptive'] += len(adapt_X)

        # Retraining event only when enough unseen population points are held; it also places this
        # generation's adaptive points. Without an event they enter the training pool directly.
        n_held = len(self.held_X)
        if n_held >= self.min_retrain_size:
            self._retrain_event(adapt_X, adapt_y)
        else:
            self.training_X.extend(adapt_X)
            self.training_y.extend(adapt_y)
            if self.verbose:
                print(f"Held set {n_held} < min_retrain_size {self.min_retrain_size}: no retraining this generation; "
                      f"{len(adapt_X)} adaptive points added to the training pool")

        # Mixed real/surrogate fitness: predictions of the (re)trained model, replaced by real values
        # for the individuals evaluated now (by index) and for those matching an earlier or a
        # same-generation real result (exact duplicate, or within +-delta_conv if skip_close_evals)
        final_pred_fitnesses, _ = self._predict(solutions)  # shape (N, NOUT)
        final_mixed_fitnesses = np.array(final_pred_fitnesses, dtype=float)
        labels = np.zeros(len(solutions), dtype=int)  # (N,)
        for k, i in enumerate(opt_indices):
            final_mixed_fitnesses[i] = real_fitnesses[k]
            labels[i] = 1
        evaluated_now = set(int(i) for i in opt_indices)
        rest = [i for i in range(len(solutions)) if i not in evaluated_now]
        known_before = self._generation_state["known_before"]
        n_reused_old = n_reused_same_gen = 0
        if rest:
            looked_up = self._real_value_lookup()([solutions[i] for i in rest])
            for i, y in zip(rest, looked_up):
                if y is not None:
                    final_mixed_fitnesses[i] = y
                    if self._generation_state.get("initial_population"):
                        labels[i] = 1
                        continue  # evaluated as the initial training set in this generation (counted as 'initial')
                    labels[i] = 2
                    if known_before[i]:
                        n_reused_old += 1
                    else:
                        n_reused_same_gen += 1
        self.reuse_history.append([self.generation, len(opt_indices), n_reused_old, n_reused_same_gen])
        if self.verbose and (n_reused_old or n_reused_same_gen):
            print(f"Reused real results: {n_reused_old} from earlier evaluations, "
                  f"{n_reused_same_gen} from this generation")

        # Constraints on the mixed outputs (N, NOUT) -> returned objectives (N, NOBJ); constraint history
        mixed_outputs = final_mixed_fitnesses
        final_mixed_fitnesses, _, _, feasible = self._apply_constraints(mixed_outputs)
        if self.const_limits:
            pred_sel = self._generation_state.get("pred")
            pred_opt = pred_sel[opt_indices] if pred_sel is not None else np.empty((0, self.NOUT))
            self._record_constraints(real_fitnesses, n_opt, pred_opt,
                                     pred_sel if pred_sel is not None else np.empty((0, self.NOUT)),
                                     self._generation_state.get("n_fallback", 0))
            self.optimization_output_history.append([self.generation, mixed_outputs.tolist()])
            if self.verbose:
                print(f"Constraints: {int(feasible.sum())} of {len(solutions)} returned individuals feasible")

        # Performance of the mixed population: hypervolume (multi-objective) or best fitness (single objective),
        # over the feasible individuals (unconstrained objectives); no feasible individual: hypervolume 0,
        # best fitness = reference point
        try:
            feas_obj = mixed_outputs[feasible][:, self.obj_idx]  # (n_feasible, NOBJ)
            if self.NOBJ == 1:
                f = feas_obj[:, 0]
                if len(f) == 0:
                    hv = float(self.reference_point[0])
                else:
                    hv = float(np.min(f) if self.mode == "min" else np.max(f))
            elif len(feas_obj) == 0:
                hv = 0.0
            else:
                hv = hypervolume_nd(feas_obj.tolist(), self.reference_point, mode=self.mode)
            self.hypervolume_history.append([self.generation, hv])
            if self.verbose:
                print(f"{'Best fitness' if self.NOBJ == 1 else 'Hypervolume'}: {hv:.6f}")
        except Exception as e:
            if self.verbose:
                print(f"Hypervolume calculation failed: {e}")
            self.hypervolume_history.append([self.generation, 0.0])

        # Convergence flag from the performance of this generation
        self._update_convergence(self.hypervolume_history[-1][1])
        
        # Create optimization population
        optimization_population = []
        for i, sol in enumerate(solutions):
            optimization_population.append([sol, final_mixed_fitnesses[i].tolist()])
        
        self.optimization_population_history.append([self.generation, optimization_population])

        self._generation_state = None
        
        if self.verbose:
            print("Returning fitness predictions")
        
        return (final_mixed_fitnesses, labels) if return_real else final_mixed_fitnesses
    
    def _local_quality(self, y_true, y_pred):
        """
        Local surrogate quality per objective on the held points (higher is better, 1 = perfect).

        y_true, y_pred : array-like, shape (n, NOUT), original units.
        local_metric 'spearman': (rho + 1) / 2, rho = Spearman rank correlation between real and predicted
            values, in [0, 1] with 1 = perfect order, 0.5 = no order information (also when either side is
            constant), 0 = reversed order.
        local_metric 'R2': R² with floored total variance: sigma_tol_j = delta_conv * sd_j, sd_j = standard
            deviation of objective j over the permanent test set (fixed for the run);
            SST_eff_j = max(SST_j, n * sigma_tol_j**2); R²_j = 1 - SSE_j / SST_eff_j.
        Returns np.ndarray (NOUT,).
        """
        y_true = np.asarray(y_true, dtype=float).reshape(len(y_true), -1)  # (n, NOUT)
        y_pred = np.asarray(y_pred, dtype=float).reshape(len(y_pred), -1)  # (n, NOUT)
        if self.local_metric == 'spearman':
            rho = []
            for j in range(y_true.shape[1]):
                if np.ptp(y_true[:, j]) == 0 or np.ptp(y_pred[:, j]) == 0:
                    rho.append(0.0)
                else:
                    rho.append(float(spearmanr(y_true[:, j], y_pred[:, j]).correlation))
            return (np.array(rho) + 1.0) / 2.0  # [-1, 1] -> [0, 1]
        n = y_true.shape[0]
        sse = np.sum((y_true - y_pred) ** 2, axis=0)                   # (NOUT,)
        sst = np.sum((y_true - y_true.mean(axis=0)) ** 2, axis=0)      # (NOUT,)
        sd_test = np.std(np.asarray(self.perma_test_fitness, dtype=float), axis=0)  # (NOUT,)
        sst_eff = np.maximum(sst, n * (self.delta_conv * sd_test) ** 2)
        if np.any(sst_eff == 0):
            return r2_score(y_true, y_pred, multioutput='raw_values')
        return 1.0 - sse / sst_eff

    def _retrain_event(self, adapt_X, adapt_y):
        """
        Retraining event, run when the held set has >= min_retrain_size points.

        adapt_X : list of lists, shape (n_adapt, NDIM); adapt_y : shape (n_adapt, NOUT)
            Adaptive points of the current generation (adaptive points of earlier generations
            already entered the training pool at the end of their generation).

        1. Predict all held points with the current model: local R² (held points, floored variance,
           _local_quality: Spearman rho or floored R², per local_metric) and global R² (permanent test set,
           sklearn r2_score), per objective; trust value R_min per trust_rule (default min(local, global)).
        2. The oldest held generation leaves the held set. NN: a random local_val_perc share becomes
           local validation for this training, the rest enters the training pool directly.
           GP/RBF: all of it enters the training pool.
        3. This generation's adaptive points: NN -> adaptive validation; GP/RBF -> training pool.
        4. Retrain (NN validation = local + adaptive + fixed initial validation).
        5. NN: the local and adaptive validation points enter the training pool after this training.
        """
        # 1. Errors of the current model, before retraining
        held_X, held_y = self.held_X, self.held_y
        local_pred, _ = self._predict(held_X)
        local_r2 = self._local_quality(held_y, local_pred)  # (NOUT,), Spearman rho or floored R²
        global_pred, _ = self._predict(self.perma_test_set)
        global_r2 = r2_score(np.array(self.perma_test_fitness, dtype=float), global_pred,
                             multioutput='raw_values')  # (NOUT,)

        # Error history: [generation, n_points, min R² over objectives, [R² per objective]]
        for hist, r2, n_pts in [(self.local_error_history, local_r2, len(held_X)),
                                (self.global_error_history, global_r2, len(self.perma_test_set))]:
            hist.append([self.generation, n_pts,
                         None if r2 is None else float(np.min(r2)),
                         None if r2 is None else r2.tolist()])
        if self.verbose:
            fmt = lambda r2: "n/a" if r2 is None else np.array2string(r2, precision=4)
            print(f"Retraining event: local {self.local_metric} ({len(held_X)} held pts): {fmt(local_r2)} | "
                  f"global ({len(self.perma_test_set)} pts): {fmt(global_r2)}")
        self._update_trust_ratio(local_r2, global_r2)

        nn = self.model_type == "Neural-Network"
        # 2. Oldest held generation leaves the held set
        oldest = self.held.pop(0)
        if nn:
            # Random local_val_perc share -> local validation; the rest -> training pool directly
            n_rel = len(oldest['X'])
            n_val = int(round(self.local_val_perc * n_rel))
            perm = self.rng.permutation(n_rel)
            self.val_local_X = [oldest['X'][i] for i in perm[:n_val]]
            self.val_local_y = [oldest['y'][i] for i in perm[:n_val]]
            self.training_X.extend([oldest['X'][i] for i in perm[n_val:]])
            self.training_y.extend([oldest['y'][i] for i in perm[n_val:]])
            # 3. This generation's adaptive points -> adaptive validation
            self.val_adapt_X, self.val_adapt_y = adapt_X, adapt_y
        else:
            self.training_X.extend(oldest['X'] + adapt_X)
            self.training_y.extend(oldest['y'] + adapt_y)

        # Points new in the pool since the last training (pool tail); "current data" of the replay buffer
        n_current = len(self.training_X) - self._pool_size_at_last_training
        event = {'generation': self.generation, 'n_held_before': len(held_X), 'n_current': n_current,
                 'released_generation': oldest['generation'], 'n_released': len(oldest['X']),
                 'n_pool': len(self.training_X),
                 'n_held_after': len(self.held_X), 'n_val_local': len(self.val_local_X),
                 'n_val_adapt': len(self.val_adapt_X), 'n_val_init': len(self.val_init_X)}
        self.retrain_event_history.append(event)
        if self.verbose:
            print(f"  Released generation {oldest['generation']}; pool {event['n_pool']}, "
                  f"held {event['n_held_after']}, validation local/adapt/init "
                  f"{event['n_val_local']}/{event['n_val_adapt']}/{event['n_val_init']}")

        # 4. Retrain
        self._train_model(n_current=n_current)
        self._pool_size_at_last_training = len(self.training_X)

        # 5. NN: this training's local and adaptive validation points enter the training pool
        if nn:
            self.training_X.extend(self.val_local_X + self.val_adapt_X)
            self.training_y.extend(self.val_local_y + self.val_adapt_y)
            self.val_local_X, self.val_local_y = [], []
            self.val_adapt_X, self.val_adapt_y = [], []
        event.update({'n_train': self._last_train_composition['n_current'] + self._last_train_composition['n_replay'],
                      'n_replay': self._last_train_composition['n_replay']})

    def _init_points(self, solutions):
        """
        Points of the initialization (no evaluation): (initial_samples, perma_X).
        initial_samples : list of lists, shape (n_init, NDIM); the separate initial sample, or the unique points
            of the first population (exact duplicates once, order kept)
        perma_X : list of lists, shape (n_test, NDIM); the generated permanent test set, [] when inserted
            with set_perma_test()
        """
        if self.separate_initialization:
            initial_samples = self._generate_initial_samples()
        else:
            seen, initial_samples = set(), []
            for x in solutions:  # first population, exact duplicates once, order kept
                key = tuple(float(v) for v in x)
                if key not in seen:
                    seen.add(key)
                    initial_samples.append(list(x))
        perma_X = [] if self.perma_test_set is not None else self._generate_permanent_test_set()
        return initial_samples, perma_X

    def _initialize(self, solutions, points=None, fitnesses=None):
        """
        Initialize the surrogate model at the first evolute call.

        solutions : list of lists, shape (N, NDIM), the first population passed to evolute.
        points, fitnesses : given by tell() (ask/tell): points = (initial_samples, perma_X) from
            _init_points(), fitnesses = their real fitnesses in the same order, shape
            (n_init + n_test, NOUT). None: the points are built and evaluated here.
        separate_initialization=True: an initial sample of init_samp_size points (init_samp design) is
        evaluated and is the initial training set. False: the first population is evaluated completely
        (exact duplicates once) and is the initial training set.
        Permanent test set: generated and evaluated (perma_test_size points) unless inserted with
        set_perma_test(). The scalers
        are fitted on the initial training set and the permanent test set (inputs and outputs).
        """
        if self.verbose:
            print("Initializing surrogate model")
        
        # Initial training set and permanent test set (initial training points first, then test points)
        if points is None:
            initial_samples, perma_X = self._init_points(solutions)
            if self.verbose:
                print(f"Evaluating {len(initial_samples)} initial samples "
                      f"({'separate initial sample' if self.separate_initialization else 'first population'})"
                      f" and {len(perma_X)} permanent test points")
            fitnesses = self._run_fitness_function(initial_samples + perma_X)
        else:
            initial_samples, perma_X = points
        n_init = len(initial_samples)
        initial_fitnesses = fitnesses[:n_init]
        self.real_eval_count['initial'] += n_init
        
        # NOUT (all outputs), NOBJ and obj_idx from the first fitness evaluation; const_args checked against NOUT
        self._check_outputs(len(initial_fitnesses[0]))
        
        # Permanent test set: evaluated together with the initial points, unless inserted with set_perma_test()
        inserted = self.perma_test_set is not None
        if inserted:
            if len(self.perma_test_fitness[0]) != self.NOUT:
                raise ValueError(f"set_perma_test: y has {len(self.perma_test_fitness[0])} outputs but the fitness "
                                 f"function returns {self.NOUT}")
        else:
            self.perma_test_set = perma_X
            self.perma_test_fitness = fitnesses[n_init:]
            self.real_eval_count['perma_test'] += len(self.perma_test_set)

        # Run history, generation 0: all initialization evaluations of this class (initial training set first,
        # then the permanent test set unless inserted); [point (NDIM), real fitness (NOUT)] pairs
        hist_X = initial_samples + ([] if inserted else self.perma_test_set)
        hist_y = initial_fitnesses + ([] if inserted else self.perma_test_fitness)
        self.fitness_function_run_history.append([0, [[list(x), list(y)] for x, y in zip(hist_X, hist_y)]])
        
        # Fit the input/output scalers once on the initial training set and the permanent test set;
        # kept fixed for the whole run
        self._fit_scalers(initial_samples + self.perma_test_set, initial_fitnesses + self.perma_test_fitness)

        # Hypervolume reference point, fixed for the whole run: the worst value per objective in the
        # initial training set (maximum for mode="min", minimum for mode="max"); shape (NOBJ,)
        # Objectives only (columns obj_idx), unconstrained; also the death-penalty value of eliminated individuals
        init_y = np.array(initial_fitnesses, dtype=float)[:, self.obj_idx]  # (n_init, NOBJ)
        worst = np.max(init_y, axis=0) if self.mode == "min" else np.min(init_y, axis=0)
        self.reference_point = worst.tolist()

        # Penalty functions: one trial call per penalty constraint on the first initial point, so that a wrong
        # return format stops the run here
        for k in self.const_penalty:
            self._penalty_vector(k, initial_fitnesses[0])

        # NN: split off a fixed share of the initial training set as validation (never trained on).
        # GP/RBF: the whole initial training set is training data.
        n_init = len(initial_samples)
        if self.model_type == "Neural-Network":
            n_val = min(max(1, int(round(self.model_args['validation_split'] * n_init))), n_init - 2)
            perm = self.rng.permutation(n_init)
            self.val_init_X = [list(initial_samples[i]) for i in perm[:n_val]]
            self.val_init_y = [list(initial_fitnesses[i]) for i in perm[:n_val]]
            self.training_X = [list(initial_samples[i]) for i in perm[n_val:]]
            self.training_y = [list(initial_fitnesses[i]) for i in perm[n_val:]]
        else:
            self.training_X = [list(x) for x in initial_samples]
            self.training_y = [list(y) for y in initial_fitnesses]

        # Create and train initial model
        self._create_model()
        self._train_model(first_run=True)
        self._pool_size_at_last_training = len(self.training_X)
        
        if self.verbose:
            print("Surrogate model initialization completed")
    
    def optimization_population_history_print(self, filename="optimization_history.csv"):
        """
        Print optimization population history to CSV: the returned (constrained) objectives; with const_limits
        also all outputs (mixed real/surrogate, unconstrained) in the column 'all_outputs'
        """
        outputs = {gen: out for gen, out in self.optimization_output_history}
        with open(filename, 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['generation', 'solution', 'surrogate_fitness'] + (['all_outputs'] if self.const_limits else []))
            
            for gen, population in self.optimization_population_history:
                for i, (sol, fit) in enumerate(population):
                    extra = [outputs[gen][i] if gen in outputs else None] if self.const_limits else []
                    writer.writerow([gen, self._decode_points([sol])[0], fit] + extra)

    def constraint_history_print(self, filename="constraint_history.csv"):
        """Print the constraint history (one row per generation and constraint, see _record_constraints) to CSV"""
        cols = ['generation', 'constraint', 'action', 'n_opt', 'n_opt_breached', 'opt_breach_ratio', 'n_adapt',
                'n_adapt_breached', 'adapt_breach_ratio', 'mean_violation', 'n_opt_pred_feasible', 'false_feasible',
                'n_opt_pred_breached', 'false_infeasible', 'n_pop_pred_breached', 'n_fallback']
        with open(filename, 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(cols)
            for r in self.constraint_history:
                writer.writerow([r[c] for c in cols])
    
    def fitness_function_run_history_print(self, filename="fitness_history.csv"):
        """Print fitness function run history to CSV"""
        with open(filename, 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['generation', 'solution', 'real_fitness'])
            
            for gen, runs in self.fitness_function_run_history:
                for sol, fit in runs:
                    writer.writerow([gen, self._decode_points([sol])[0], fit])
        
    def training_history_print(self, filename="training_history.csv"):
        """Print NN training-period history to CSV (learning-rate log as 'lr@start_epoch' entries)"""
        sources = ["local", "adapt", "init"]
        with open(filename, 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['generation', 'n_train', 'batch_size', 'train_time_s', 'n_val'] + [f'n_val_{k}' for k in sources]
                            + ['epochs_run', 'best_epoch', 'lr_at_best', 'epoch0_won', 'val_loss_start', 'val_loss_best']
                            + [f'val_loss_start_{k}' for k in sources] + [f'val_loss_best_{k}' for k in sources]
                            + ['lr_log', 'input_transform_params'])
            for r in self.training_history:
                writer.writerow([r['generation'], r['n_train'], r['batch_size'], r['train_time_s'], r['n_val']]
                                + [r['n_val_per_source'].get(k, 0) for k in sources]
                                + [r['epochs_run'], r['best_epoch'], r['lr_at_best'], r['epoch0_won'],
                                   r['val_loss_start'], r['val_loss_best']]
                                + [r['val_loss_start_per_source'].get(k) for k in sources]
                                + [r['val_loss_best_per_source'].get(k) for k in sources]
                                + [" ".join(f"{l:.6g}@{e}" for e, l in r['lr_log']),
                                   json.dumps(r.get('input_transform_params'))])

    def convergence_history_print(self, filename="convergence_history.csv"):
        """Print per-generation performance, running best and convergence flag to CSV"""
        with open(filename, 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['generation', 'best_fitness' if self.NOBJ == 1 else 'hypervolume', 'running_best',
                             f'rel_improvement_last_{self.gen_conv}_gens', 'is_converged'])
            for row in self.convergence_history:
                writer.writerow(row)

    def error_print(self, filename="error_history.csv"):
        """Print error history to CSV"""
        with open(filename, 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['generation', 'best_fitness' if self.NOBJ == 1 else 'hypervolume', 'n_local', f'local_{self.local_metric}_min', f'local_{self.local_metric}_per_obj',
                             'n_global', 'r2_global_min', 'r2_global_per_obj', 'R_min', 'r_of_R_min',
                             'R_max', 'r_of_R_max', 'r'])

            # Create a hypervolume lookup dictionary
            hv_dict = {gen: hv for gen, hv in self.hypervolume_history}
            r_dict = {row[0]: row[3:] for row in self.r_history}  # generation -> [R_min, r(R_min), R_max, r(R_max), r]
            
            for i in range(len(self.local_error_history)):
                local = self.local_error_history[i]
                global_err = self.global_error_history[i]
                hv_value = hv_dict.get(local[0], 0.0)  # Get hypervolume for this generation
                writer.writerow([local[0], hv_value, local[1], local[2], local[3],
                                 global_err[1], global_err[2], global_err[3]]
                                + r_dict.get(local[0], [None] * 5))