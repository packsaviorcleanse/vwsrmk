# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Direct monthly sales forecasting with constrained support vector regression."""
from pathlib import Path
from typing import Sequence, Tuple, List
from datetime import datetime, timedelta
import json
import os

import cvxpy as cp
import numpy as np
import optuna
import pandas as pd
from dateutil.relativedelta import relativedelta
from pandas.tseries.offsets import MonthEnd


LOSS = "asymmetric_relative_epsilon"

CONSTRAINT = "volatility_adaptive_l1_cap"

MAX_LAG_K = 12

N_TRIALS = 50

VALIDATION_ORIGINS = 12

VALIDATION_MODE = "original_prefix"

TUNING_METRIC = "MAPE"

SOLVER_BACKEND = "AUTO"


GENERAL_FORECAST_OPTIONS = dict(
    max_lag_k=MAX_LAG_K,               # Number of lagged observations per horizon.
    include_ewm=False,         # Add exponentially weighted means.
    include_roll=False,        # Add rolling statistics.
    ewm_halflives=(2, 3, 4),  # Half-lives in months.
    roll_windows=(3, 4, 5, 6),# Rolling window lengths in months.
    min_periods=1,            # Minimum observations per rolling window.
    recency_half_life=24.0, # Half-life in months, tuned between 6 and 72.
    damped_phi=0.85,          # Damp upward and downward trends.
    damped_trend_weight=0.05, # Penalty for deviations from the damped trend.
    gamma_pos=0.05,          # Underprediction variance weight.
    gamma_neg=0.05,          # Overprediction variance weight.
    loss_coef_under_linear=1.0,  # Initial weight for the four-term loss.
    loss_coef_over_linear=1.0,  # Initial weight for the four-term loss.
    loss_coef_under_quad=1.0,  # Initial weight for the four-term loss.
    loss_coef_over_quad=1.0,  # Initial weight for the four-term loss.
    epsilon=0.1,              # For relative loss, 0.1 gives a 10% tolerance.
    relative_floor_ratio=0.05, # Denominator floor as a fraction of median training sales.
    lambda_reg=0.1,           # L2 penalty.
    lambda_l1=0.01,           # Elastic net L1 penalty.
    lambda_l2=0.1,            # Elastic net L2 penalty.
    owa_power=1.0,            # Ordered weighted averaging exponent.
    max_iter=10,              # Maximum bundle iterations.
    bundle_size=10,           # Number of stored cutting planes.
    rho=0.1,                  # Bundle stabilization parameter.
    tau=0.5,                  # Pinball and M-quantile level.
    alpha_asym=0.7,           # Values below 0.5 penalize overprediction more heavily.
    delta=0.1,                # Huber and M-quantile threshold.
    solver_backend=SOLVER_BACKEND,   # AUTO: QP->OSQP, CONIC->CLARABEL/ECOS/SCS; see solver documentation
    n_trials=N_TRIALS,              # Set to zero to disable tuning.
    constraint_type=CONSTRAINT, # "none", "sum_cap", "l1_cap", "directional_cap", "lag_decay_weighted_l1_cap", "volatility_adaptive_l1_cap"
    coef_cap=1.2,             # Initial sum or L1 cap.
    directional_pos_cap=1.0,        # Cap on positive coefficient mass.
    directional_neg_cap=1.0,        # Cap on negative coefficient magnitude.
    lag_decay_rho=0.25,        # Lag age penalty. Zero recovers the L1 constraint.
    volatility_eta=0.5,        # Tighten the L1 bound during high training volatility.
    stability_lambda=0.1,     # Retained for API compatibility.
    optimize_stability=True,  # Tune the limits for the selected constraint.
    search_constraint_type=False, # Search across constraint families.
    optimize_features=False,  # Search lag count, EWM and rolling switches.
    validation_mode=VALIDATION_MODE, # Select one of the three methods below.
    horizon_std_weight=1.0, # Dispersion penalty for original_prefix_mean_std.
    # horizon_only scores the last horizon.
    # original_prefix averages errors over horizons 1 through H.
    # original_prefix_mean_std adds a dispersion penalty.
    validation_origins=VALIDATION_ORIGINS, tuning_metric=TUNING_METRIC,
    random_seed=42,           # Reproducible Optuna sampling.
)

# Original loss functions.
ALL_ORIGINAL_LOSSES = (
    "epsilon", "epsilon_bundle", "asymmetric", "pinball", "huber",
    "huber_e_insensitive", "m_quantile", "elastic_net_svr", "owa_svr",
    "asymmetric_epsilon_insensitive", "softplus_sym", "asymmetric_log_cosh", "log_cosh",
    "relative_epsilon", "asymmetric_relative_epsilon"
)

# Six additional loss functions.

NEW_PROPOSED_LOSSES = (
    "recency_weighted_asymmetric_epsilon",
    "asymmetric_epsilon_huber",
    "asymmetric_squared_epsilon",
    "asymmetric_linear_quadratic_epsilon",
    "asymmetric_signed_variance_epsilon",
    "damped_trend_asymmetric_epsilon",
)
ALL_LOSSES = ALL_ORIGINAL_LOSSES + NEW_PROPOSED_LOSSES


def check_integer(name, value, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}.")

def history_at(frame, origin, window):
    history = frame.loc[frame.monthly <= origin]
    return history if window is None else history.tail(window)

def validate_history(history, horizon, options):
    k = options["max_lag_k"]
    rolling = options["include_roll"] or options["optimize_features"]
    extra = options["min_periods"] - 1 if rolling else 0
    if rolling and (not options["roll_windows"] or options["min_periods"] > min(options["roll_windows"])):
        raise ValueError("min_periods must fit every rolling window.")
    # Allow one training row after the longest lag.
    floor = horizon + k + extra
    if options["n_trials"] > 0:
        # Account for the earliest inner origin.
        floor += horizon + options["validation_origins"] - 1
    if len(history) < floor:
        raise ValueError(f"At {history.monthly.iloc[-1]:%Y-%m}, T+{horizon} has {len(history)} months of history. "
                         f"These lag and validation settings require at least {floor}.")

def make_backtest_plan(frame, horizon, count, step, first_target, full):
    for name, value in [("FORECAST_HORIZON", horizon), ("N_FORECASTS", count), ("STEP_MONTHS", step)]:
        check_integer(name, value)
    dates = pd.DatetimeIndex(frame.monthly)
    last_first_target = len(dates) - (horizon if full else 1)
    if first_target is None:
        first = last_first_target - (count - 1) * step
    else:
        target = pd.Period(first_target, freq="M").to_timestamp("M")
        first = dates.get_indexer([target])[0]
        if first < 0:
            raise ValueError(f"START_DATE must be in the observed range. Received {target:%Y-%m}.")
    if first < 1 or first + (count - 1) * step > last_first_target:
        raise ValueError("The selected horizon, origin count and step exceed the available history.")
    rows = []
    for forecast_no in range(1, count + 1):
        pos = first + (forecast_no - 1) * step
        for h in range(1, min(horizon, len(dates) - pos) + 1):
            rows.append((forecast_no, dates[pos-1], h, dates[pos+h-1]))
    return pd.DataFrame(rows, columns=["forecast_no", "origin", "horizon", "target_date"])


def make_lag_ewm_roll_df(
    df: pd.DataFrame,
    *,
    value_col: str = "sales_norm",
    h: int,
    k: int = 7,
    include_ewm: bool = True,
    include_roll: bool = True,
    ewm_halflives: Sequence[int] = (2, 3, 4),
    roll_windows: Sequence[int] = (3, 4, 5, 6),
    min_periods: int = 1,
) -> Tuple[pd.DataFrame, List[str]]:

    s = df[value_col]
    lags = list(range(h, h + k))
    df_lagged = pd.DataFrame(index=df.index)
    feat_cols: List[str] = []

    for lag in lags:
        col_lag = f"lag_{lag}"
        df_lagged[col_lag] = s.shift(lag)
        feat_cols.append(col_lag)

        shifted = s.shift(lag)

        if include_ewm:
            for hl in ewm_halflives:
                col = f"ewm_hl{hl}_lag{lag}"
                df_lagged[col] = shifted.ewm(
                    halflife=hl,
                    adjust=False
                ).mean()
                feat_cols.append(col)

        if include_roll:
            for w in roll_windows:
                col = f"roll_w{w}_lag{lag}"
                df_lagged[col] = shifted.rolling(
                    window=w,
                    min_periods=min_periods
                ).mean()
                feat_cols.append(col)

    df_lagged[value_col] = s
    return df_lagged, feat_cols

def make_origin_feature_vector(
    df: pd.DataFrame,
    *,
    value_col: str = "sales_norm",
    k: int = 7,
    include_ewm: bool = True,
    include_roll: bool = True,
    ewm_halflives: Sequence[int] = (2, 3, 4),
    roll_windows: Sequence[int] = (3, 4, 5, 6),
    min_periods: int = 1,
) -> np.ndarray:
    """
    The model for horizon h is trained with features at *target date* t+h:
      lag_h(t+h) = y(t), lag_(h+j)(t+h) = y(t-j).
    At a forecast origin t, construct that SAME information with
    origin-anchored lags 0..k-1.  This aligns lag/EWM/rolling features
    for all horizons without knowing y(t+1), y(t+2), ...
    """
    origin_features, origin_cols = make_lag_ewm_roll_df(
        df, value_col=value_col, h=0, k=k,
        include_ewm=include_ewm, include_roll=include_roll,
        ewm_halflives=ewm_halflives,
        roll_windows=roll_windows, min_periods=min_periods,
    )
    latest = origin_features[origin_cols].iloc[-1]
    if latest.isna().any() or not np.isfinite(latest.to_numpy(dtype=float)).all():
        raise ValueError("No features available at the forecast origin. Check for missing values or insufficient history.")
    return latest.to_numpy(dtype=float)


# Temporal weight helper (used by new loss and numeric checks)
import numpy as np
import pandas as pd

def _recency_month_weights(target_dates, half_life_months):
    """Half-life age weighting using realized TRAINING target dates; sum(weights)=1.

    A 24-month-old observation gets half the weight of a current observation
    when half_life_months=24. This never accesses actual future targets.
    """
    half_life = float(half_life_months)
    if not np.isfinite(half_life) or half_life <= 0:
        raise ValueError("recency_half_life must be positive and finite")
    idx = pd.DatetimeIndex(target_dates)
    if len(idx) == 0 or idx.hasnans:
        raise ValueError("Training target dates must be nonempty and finite")
    latest = idx.max()
    age_months = np.asarray(
        (latest.year - idx.year) * 12 + (latest.month - idx.month),
        dtype=float
    )
    if np.any(age_months < 0):
        raise ValueError("Negative target age")
    raw = np.exp2(-age_months / half_life)
    total = float(np.sum(raw))
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Recency sample weights underflowed")
    return raw / total


STABILITY_TYPES = (
    "none", "sum_cap", "l1_cap", "directional_cap",
    "lag_decay_weighted_l1_cap", "volatility_adaptive_l1_cap",
)

CONSTRAINT_OPTUNA_RANGES = {
    "sum_cap": {"coef_cap": (0.75, 1.50)},
    "l1_cap": {"coef_cap": (0.75, 1.50)},
    "directional_cap": {"directional_pos_cap": (0.25, 1.50), "directional_neg_cap": (0.25, 1.50)},
    "lag_decay_weighted_l1_cap": {"coef_cap": (0.75, 1.50), "lag_decay_rho": (0.0, 0.75)},
    "volatility_adaptive_l1_cap": {"coef_cap": (0.75, 1.50), "volatility_eta": (0.0, 2.0)},
}

def _training_volatility_ratio(sales_raw, recent_changes=6):
    """Sigma(last up-to-6 monthly sales changes)/Sigma(all training sales changes).

    Uses training history ONLY, with no access to future targets.
    If insufficient information or nearly-constant changes, fallback=1.
    """
    import numpy as np
    values = np.asarray(sales_raw, dtype=float).reshape(-1)
    if not np.isfinite(values).all() or len(values) < 5:
        return 1.0
    changes = np.diff(values)
    if len(changes) < 4:
        return 1.0
    recent = changes[-min(int(recent_changes), len(changes)):]
    sigma_all = float(np.std(changes, ddof=1))
    sigma_recent = float(np.std(recent, ddof=1))
    if not np.isfinite(sigma_all) or sigma_all <= 1e-10 or not np.isfinite(sigma_recent):
        return 1.0
    return float(sigma_recent / sigma_all)


def _lag_age_weights(feature_names, lag_decay_rho, expected_dim):
    """Weights for columns lag_h, lag_(h+1), ...; other features weight 1.

    The first available lag is age 0 regardless of forecasting horizon.
    """
    import re
    import numpy as np
    if feature_names is None or len(feature_names) != expected_dim:
        raise ValueError("Lag decay requires one coefficient per training feature.")
    rho = float(lag_decay_rho)
    if not np.isfinite(rho) or rho < 0:
        raise ValueError("lag_decay_rho must be finite and nonnegative.")
    weights = np.ones(expected_dim, dtype=float)
    lag_items=[]
    for i, name in enumerate(feature_names):
        match=re.fullmatch(r"lag_(\d+)", str(name))
        if match:
            lag_items.append((i,int(match.group(1))))
    if len(lag_items) > 1:
        min_lag=min(lag_id for _,lag_id in lag_items)
        for idx, lag_id in lag_items:
            weights[idx] = 1.0 + rho * (lag_id - min_lag)
    return weights


def _validate_stability(constraint_type, coef_cap, stability_lambda,
                        directional_pos_cap=1.0, directional_neg_cap=1.0,
                        lag_decay_rho=0.25, volatility_eta=0.5):
    import numpy as np
    if constraint_type not in STABILITY_TYPES:
        raise ValueError(f"Choose a constraint_type from {STABILITY_TYPES}.")
    for name, value in (("coef_cap",coef_cap),("directional_pos_cap",directional_pos_cap),
                        ("directional_neg_cap",directional_neg_cap)):
        if not np.isfinite(float(value)) or float(value) <= 0:
            raise ValueError(f"{name} must be positive and finite.")
    if not np.isfinite(float(stability_lambda)) or float(stability_lambda) < 0:
        raise ValueError("stability_lambda cannot be negative.")
    for name,value in (("lag_decay_rho",lag_decay_rho),("volatility_eta",volatility_eta)):
        if not np.isfinite(float(value)) or float(value) < 0:
            raise ValueError(f"{name} must be finite and nonnegative.")


def _apply_coef_stability(problem, w, *, constraint_type="none", coef_cap=1.5,
                          stability_lambda=0.1, directional_pos_cap=1.0,
                          directional_neg_cap=1.0, lag_decay_rho=0.25,
                          volatility_eta=0.5, feature_names=None, volatility_ratio=1.0):
    """Add convex coefficient hard constraints without changing base loss.

    Intercept is never restricted. Volatility_ratio must be computed from
    training-only sales by _training_volatility_ratio, not from validation labels.
    """
    import numpy as np
    _validate_stability(constraint_type, coef_cap, stability_lambda,
                        directional_pos_cap, directional_neg_cap,
                        lag_decay_rho, volatility_eta)
    if constraint_type == "none":
        return problem
    constraints=list(problem.constraints)
    expr=problem.objective.expr
    if constraint_type == "sum_cap":
        constraints += [cp.sum(w) <= coef_cap, cp.sum(w) >= -coef_cap]
    elif constraint_type == "l1_cap":
        constraints += [cp.norm1(w) <= coef_cap]
    elif constraint_type == "directional_cap":
        constraints += [cp.sum(cp.pos(w)) <= directional_pos_cap,
                        cp.sum(cp.pos(-w)) <= directional_neg_cap]
    elif constraint_type == "lag_decay_weighted_l1_cap":
        lag_weights=_lag_age_weights(feature_names,lag_decay_rho,int(w.shape[0]))
        constraints += [cp.sum(cp.multiply(lag_weights,cp.abs(w))) <= coef_cap]
    elif constraint_type == "volatility_adaptive_l1_cap":
        ratio=float(volatility_ratio)
        if not np.isfinite(ratio) or ratio < 0:
            raise ValueError("Invalid volatility_ratio.")
        effective_cap=float(coef_cap)/(1.0+float(volatility_eta)*max(0.0,ratio-1.0))
        constraints += [cp.norm1(w) <= effective_cap]
    return cp.Problem(cp.Minimize(expr),constraints)


# Signed variance loss.
def ridge_reference_residuals(X_train, y_train, ridge=0.1):
    """Return train-only reference residuals for frozen sign partitions."""
    X = np.asarray(X_train, dtype=float)
    y = np.asarray(y_train, dtype=float).reshape(-1)
    if X.ndim != 2 or X.shape[0] != y.size:
        raise ValueError("X_train must be 2D and match y_train length")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("training data contains NaN or inf")
    if ridge < 0:
        raise ValueError("ridge must be nonnegative")
    xbar = X.mean(axis=0)
    ybar = y.mean()
    xc = X - xbar
    yc = y - ybar
    coef = np.linalg.solve(xc.T @ xc + max(float(ridge), 1e-8) * np.eye(X.shape[1]), xc.T @ yc)
    intercept = ybar - xbar @ coef
    return y - (X @ coef + intercept)


def asymmetric_signed_variance_loss_cp(
    residual,
    reference_residuals,
    *,
    epsilon=0.1,
    alpha_asym=0.7,
    gamma_pos=0.05,
    gamma_neg=0.05,
    min_group_size=3,
):
    """Build a DCP-convex loss from CVXPY residuals, using FROZEN sign masks.

    r = y - yhat (normalized target scale).
    Positive r: underprediction; negative r: overprediction.
    Each variance is computed around its own group's mean (not around zero).
    The two group memberships are obtained from reference_residuals, so
    this is conditional variance for the fixed *reference* sign groups.
    Returns loss_expression, metadata.
    """
    if cp is None:
        raise ImportError("Install cvxpy in Jupyter: %pip install cvxpy")
    ref = np.asarray(reference_residuals, dtype=float).reshape(-1)
    if not np.isfinite(ref).all():
        raise ValueError("reference_residuals must be finite")
    if residual.shape[0] != ref.size:
        raise ValueError("residual and reference_residuals lengths differ")
    if epsilon < 0 or not 0 < alpha_asym < 1 or gamma_pos < 0 or gamma_neg < 0:
        raise ValueError("epsilon>=0, 0<alpha_asym<1 and gammas>=0 required")
    if min_group_size < 2:
        raise ValueError("min_group_size must be >= 2")

    n = ref.size
    positive_excess = cp.pos(residual - float(epsilon))
    negative_excess = cp.pos(-residual - float(epsilon))
    asymmetric_part = (
        float(alpha_asym) * cp.sum(positive_excess)
        + (1 - float(alpha_asym)) * cp.sum(negative_excess)
    ) / n

    positive_index = np.flatnonzero(ref > epsilon)
    negative_index = np.flatnonzero(ref < -epsilon)

    positive_var = cp.Constant(0.0)
    negative_var = cp.Constant(0.0)
    if len(positive_index) >= min_group_size:
        group = residual[positive_index]  # affine expression: y_i - yhat_i
        positive_var = cp.sum_squares(group - cp.sum(group) / len(positive_index)) / len(positive_index)
    if len(negative_index) >= min_group_size:
        group = -residual[negative_index]
        negative_var = cp.sum_squares(group - cp.sum(group) / len(negative_index)) / len(negative_index)

    loss = asymmetric_part + float(gamma_pos) * positive_var + float(gamma_neg) * negative_var
    return loss, {
        "n_under_reference": int(len(positive_index)),
        "n_over_reference": int(len(negative_index)),
        "n_in_epsilon_reference": int(n - len(positive_index) - len(negative_index)),
        "positive_variance_used": bool(len(positive_index) >= min_group_size),
        "negative_variance_used": bool(len(negative_index) >= min_group_size),
    }


def signed_variance_loss_numpy(
    y_true, y_pred, *, epsilon=0.1, alpha_asym=0.7,
    gamma_pos=0.05, gamma_neg=0.05,
):
    """Exact *current-sign* objective for diagnostics (not a convex CVXPY objective)."""
    y = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if y.shape != yp.shape:
        raise ValueError("shape mismatch")
    r = (y - yp).reshape(-1)
    up = np.maximum(r - epsilon, 0)
    down = np.maximum(-r - epsilon, 0)
    pos = up[up > 0]
    neg = down[down > 0]
    var_pos = float(np.var(pos)) if pos.size >= 2 else 0.0
    var_neg = float(np.var(neg)) if neg.size >= 2 else 0.0
    asym = float(alpha_asym * up.mean() + (1-alpha_asym) * down.mean())
    return {
        "loss": asym + gamma_pos * var_pos + gamma_neg * var_neg,
        "asymmetric_part": asym,
        "variance_under": var_pos,
        "variance_over": var_neg,
        "n_under": int(pos.size),
        "n_over": int(neg.size),
    }


# 21. LOSS: Damped-trend historical reference (both upward & downward trends).
# This is a Holt-inspired *soft trend prior*, NOT an ETS/Holt fitted model.
# No future observations are used to form the reference for a target's anchor.
def damped_trend_reference_norm(sales_norm, target_dates, horizon, phi=0.85,
                                ewm_alpha=0.35):
    """Historical horizon-h damped baseline for each target timestamp.

    For target t, anchor=t-h, level=y_anchor, and trend is an EWMA of
    signed month-to-month changes through anchor only:
      baseline_t = y_anchor + trend_anchor * sum(phi**j, j=1..h).
    A negative trend stays negative but is damped in *magnitude* identically.
    Outputs NaN if the anchor has no available historical trend estimate.
    """
    h = int(horizon)
    phi = float(phi)
    if h < 1 or not (0.0 < phi < 1.0):
        raise ValueError("horizon >=1 and 0 < damped_phi < 1 required")
    if not (0.0 < float(ewm_alpha) <= 1.0):
        raise ValueError("ewm_alpha must be in (0,1]")
    s = pd.Series(sales_norm, dtype=float).sort_index()
    if not s.index.is_unique or not s.index.is_monotonic_increasing:
        raise ValueError("sales target-date index must be unique and chronological")
    # IMPORTANT: .shift(h) moves only past information to the target date.
    level_at_anchor = s.shift(h)
    trend_at_anchor = s.diff().ewm(alpha=ewm_alpha, adjust=False, min_periods=1).mean().shift(h)
    damp_sum = phi * (1.0 - phi**h) / (1.0 - phi)
    aligned = (level_at_anchor + damp_sum * trend_at_anchor).reindex(pd.Index(target_dates))
    return aligned.to_numpy(dtype=float)


# =============================================================
# Solver router: EXACT CVXPY objectives/constraints are unchanged.
# CVXPY AUTO: OSQP for representable QPs; CLARABEL for conic;
# optional ECOS; original SCS always a fallback when installed.
# SciPy is limited to the EXACT differentiable log-cosh and
# softplus_sym primal objectives. L1/directional constraints are
# represented by exact linear epigraph variables for SLSQP/trust-constr.
# =============================================================
from collections import Counter
from scipy.optimize import minimize, LinearConstraint, Bounds
from scipy.special import expit

SOLVER_BACKENDS = (
    "AUTO", "AUTO_SCIPY_SMOOTH", "SCS", "CLARABEL", "OSQP", "ECOS",
    "SCIPY_LBFGSB", "SCIPY_BFGS", "SCIPY_SLSQP", "SCIPY_TRUST_CONSTR",
    "SCIPY_NELDER_MEAD", "SCIPY_POWELL",
)
_SOLVER_SMOOTH_LOSSES = frozenset(("softplus_sym", "log_cosh"))
SOLVER_USAGE_COUNTS = Counter()
SOLVER_FAILURE_COUNTS = Counter()


def _solver_mode(value):
    mode = str(value).strip().upper().replace("-", "_")
    aliases = {
        "SCIPY_L_BFGS_B": "SCIPY_LBFGSB", "SCIPY_TRUST_CONSTR": "SCIPY_TRUST_CONSTR",
        "SCIPY_NELDER_MEAD": "SCIPY_NELDER_MEAD", "SCIPY_LBFGS_B": "SCIPY_LBFGSB",
    }
    mode = aliases.get(mode, mode)
    if mode not in SOLVER_BACKENDS:
        raise ValueError(f"Invalid solver_backend={value!r}. Choose from {SOLVER_BACKENDS}.")
    return mode


def _solver_is_scipy_for_loss(mode, loss, constraint_type):
    mode = _solver_mode(mode)
    if mode.startswith("SCIPY_"):
        if loss not in _SOLVER_SMOOTH_LOSSES:
            raise ValueError(
                f"{mode} supports only {tuple(sorted(_SOLVER_SMOOTH_LOSSES))}. "
                f"Use AUTO for {loss!r}."
            )
        if mode in ("SCIPY_LBFGSB", "SCIPY_BFGS", "SCIPY_NELDER_MEAD", "SCIPY_POWELL") and constraint_type != "none":
            raise ValueError(f"{mode} cannot enforce {constraint_type!r}. "
                             "Use SLSQP, trust-constr or CVXPY AUTO.")
        return True
    return mode == "AUTO_SCIPY_SMOOTH" and loss in _SOLVER_SMOOTH_LOSSES and constraint_type == "none"


def _solve_cvxpy_adaptive(prob, *, loss_name, constraint_type,
                          solver_backend="AUTO", scs_max_iters=6000, scs_eps=None):
    """Solve an unchanged DCP problem; never quietly drop a hard constraint.

    AUTO tries OSQP only when `prob.is_qp()`; otherwise CLARABEL/ECOS/SCS.
    Explicit solver selects exactly ONE backend, failing if unavailable/incompatible.
    """
    mode = _solver_mode(solver_backend)
    if mode.startswith("SCIPY_"):
        raise ValueError("The SciPy backend requires the smooth primal solver.")
    if cp is None:
        raise ImportError("Install CVXPY and its solvers from requirements.txt.")
    if not prob.is_dcp():
        raise ValueError(f"DCP check failed for loss={loss_name}, constraint={constraint_type}.")
    installed = set(cp.installed_solvers())
    is_qp = bool(prob.is_qp())
    if mode in ("AUTO", "AUTO_SCIPY_SMOOTH"):
        preferred = (["OSQP", "CLARABEL", "ECOS", "SCS"] if is_qp
                     else ["CLARABEL", "ECOS", "SCS"])
        candidates = [name for name in preferred if name in installed]
    else:
        if mode not in installed:
            raise RuntimeError(f"{mode} is unavailable in CVXPY. Installed solvers include {sorted(installed)}.")
        if mode == "OSQP" and not is_qp:
            raise ValueError(f"OSQP requires a quadratic program. {loss_name}/{constraint_type} "
                             "cannot be represented as a QP. Use CLARABEL or AUTO.")
        candidates = [mode]
    if not candidates:
        raise RuntimeError("No compatible CVXPY solver found. Install the dependencies in requirements.txt.")

    diagnostics = []
    for name in candidates:
        if name == "OSQP":
            opts = {"max_iter": 20000, "eps_abs": 1e-6, "eps_rel": 1e-6}
        elif name == "CLARABEL":
            opts = {"max_iter": 200}  # otherwise library's default tolerances
        elif name == "ECOS":
            opts = {"max_iters": 1000}
        else:
            opts = {"max_iters": int(scs_max_iters)}
            if scs_eps is not None:
                opts["eps"] = float(scs_eps)
        try:
            prob.solve(solver=name, warm_start=True, **opts)
            if str(prob.status).lower() in ("optimal", "optimal_inaccurate") and np.isfinite(prob.value):
                # A numerical solver must respect original primal constraints.
                max_violation = 0.0
                for c in prob.constraints:
                    v = c.violation()
                    if v is None:
                        raise RuntimeError("Unable to evaluate primal constraint violation.")
                    max_violation = max(max_violation, float(np.max(np.abs(v))))
                if max_violation > 1e-3:
                    raise RuntimeError(f"Constraint violation {max_violation:.3g} > 1e-3")
                SOLVER_USAGE_COUNTS[(loss_name, constraint_type, name, str(prob.status))] += 1
                return name
            diagnostics.append(f"{name}: status={prob.status}")
        except Exception as exc:
            diagnostics.append(f"{name}: {type(exc).__name__}: {str(exc)[:180]}")
            SOLVER_FAILURE_COUNTS[(loss_name, constraint_type, name)] += 1
    raise RuntimeError(f"CVXPY failed [{loss_name}, {constraint_type}, QP={is_qp}] "
                       + " | ".join(diagnostics))


def _scipy_smooth_primal_fit(X, y, *, loss_name, lambda_reg,
                             constraint_type="none", coef_cap=1.5,
                             directional_pos_cap=1.0, directional_neg_cap=1.0,
                             lag_decay_rho=0.25, volatility_eta=0.5,
                             feature_names=None, volatility_ratio=1.0,
                             solver_backend="SCIPY_LBFGSB"):
    """Exact smooth primal for log_cosh / softplus_sym; no surrogate penalty.

    L1, weighted L1, and signed caps use auxiliary nonnegative epigraph
    variables; constraints remain linear (not a soft/approximate penalty).
    """
    mode = _solver_mode(solver_backend)
    if mode == "AUTO_SCIPY_SMOOTH":
        mode = "SCIPY_LBFGSB" if constraint_type == "none" else "SCIPY_SLSQP"
    if not _solver_is_scipy_for_loss(mode, loss_name, constraint_type):
        raise ValueError("Unsupported SciPy backend.")
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    if X.ndim != 2 or y.shape != (X.shape[0],) or X.shape[0] == 0:
        raise ValueError("Incompatible X and y dimensions.")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("X and y must be finite.")
    lam = float(lambda_reg)
    if not np.isfinite(lam) or lam < 0:
        raise ValueError("lambda_reg must be finite and nonnegative.")
    n, d = X.shape
    naux = 2 * d if constraint_type == "directional_cap" else (d if constraint_type in (
        "l1_cap", "lag_decay_weighted_l1_cap", "volatility_adaptive_l1_cap") else 0)
    size = d + 1 + naux
    x0 = np.zeros(size)
    x0[d] = float(np.median(y))
    lower = np.full(size, -np.inf)
    upper = np.full(size, np.inf)
    if naux:
        lower[d + 1:] = 0.0

    def f_and_grad(z):
        w = z[:d]
        r = y - (X @ w + z[d])
        if loss_name == "log_cosh":
            loss_val = float(np.mean(np.logaddexp(r, -r) - np.log(2.0)))
            dr = np.tanh(r)
        elif loss_name == "softplus_sym":
            loss_val = float(np.mean(0.5 * (np.logaddexp(0.0, r) + np.logaddexp(0.0, -r))))
            dr = expit(r) - 0.5
        else:
            raise ValueError("Unsupported smooth loss.")
        value = loss_val + 0.5 * lam * (w @ w)
        grad = np.zeros(size)
        grad[:d] = -(X.T @ dr) / n + lam * w
        grad[d] = -float(np.mean(dr))
        return float(value), grad

    rows, lo, hi = [], [], []
    def add_row(coeffs, lb=-np.inf, ub=np.inf):
        rows.append(np.asarray(coeffs, dtype=float))
        lo.append(float(lb))
        hi.append(float(ub))
    if constraint_type == "sum_cap":
        row = np.zeros(size); row[:d] = 1.0
        add_row(row, -float(coef_cap), float(coef_cap))
    elif naux:
        for j in range(d):
            # p_j >= w_j (and p_j >=0); for L1: t_j >= +/- w_j.
            row = np.zeros(size); row[j] = -1; row[d + 1 + j] = 1
            add_row(row, lb=0.0)
            if constraint_type == "directional_cap":
                row = np.zeros(size); row[j] = 1; row[d + 1 + d + j] = 1
                add_row(row, lb=0.0)
            else:
                row = np.zeros(size); row[j] = 1; row[d + 1 + j] = 1
                add_row(row, lb=0.0)
        if constraint_type == "directional_cap":
            row = np.zeros(size); row[d + 1:d + 1 + d] = 1
            add_row(row, ub=float(directional_pos_cap))
            row = np.zeros(size); row[d + 1 + d:] = 1
            add_row(row, ub=float(directional_neg_cap))
        else:
            if constraint_type == "lag_decay_weighted_l1_cap":
                weights = _lag_age_weights(feature_names, lag_decay_rho, d)
            else:
                weights = np.ones(d)
            if constraint_type == "volatility_adaptive_l1_cap":
                cap = float(coef_cap) / (1.0 + float(volatility_eta)
                                         * max(0.0, float(volatility_ratio) - 1.0))
            else:
                cap = float(coef_cap)
            row = np.zeros(size); row[d + 1:] = weights
            add_row(row, ub=cap)
    elif constraint_type != "none":
        raise ValueError(f"Unknown constraint {constraint_type}.")

    linear_constraints = ([LinearConstraint(np.vstack(rows), np.asarray(lo), np.asarray(hi))]
                          if rows else [])
    bounds = Bounds(lower, upper)
    method_map = {
        "SCIPY_LBFGSB": "L-BFGS-B", "SCIPY_BFGS": "BFGS",
        "SCIPY_SLSQP": "SLSQP", "SCIPY_TRUST_CONSTR": "trust-constr",
        "SCIPY_NELDER_MEAD": "Nelder-Mead", "SCIPY_POWELL": "Powell",
    }
    scipy_method = method_map[mode]
    options = ({"maxiter": 1500, "ftol": 1e-10} if scipy_method == "SLSQP" else
               {"maxiter": 1000, "gtol": 1e-9} if scipy_method in ("L-BFGS-B", "BFGS") else
               {"maxiter": 600, "gtol": 1e-9, "xtol": 1e-10, "barrier_tol": 1e-9}
               if scipy_method == "trust-constr" else {"maxiter": 4000})
    kwargs = {"method": scipy_method, "options": options}
    if scipy_method not in ("BFGS", "Nelder-Mead", "Powell"):
        kwargs["bounds"] = bounds
    if scipy_method in ("SLSQP", "trust-constr"):
        kwargs["constraints"] = linear_constraints
    if scipy_method not in ("Nelder-Mead", "Powell"):
        kwargs["jac"] = lambda z: f_and_grad(z)[1]
    result = minimize(lambda z: f_and_grad(z)[0], x0, **kwargs)
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise RuntimeError(f"SciPy {scipy_method} returned an overflow or NaN.")
    if linear_constraints:
        vals = np.vstack(rows) @ result.x
        violation = max(float(np.max(np.maximum(np.asarray(lo) - vals, 0.0))),
                        float(np.max(np.maximum(vals - np.asarray(hi), 0.0))))
        if violation > 1e-5:
            raise RuntimeError(f"SciPy {scipy_method}: hard constraint violation={violation:.2e}")
    # Some SciPy versions flag precision-loss near the minimum despite a tiny
    # final gradient, so accept only if KKT-ish first-order check is small.
    if not result.success:
        if constraint_type != "none" or np.linalg.norm(f_and_grad(result.x)[1], ord=np.inf) > 5e-5:
            raise RuntimeError(f"SciPy {scipy_method}: {result.message}")
    SOLVER_USAGE_COUNTS[(loss_name, constraint_type, scipy_method, "success")] += 1
    return np.asarray(result.x[:d], dtype=float), float(result.x[d])


def solver_usage_table():
    return pd.DataFrame([
        {"loss": k[0], "constraint_type": k[1], "solver": k[2], "status": k[3], "n_solves": int(v)}
        for k, v in sorted(SOLVER_USAGE_COUNTS.items())
    ])


def true_bundle_bmrm_forecast(
    df, start_date, *,
    forecast_horizon: int = 6,
    max_lag_k: int = 7,
    include_ewm: bool = True,
    include_roll: bool = True,
    ewm_halflives=(2, 3, 4),
    roll_windows=(3, 4, 5, 6),
    min_periods: int = 1,
    epsilon=0.1,
    recency_half_life=24.0,
    damped_phi=0.85,
    damped_trend_weight=0.05,
    gamma_pos=0.05,
    gamma_neg=0.05,
    loss_coef_under_linear=1.0,
    loss_coef_over_linear=1.0,
    loss_coef_under_quad=1.0,
    loss_coef_over_quad=1.0,
    lambda_reg=0.1,
    lambda_l1=0.01,
    lambda_l2=0.1,
    owa_power=1.0,
    max_iter=100,
    bundle_size=10,
    rho=1.0,
    loss="epsilon",
    tau=0.5,
    alpha_asym=0.7,
    delta=1.0,
    constraint_type="none",
    coef_cap=1.5,
    directional_pos_cap=1.0,
    directional_neg_cap=1.0,
    lag_decay_rho=0.25,
    volatility_eta=0.5,

    stability_lambda=0.1,
    only_horizon=None,
    relative_floor_ratio=0.05,
    solver_backend="AUTO"
):

    _validate_stability(constraint_type, coef_cap, stability_lambda,
                        directional_pos_cap, directional_neg_cap, lag_decay_rho, volatility_eta)
    if not 0 < float(relative_floor_ratio) <= 1:
        raise ValueError("relative_floor_ratio must be in (0, 1].")
    if float(epsilon) < 0:
        raise ValueError("epsilon cannot be negative.")
    if cp is None:
        raise ImportError("Install CVXPY using the project requirements.")
    solver_backend = _solver_mode(solver_backend)
    if solver_backend.startswith("SCIPY_") and loss not in _SOLVER_SMOOTH_LOSSES:
        raise ValueError(f"SciPy smooth primal supports only {_SOLVER_SMOOTH_LOSSES}. Received {loss}.")

    df = df.copy()
    df = df[df["monthly"] <= start_date].copy()
    df["monthly"] = pd.to_datetime(df["monthly"])
    df.sort_values("monthly", inplace=True)
    df.set_index("monthly", inplace=True)

    # Fixed per-origin ratio: no future actuals or validation targets.
    volatility_ratio = _training_volatility_ratio(df["sales"].to_numpy(dtype=float))

    mean_sales = df["sales"].mean()
    std_sales = df["sales"].std()
    if len(df) < 2:
        raise ValueError("Training requires at least two observations.")
    if std_sales == 0.0:
        horizons = range(1, forecast_horizon + 1) if only_horizon is None else [int(only_horizon)]
        return pd.DataFrame([(df.index[-1] + MonthEnd(h), mean_sales, h) for h in horizons],
                            columns=["monthly", "sales_prediction", "Horizon"])
    df["sales_norm"] = (df["sales"] - mean_sales) / std_sales

    results = []
    last_date = df.index[-1]

    horizons_to_fit = (range(1, forecast_horizon + 1) if only_horizon is None
                       else [int(only_horizon)])
    for h in horizons_to_fit:

        df_lagged, feat_cols = make_lag_ewm_roll_df(
            df,
            value_col="sales_norm",
            h=h,
            k=max_lag_k,
            include_ewm=include_ewm,
            include_roll=include_roll,
            ewm_halflives=ewm_halflives,
            roll_windows=roll_windows,
            min_periods=min_periods,
        )

        data_model = df_lagged.dropna(
            subset=feat_cols + ["sales_norm"]
        ).copy()

        if data_model.empty:
            raise ValueError(f"No training rows remain at T+{h}. Check the lag and rolling windows.")
        X_np = data_model[feat_cols].values.astype(float)
        y_np = data_model["sales_norm"].values.astype(float)

        y = cp.Constant(y_np)
        n, d = X_np.shape

        alpha = cp.Variable(n)
        alpha_star = cp.Variable(n)
        K_val = (X_np @ X_np.T).astype(np.double)
        K = cp.psd_wrap(K_val)

        bundle = []
        w_prev = np.zeros(d)

        if loss == "epsilon":

            if constraint_type == "none":

                dual_objective = cp.Maximize(
                    -0.5 * cp.quad_form(alpha - alpha_star, K)
                    + cp.sum(cp.multiply(y_np, alpha - alpha_star))
                    - epsilon * cp.sum(alpha + alpha_star)
                )

                C = 1.0 / (len(y_np) * float(lambda_reg))

                constraints = [
                    cp.sum(alpha - alpha_star) == 0,
                    alpha >= 0,
                    alpha <= C,
                    alpha_star >= 0,
                    alpha_star <= C,
                ]

                problem = cp.Problem(dual_objective, constraints)
                _solve_cvxpy_adaptive(
                    problem, loss_name=loss, constraint_type=constraint_type,
                    solver_backend=solver_backend, scs_max_iters=5000
                )

                if str(problem.status).lower() not in {
                    "optimal",
                    "optimal_inaccurate"
                }:
                    continue

                a_val = np.asarray(alpha.value).reshape(-1)
                a_star_val = np.asarray(alpha_star.value).reshape(-1)
                w_prev = X_np.T @ (a_val - a_star_val)

                y_lin = X_np @ w_prev
                r = y_np - y_lin
                tol = 1e-4

                sv_pos = (a_val > tol) & (a_val < C - tol)
                sv_neg = (a_star_val > tol) & (a_star_val < C - tol)
                sv_any = sv_pos | sv_neg

                if np.any(sv_any):
                    b_cand = []
                    idx = np.where(sv_any)[0]

                    for i in idx:
                        if sv_pos[i]:
                            b_cand.append(y_np[i] - y_lin[i] - epsilon)
                        if sv_neg[i]:
                            b_cand.append(y_np[i] - y_lin[i] + epsilon)

                    b_val = float(np.median(b_cand))
                else:
                    in_tube = np.abs(r) <= epsilon
                    b_val = (
                        float(np.mean(r[in_tube]))
                        if np.any(in_tube)
                        else float(np.mean(r))
                    )

            else:
                # Solve the constrained primal directly.

                w = cp.Variable(d)
                b = cp.Variable()
                residual = y_np - (X_np @ w + b)
                loss_expr = cp.sum(cp.pos(cp.abs(residual) - float(epsilon))) / n
                obj = cp.Minimize(loss_expr + 0.5 * float(lambda_reg) * cp.sum_squares(w))
                prob = cp.Problem(obj)
                prob = _apply_coef_stability(
                    prob, w, constraint_type=constraint_type,
                    coef_cap=coef_cap, stability_lambda=stability_lambda, directional_pos_cap=directional_pos_cap, directional_neg_cap=directional_neg_cap, lag_decay_rho=lag_decay_rho, volatility_eta=volatility_eta,
                feature_names=feat_cols, volatility_ratio=volatility_ratio)
                _solve_cvxpy_adaptive(
                    prob, loss_name=loss, constraint_type=constraint_type,
                    solver_backend=solver_backend, scs_max_iters=8000, scs_eps=1e-5
                )
                if prob.status not in ("optimal", "optimal_inaccurate") or w.value is None:
                    raise RuntimeError(f"Primal epsilon SVR failed with status {prob.status}.")
                w_prev = np.asarray(w.value, dtype=float).reshape(-1)
                b_val = float(b.value)

        elif loss == "epsilon_bundle":

            X = X_np.astype(float)
            y = y_np.astype(float)
            n, d = X_np.shape

            bundle = []
            lambda_reg = float(lambda_reg)
            rho = float(rho)
            rho_b = float(rho)

            w_prev = np.zeros(d, dtype=float)
            b_prev = 0.0
            tol_w = 1e-4
            tol_b = 1e-5
            fail_count = 0

            def loss_and_subgrad(w, b):
                y_lin = X @ w + b
                r = y - y_lin
                abs_r = np.abs(r)

                active = abs_r > epsilon
                loss_vec = np.maximum(0.0, abs_r - epsilon)
                L = float(np.mean(loss_vec))

                s = np.zeros_like(r)
                s[active] = np.sign(r[active])

                g_w = -(X.T @ s) / n
                g_b = -float(np.sum(s) / n)

                return L, g_w, g_b

            for iteration in range(1, max_iter + 1):

                L_prev, g_w, g_b = loss_and_subgrad(
                    w_prev, b_prev
                )

                c = (
                    L_prev
                    - float(g_w @ w_prev)
                    - float(g_b * b_prev)
                )

                bundle.append(
                    (g_w.copy(), float(g_b), float(c))
                )

                if len(bundle) > bundle_size:
                    bundle.pop(0)

                w_var = cp.Variable(d)
                t_var = cp.Variable()
                b_var = cp.Variable()

                cuts = []
                for (gw, gb, ck) in bundle:
                    cuts.append(
                        t_var >= ck + gw @ w_var + gb * b_var
                    )

                obj = cp.Minimize(
                    t_var
                    + 0.5 * lambda_reg * cp.sum_squares(w_var)
                    + 0.5 * rho * cp.sum_squares(w_var - w_prev)
                    + 0.5 * rho_b * cp.square(b_var - b_prev)
                )

                prob = cp.Problem(obj, cuts)
                prob = _apply_coef_stability(
                    prob, w_var, constraint_type=constraint_type,
                    coef_cap=coef_cap, stability_lambda=stability_lambda, directional_pos_cap=directional_pos_cap, directional_neg_cap=directional_neg_cap, lag_decay_rho=lag_decay_rho, volatility_eta=volatility_eta,
                feature_names=feat_cols, volatility_ratio=volatility_ratio
                )
                try:
                    _solve_cvxpy_adaptive(
                        prob, loss_name=loss, constraint_type=constraint_type,
                        solver_backend=solver_backend, scs_max_iters=1000
                    )
                except RuntimeError:
                    fail_count += 1
                    if fail_count <= 3:
                        rho *= 10.0
                        rho_b *= 10.0
                        continue
                    break

                if str(prob.status).lower() not in {
                    "optimal",
                    "optimal_inaccurate"
                }:
                    fail_count += 1
                    if fail_count <= 3:
                        rho *= 10.0
                        rho_b *= 10.0
                        continue
                    else:
                        break
                else:
                    fail_count = 0

                w_new = np.asarray(
                    w_var.value,
                    dtype=float
                ).reshape(-1)

                b_new = float(b_var.value)

                if (
                    np.linalg.norm(w_new - w_prev) < tol_w
                    and abs(b_new - b_prev) < tol_b
                ):
                    w_prev, b_prev = w_new, b_new
                    break

                w_prev, b_prev = w_new, b_new

            w_prev = np.asarray(w_prev, dtype=float)
            b_val = float(b_prev)

        elif loss == "asymmetric":

            alpha_asym = float(alpha_asym)
            X = cp.Constant(X_np)
            y = cp.Constant(y_np)
            n, d = X_np.shape

            w = cp.Variable(d)
            b = cp.Variable()
            residual = y - (X @ w + b)

            loss_expr = (
                cp.sum(
                    alpha_asym * cp.pos(residual)
                    + (1 - alpha_asym) * cp.pos(-residual)
                )
            ) / len(y_np)

            obj = cp.Minimize(
                loss_expr
                + 0.5 * lambda_reg * cp.sum_squares(w)
            )

            prob = cp.Problem(obj)
            prob = _apply_coef_stability(
                prob, w, constraint_type=constraint_type,
                coef_cap=coef_cap, stability_lambda=stability_lambda, directional_pos_cap=directional_pos_cap, directional_neg_cap=directional_neg_cap, lag_decay_rho=lag_decay_rho, volatility_eta=volatility_eta,
                feature_names=feat_cols, volatility_ratio=volatility_ratio
            )
            _solve_cvxpy_adaptive(
                prob, loss_name=loss, constraint_type=constraint_type,
                solver_backend=solver_backend, scs_max_iters=6000
            )

            w_prev = np.array(w.value, dtype=float)
            b_val = float(b.value)

        elif loss == "pinball":

            tau = float(tau)
            X = cp.Constant(X_np)
            y = cp.Constant(y_np)
            n, d = X_np.shape

            w = cp.Variable(d)
            b = cp.Variable()
            residual = y - (X @ w + b)

            loss_expr = (
                cp.sum(
                    cp.maximum(
                        tau * residual,
                        (tau - 1) * residual
                    )
                )
            ) / len(y_np)

            obj = cp.Minimize(
                loss_expr
                + 0.5 * lambda_reg * cp.sum_squares(w)
            )

            prob = cp.Problem(obj)
            prob = _apply_coef_stability(
                prob, w, constraint_type=constraint_type,
                coef_cap=coef_cap, stability_lambda=stability_lambda, directional_pos_cap=directional_pos_cap, directional_neg_cap=directional_neg_cap, lag_decay_rho=lag_decay_rho, volatility_eta=volatility_eta,
                feature_names=feat_cols, volatility_ratio=volatility_ratio
            )
            _solve_cvxpy_adaptive(
                prob, loss_name=loss, constraint_type=constraint_type,
                solver_backend=solver_backend, scs_max_iters=6000
            )

            w_prev = np.array(w.value, dtype=float)
            b_val = float(b.value)

        elif loss == "huber":

            delta = float(delta)
            X = cp.Constant(X_np)
            y = cp.Constant(y_np)
            n, d = X_np.shape

            w = cp.Variable(d)
            b = cp.Variable()
            residual = y - (X @ w + b)

            loss_expr = (
                cp.sum(cp.huber(residual, delta))
            ) / len(y_np)

            obj = cp.Minimize(
                loss_expr
                + 0.5 * lambda_reg * cp.sum_squares(w)
            )

            prob = cp.Problem(obj)
            prob = _apply_coef_stability(
                prob, w, constraint_type=constraint_type,
                coef_cap=coef_cap, stability_lambda=stability_lambda, directional_pos_cap=directional_pos_cap, directional_neg_cap=directional_neg_cap, lag_decay_rho=lag_decay_rho, volatility_eta=volatility_eta,
                feature_names=feat_cols, volatility_ratio=volatility_ratio
            )
            _solve_cvxpy_adaptive(
                prob, loss_name=loss, constraint_type=constraint_type,
                solver_backend=solver_backend, scs_max_iters=6000
            )

            w_prev = np.array(w.value, dtype=float)
            b_val = float(b.value)

        elif loss == "huber_e_insensitive":

            delta = float(delta)
            X = cp.Constant(X_np)
            y = cp.Constant(y_np)
            n, d = X_np.shape

            w = cp.Variable(d)
            b = cp.Variable()
            residual = y - (X @ w + b)

            z = cp.pos(cp.abs(residual) - epsilon)

            loss_expr = (
                cp.sum(cp.huber(z, delta))
            ) / len(y_np)

            obj = cp.Minimize(
                loss_expr
                + 0.5 * lambda_reg * cp.sum_squares(w)
            )

            prob = cp.Problem(obj)
            prob = _apply_coef_stability(
                prob, w, constraint_type=constraint_type,
                coef_cap=coef_cap, stability_lambda=stability_lambda, directional_pos_cap=directional_pos_cap, directional_neg_cap=directional_neg_cap, lag_decay_rho=lag_decay_rho, volatility_eta=volatility_eta,
                feature_names=feat_cols, volatility_ratio=volatility_ratio
            )
            _solve_cvxpy_adaptive(
                prob, loss_name=loss, constraint_type=constraint_type,
                solver_backend=solver_backend, scs_max_iters=6000
            )

            w_prev = np.array(w.value, dtype=float)
            b_val = float(b.value)

        
        elif loss == "m_quantile":

            tau = float(tau)
            delta = float(delta)

            X = cp.Constant(X_np)
            y = cp.Constant(y_np)
            n, d = X_np.shape

            w = cp.Variable(d)
            b = cp.Variable()
        
            residual = y - (X @ w + b)
        
            # Underprediction
            residual_pos = cp.pos(residual)
        
            # Overprediction
            residual_neg = cp.pos(-residual)
        
            loss_expr = (
                2.0 * tau
                * cp.sum(
                    cp.huber(residual_pos, delta)
                )
                +
                2.0 * (1.0 - tau)
                * cp.sum(
                    cp.huber(residual_neg, delta)
                )
            ) / len(y_np)
        
            obj = cp.Minimize(
                loss_expr
                + 0.5
                * lambda_reg
                * cp.sum_squares(w)
            )
        
            prob = cp.Problem(obj)
        
            prob = _apply_coef_stability(
                prob, w, constraint_type=constraint_type,
                coef_cap=coef_cap, stability_lambda=stability_lambda, directional_pos_cap=directional_pos_cap, directional_neg_cap=directional_neg_cap, lag_decay_rho=lag_decay_rho, volatility_eta=volatility_eta,
                feature_names=feat_cols, volatility_ratio=volatility_ratio
            )
            _solve_cvxpy_adaptive(
                prob, loss_name=loss, constraint_type=constraint_type,
                solver_backend=solver_backend, scs_max_iters=6000
            )
        
            w_prev = np.array(
                w.value,
                dtype=float
            )
        
            b_val = float(b.value)
        
        elif loss == "elastic_net_svr":

            X = cp.Constant(X_np)
            y = cp.Constant(y_np)
            n, d = X_np.shape

            w = cp.Variable(d)
            b = cp.Variable()

            residual = y - (X @ w + b)

            loss_expr = (
                cp.sum(
                    cp.pos(cp.abs(residual) - epsilon)
                )
            ) / len(y_np)

            obj = cp.Minimize(
                loss_expr
                + lambda_l1 * cp.norm1(w)
                + 0.5 * lambda_l2 * cp.sum_squares(w)
            )

            prob = cp.Problem(obj)
            prob = _apply_coef_stability(
                prob, w, constraint_type=constraint_type,
                coef_cap=coef_cap, stability_lambda=stability_lambda, directional_pos_cap=directional_pos_cap, directional_neg_cap=directional_neg_cap, lag_decay_rho=lag_decay_rho, volatility_eta=volatility_eta,
                feature_names=feat_cols, volatility_ratio=volatility_ratio
            )
            _solve_cvxpy_adaptive(
                prob, loss_name=loss, constraint_type=constraint_type,
                solver_backend=solver_backend, scs_max_iters=6000
            )

            w_prev = np.array(w.value, dtype=float)
            b_val = float(b.value)

        elif loss == "owa_svr":

            X = cp.Constant(X_np)
            y = cp.Constant(y_np)
            n, d = X_np.shape

            w = cp.Variable(d)
            b = cp.Variable()

            residual = y - (X @ w + b)

            observation_loss = cp.pos(
                cp.abs(residual) - epsilon
            )

            ranks = np.arange(
                n,
                0,
                -1,
                dtype=float
            )

            owa_weights = ranks ** float(owa_power)
            owa_weights = (
                owa_weights / owa_weights.sum()
            )

            next_weights = np.concatenate(
                [
                    owa_weights[1:],
                    np.array([0.0])
                ]
            )

            differences = (
                owa_weights - next_weights
            )

            owa_terms = []

            for k_owa in range(1, n + 1):

                coefficient = float(
                    differences[k_owa - 1]
                )

                if coefficient <= 1e-12:
                    continue

                if k_owa == n:
                    largest_k_sum = cp.sum(
                        observation_loss
                    )
                else:
                    largest_k_sum = cp.sum_largest(
                        observation_loss,
                        k_owa
                    )

                owa_terms.append(
                    coefficient * largest_k_sum
                )

            loss_expr = cp.sum(
                cp.hstack(owa_terms)
            )

            obj = cp.Minimize(
                loss_expr
                + 0.5 * lambda_reg * cp.sum_squares(w)
            )

            prob = cp.Problem(obj)
            prob = _apply_coef_stability(
                prob, w, constraint_type=constraint_type,
                coef_cap=coef_cap, stability_lambda=stability_lambda, directional_pos_cap=directional_pos_cap, directional_neg_cap=directional_neg_cap, lag_decay_rho=lag_decay_rho, volatility_eta=volatility_eta,
                feature_names=feat_cols, volatility_ratio=volatility_ratio
            )
            _solve_cvxpy_adaptive(
                prob, loss_name=loss, constraint_type=constraint_type,
                solver_backend=solver_backend, scs_max_iters=8000
            )

            w_prev = np.array(w.value, dtype=float)
            b_val = float(b.value)

        elif loss in ("relative_epsilon", "asymmetric_relative_epsilon"):
            # RELATIVE epsilon loss: mean(max(|(y - yhat) / denom| - epsilon, 0)).
            # Targets/forecasts are standardized above; convert the residual to
            # relative ORIGINAL-scale error without changing the intercept or X.
            # denom is computed ONLY from this anchor's training targets.
            # For almost-zero sales, relative_floor_ratio controls the denominator floor.
            # Recover raw training targets by matching historical dates.




            if not df.index.is_unique or not data_model.index.is_unique:
                raise ValueError("Monthly dates must be unique.")
            raw_targets = df.loc[data_model.index, "sales"].to_numpy(dtype=float)
            if len(raw_targets) != len(y_np):
                raise ValueError("Sales targets are misaligned for relative loss.")
            if not np.allclose(raw_targets, y_np * std_sales + mean_sales,
                               rtol=1e-8, atol=1e-6):
                raise ValueError("Raw and normalized sales disagree for relative loss.")
            if not np.isfinite(raw_targets).all():
                raise ValueError("Training sales contain NaN or infinity.")
            denom_floor = max(float(relative_floor_ratio) *
                              float(np.median(np.abs(raw_targets))), 1e-8)
            denom = np.maximum(np.abs(raw_targets), denom_floor)
            sample_relative_scale = float(std_sales) / denom

            w = cp.Variable(d)
            b = cp.Variable()
            residual_normalized = y_np - (X_np @ w + b)
            relative_error = cp.multiply(sample_relative_scale, residual_normalized)

            if loss == "relative_epsilon":
                # epsilon is a FRACTION: 0.05 means a 5% relative tolerance.
                loss_expr = cp.sum(cp.pos(cp.abs(relative_error) - float(epsilon))) / n
            else:
                # r = actual - prediction; positive r -> under-forecast penalty.
                # alpha_asym > 0.5 favors avoiding under-forecasting;
                # alpha_asym < 0.5 penalizes OVER-forecasting more strongly.
                alpha = float(alpha_asym)
                if not (0.0 < alpha < 1.0):
                    raise ValueError("alpha_asym must be in (0, 1).")
                loss_expr = (
                    alpha * cp.sum(cp.pos(relative_error - float(epsilon)))
                    + (1.0 - alpha) * cp.sum(cp.pos(-relative_error - float(epsilon)))
                ) / n
                # With alpha = 0.5, this is half the symmetric relative epsilon
                # loss. Doubling yields comparable loss-vs-regularization scaling.
                loss_expr = 2.0 * loss_expr

            objective = cp.Minimize(
                loss_expr + 0.5 * float(lambda_reg) * cp.sum_squares(w)
            )
            problem = _apply_coef_stability(
                cp.Problem(objective), w, constraint_type=constraint_type,
                coef_cap=coef_cap, stability_lambda=stability_lambda, directional_pos_cap=directional_pos_cap, directional_neg_cap=directional_neg_cap, lag_decay_rho=lag_decay_rho, volatility_eta=volatility_eta,
                feature_names=feat_cols, volatility_ratio=volatility_ratio
            )
            _solve_cvxpy_adaptive(
                problem, loss_name=loss, constraint_type=constraint_type,
                solver_backend=solver_backend, scs_max_iters=8000, scs_eps=1e-5
            )
            if problem.status not in ("optimal", "optimal_inaccurate") or w.value is None or b.value is None:
                raise RuntimeError(f"{loss} failed with status {problem.status}.")
            w_prev = np.asarray(w.value, dtype=float).reshape(-1)
            b_val = float(b.value)

        elif loss == "asymmetric_epsilon_insensitive":

            alpha_asym = float(alpha_asym)
            epsilon = float(epsilon)

            X = cp.Constant(X_np)
            y = cp.Constant(y_np)
            n, d = X_np.shape

            w = cp.Variable(d)
            b = cp.Variable()
            residual = y - (X @ w + b)

            loss_expr = (
                cp.sum(
                    alpha_asym
                    * cp.maximum(residual - epsilon, 0)
                )
                + cp.sum(
                    (1 - alpha_asym)
                    * cp.maximum(-residual - epsilon, 0)
                )
            ) / len(y_np)

            obj = cp.Minimize(
                loss_expr
                + 0.5 * lambda_reg * cp.sum_squares(w)
            )

            # No extra lower bound on fitted values. Coefficient caps still apply.


            prob = cp.Problem(obj)
            prob = _apply_coef_stability(
                prob, w, constraint_type=constraint_type,
                coef_cap=coef_cap, stability_lambda=stability_lambda, directional_pos_cap=directional_pos_cap, directional_neg_cap=directional_neg_cap, lag_decay_rho=lag_decay_rho, volatility_eta=volatility_eta,
                feature_names=feat_cols, volatility_ratio=volatility_ratio
            )
            _solve_cvxpy_adaptive(
                prob, loss_name=loss, constraint_type=constraint_type,
                solver_backend=solver_backend, scs_max_iters=6000
            )

            w_prev = np.array(w.value, dtype=float)
            b_val = float(b.value)

        elif loss == "damped_trend_asymmetric_epsilon":
            # Trend fitted at EACH training target's historical origin (u-h).
            # EWM slope may be negative: BOTH rise and fall are damped.
            # Note: this SOFT constraint does not force final forecasts to follow
            # the reference; it regularizes fitted training predictions.
            if not (0.0 < float(alpha_asym) < 1.0):
                raise ValueError("alpha_asym must be between 0 and 1")
            if not (0.0 < float(damped_phi) < 1.0) or float(damped_trend_weight) < 0.0:
                raise ValueError("invalid damped_phi or damped_trend_weight")
            baseline = damped_trend_reference_norm(
                df["sales_norm"], data_model.index, h,
                phi=damped_phi, ewm_alpha=0.35
            )
            valid = np.isfinite(baseline)
            if np.count_nonzero(valid) < max(6, X_np.shape[1] + 2):
                raise ValueError("Not enough past-only damped-trend reference samples")
            X_train = X_np[valid]
            y_train = y_np[valid]
            baseline_train = baseline[valid]
            n_train = len(y_train)
            w = cp.Variable(d)
            b = cp.Variable()
            fitted = X_train @ w + b
            r = y_train - fitted
            asym_loss = cp.sum(
                float(alpha_asym) * cp.pos(r - float(epsilon))
                + (1.0 - float(alpha_asym)) * cp.pos(-r - float(epsilon))
            ) / n_train
            damped_prior = 0.5 * float(damped_trend_weight) * (
                cp.sum_squares(fitted - baseline_train) / n_train
            )
            objective = cp.Minimize(
                asym_loss + damped_prior
                + 0.5 * float(lambda_reg) * cp.sum_squares(w)
            )
            prob = _apply_coef_stability(
                cp.Problem(objective), w, constraint_type=constraint_type,
                coef_cap=coef_cap, stability_lambda=stability_lambda,
                directional_pos_cap=directional_pos_cap,
                directional_neg_cap=directional_neg_cap,
                lag_decay_rho=lag_decay_rho, volatility_eta=volatility_eta,
                feature_names=feat_cols, volatility_ratio=volatility_ratio
            )
            if not prob.is_dcp():
                raise RuntimeError("Damped-trend loss is not DCP")
            _solve_cvxpy_adaptive(
                prob, loss_name=loss, constraint_type=constraint_type,
                solver_backend=solver_backend, scs_max_iters=8000, scs_eps=1e-5
            )
            if prob.status not in ("optimal", "optimal_inaccurate") or w.value is None or b.value is None:
                raise RuntimeError(f"{loss} did not converge: {prob.status}")
            w_prev = np.asarray(w.value, dtype=float).reshape(-1)
            b_val = float(b.value)

        elif loss == "asymmetric_signed_variance_epsilon":
            # Separate positive/negative error group variances around their
            # OWN means; groups fixed from training-only ridge residual signs.
            # Group membership stays fixed during optimization => convex DCP.
            reference_r = ridge_reference_residuals(X_np, y_np, ridge=0.1)
            X = cp.Constant(X_np)
            y = cp.Constant(y_np)
            w = cp.Variable(d)
            b = cp.Variable()
            residual = y - (X @ w + b)
            loss_expr, variance_group_info = asymmetric_signed_variance_loss_cp(
                residual,
                reference_r,
                epsilon=float(epsilon),
                alpha_asym=float(alpha_asym),
                gamma_pos=float(gamma_pos),
                gamma_neg=float(gamma_neg),
                min_group_size=3,
            )
            obj = cp.Minimize(
                loss_expr + 0.5 * float(lambda_reg) * cp.sum_squares(w)
            )
            prob = _apply_coef_stability(
                cp.Problem(obj), w,
                constraint_type=constraint_type,
                coef_cap=coef_cap,
                stability_lambda=stability_lambda, directional_pos_cap=directional_pos_cap, directional_neg_cap=directional_neg_cap, lag_decay_rho=lag_decay_rho, volatility_eta=volatility_eta,
                feature_names=feat_cols, volatility_ratio=volatility_ratio,
            )
            if not prob.is_dcp():
                raise RuntimeError("Signed-variance optimization is not DCP")
            _solve_cvxpy_adaptive(
                prob, loss_name=loss, constraint_type=constraint_type,
                solver_backend=solver_backend, scs_max_iters=8000, scs_eps=1e-5
            )
            if prob.status not in ("optimal", "optimal_inaccurate") or w.value is None or b.value is None:
                raise RuntimeError(f"{loss} failed: {prob.status}")
            w_prev = np.asarray(w.value, dtype=float).reshape(-1)
            b_val = float(b.value)

        elif loss == "recency_weighted_asymmetric_epsilon":
            # Historic target dates ONLY: each rolling-origin training df has
            # already been truncated to start_date. Nothing from the future.
            if not (0.0 < float(alpha_asym) < 1.0):
                raise ValueError("alpha_asym must be in (0, 1)")
            sample_weights = _recency_month_weights(data_model.index, recency_half_life)
            X = cp.Constant(X_np)
            y = cp.Constant(y_np)
            w = cp.Variable(d)
            b = cp.Variable()
            residual = y - (X @ w + b)
            per_sample_loss = (
                float(alpha_asym) * cp.pos(residual - float(epsilon))
                + (1.0 - float(alpha_asym)) * cp.pos(-residual - float(epsilon))
            )
            # Weights sum to one, so this is a weighted MEAN comparable in
            # scale to the baseline asymmetric_epsilon_insensitive loss.
            loss_expr = cp.sum(cp.multiply(sample_weights, per_sample_loss))
            obj = cp.Minimize(loss_expr + 0.5 * float(lambda_reg) * cp.sum_squares(w))
            prob = _apply_coef_stability(
                cp.Problem(obj), w, constraint_type=constraint_type,
                coef_cap=coef_cap, stability_lambda=stability_lambda, directional_pos_cap=directional_pos_cap, directional_neg_cap=directional_neg_cap, lag_decay_rho=lag_decay_rho, volatility_eta=volatility_eta,
                feature_names=feat_cols, volatility_ratio=volatility_ratio
            )
            _solve_cvxpy_adaptive(
                prob, loss_name=loss, constraint_type=constraint_type,
                solver_backend=solver_backend, scs_max_iters=6000, scs_eps=1e-5
            )
            if prob.status not in ("optimal", "optimal_inaccurate") or w.value is None or b.value is None:
                raise RuntimeError(f"{loss} failed: {prob.status}")
            w_prev = np.asarray(w.value, dtype=float).reshape(-1)
            b_val = float(b.value)

        elif loss == "asymmetric_epsilon_huber":
            # Quadratic near the epsilon boundary; linear for large deviations.
            # cp.huber(z, delta) is convex and nondecreasing for z>=0.
            if not (0.0 < float(alpha_asym) < 1.0) or float(delta) <= 0:
                raise ValueError("invalid alpha_asym or Huber delta")
            X = cp.Constant(X_np)
            y = cp.Constant(y_np)
            w = cp.Variable(d)
            b = cp.Variable()
            residual = y - (X @ w + b)
            u_under = cp.pos(residual - float(epsilon))
            u_over = cp.pos(-residual - float(epsilon))
            loss_expr = cp.sum(
                float(alpha_asym) * cp.huber(u_under, float(delta))
                + (1.0 - float(alpha_asym)) * cp.huber(u_over, float(delta))
            ) / n
            obj = cp.Minimize(loss_expr + 0.5 * lambda_reg * cp.sum_squares(w))
            prob = _apply_coef_stability(
                cp.Problem(obj), w, constraint_type=constraint_type,
                coef_cap=coef_cap, stability_lambda=stability_lambda, directional_pos_cap=directional_pos_cap, directional_neg_cap=directional_neg_cap, lag_decay_rho=lag_decay_rho, volatility_eta=volatility_eta,
                feature_names=feat_cols, volatility_ratio=volatility_ratio
            )
            _solve_cvxpy_adaptive(
                prob, loss_name=loss, constraint_type=constraint_type,
                solver_backend=solver_backend, scs_max_iters=6000
            )
            if prob.status not in ("optimal", "optimal_inaccurate") or w.value is None or b.value is None:
                raise RuntimeError(f"{loss} failed: {prob.status}")
            w_prev = np.asarray(w.value, dtype=float).reshape(-1)
            b_val = float(b.value)

        elif loss == "asymmetric_squared_epsilon":
            # Squared asymmetric epsilon-insensitive errors; convex but more
            # sensitive to large errors than the linear asymmetric hinge loss.
            if not (0.0 < float(alpha_asym) < 1.0):
                raise ValueError("alpha_asym must be in (0, 1)")
            X = cp.Constant(X_np)
            y = cp.Constant(y_np)
            w = cp.Variable(d)
            b = cp.Variable()
            residual = y - (X @ w + b)
            loss_expr = cp.sum(
                float(alpha_asym) * cp.square(cp.pos(residual - float(epsilon)))
                + (1.0 - float(alpha_asym)) * cp.square(cp.pos(-residual - float(epsilon)))
            ) / n
            obj = cp.Minimize(loss_expr + 0.5 * lambda_reg * cp.sum_squares(w))
            prob = _apply_coef_stability(
                cp.Problem(obj), w, constraint_type=constraint_type,
                coef_cap=coef_cap, stability_lambda=stability_lambda, directional_pos_cap=directional_pos_cap, directional_neg_cap=directional_neg_cap, lag_decay_rho=lag_decay_rho, volatility_eta=volatility_eta,
                feature_names=feat_cols, volatility_ratio=volatility_ratio
            )
            _solve_cvxpy_adaptive(
                prob, loss_name=loss, constraint_type=constraint_type,
                solver_backend=solver_backend, scs_max_iters=6000
            )
            if prob.status not in ("optimal", "optimal_inaccurate") or w.value is None or b.value is None:
                raise RuntimeError(f"{loss} failed: {prob.status}")
            w_prev = np.asarray(w.value, dtype=float).reshape(-1)
            b_val = float(b.value)

        elif loss == "asymmetric_linear_quadratic_epsilon":
            # r = y - y_hat; under-forecast: r>0, over-forecast: r<0.
            # Four nonnegative Optuna coefficients are normalized to sum to 1
            # to prevent their common scale being confounded with lambda_reg.
            raw_loss_coefs = np.asarray([
                loss_coef_under_linear, loss_coef_over_linear,
                loss_coef_under_quad, loss_coef_over_quad,
            ], dtype=float)
            if not np.all(np.isfinite(raw_loss_coefs)) or np.any(raw_loss_coefs <= 0):
                raise ValueError("All four loss coefficients must be positive and finite.")
            weights = raw_loss_coefs / raw_loss_coefs.sum()
            X = cp.Constant(X_np)
            y = cp.Constant(y_np)
            w = cp.Variable(d)
            b = cp.Variable()
            residual = y - (X @ w + b)
            u_under = cp.pos(residual - float(epsilon))
            u_over = cp.pos(-residual - float(epsilon))
            loss_expr = cp.sum(
                weights[0] * u_under
                + weights[1] * u_over
                + weights[2] * cp.square(u_under)
                + weights[3] * cp.square(u_over)
            ) / n
            obj = cp.Minimize(loss_expr + 0.5 * lambda_reg * cp.sum_squares(w))
            prob = _apply_coef_stability(
                cp.Problem(obj), w, constraint_type=constraint_type,
                coef_cap=coef_cap, stability_lambda=stability_lambda, directional_pos_cap=directional_pos_cap, directional_neg_cap=directional_neg_cap, lag_decay_rho=lag_decay_rho, volatility_eta=volatility_eta,
                feature_names=feat_cols, volatility_ratio=volatility_ratio
            )
            _solve_cvxpy_adaptive(
                prob, loss_name=loss, constraint_type=constraint_type,
                solver_backend=solver_backend, scs_max_iters=6000
            )
            if prob.status not in ("optimal", "optimal_inaccurate") or w.value is None or b.value is None:
                raise RuntimeError(f"{loss} failed: {prob.status}")
            w_prev = np.asarray(w.value, dtype=float).reshape(-1)
            b_val = float(b.value)

        elif loss == "softplus_sym":

            X = cp.Constant(X_np)
            y = cp.Constant(y_np)
            n, d = X_np.shape

            w = cp.Variable(d)
            b = cp.Variable()
            residual = y - (X @ w + b)

            loss_expr = (
                (
                    cp.sum(cp.logistic(residual))
                    + cp.sum(cp.logistic(-residual))
                ) / 2
            ) / len(y_np)

            obj = cp.Minimize(
                loss_expr
                + 0.5 * lambda_reg * cp.sum_squares(w)
            )

            prob = cp.Problem(obj)
            prob = _apply_coef_stability(
                prob, w, constraint_type=constraint_type,
                coef_cap=coef_cap, stability_lambda=stability_lambda, directional_pos_cap=directional_pos_cap, directional_neg_cap=directional_neg_cap, lag_decay_rho=lag_decay_rho, volatility_eta=volatility_eta,
                feature_names=feat_cols, volatility_ratio=volatility_ratio
            )
            if _solver_is_scipy_for_loss(solver_backend, loss, constraint_type):
                _w_scipy, _b_scipy = _scipy_smooth_primal_fit(
                    X_np, y_np, loss_name=loss, lambda_reg=lambda_reg,
                    constraint_type=constraint_type, coef_cap=coef_cap,
                    directional_pos_cap=directional_pos_cap,
                    directional_neg_cap=directional_neg_cap,
                    lag_decay_rho=lag_decay_rho, volatility_eta=volatility_eta,
                    feature_names=feat_cols, volatility_ratio=volatility_ratio,
                    solver_backend=solver_backend,
                )
                w.value = _w_scipy
                b.value = _b_scipy
            else:
                _solve_cvxpy_adaptive(
                    prob, loss_name=loss, constraint_type=constraint_type,
                    solver_backend=solver_backend, scs_max_iters=6000
                )

            w_prev = np.array(w.value, dtype=float)
            b_val = float(b.value)

        elif loss == "asymmetric_log_cosh":
            # Asymmetric smooth loss.
            X = cp.Constant(X_np)
            y = cp.Constant(y_np)
            w = cp.Variable(d)
            b = cp.Variable()
            residual = y - (X @ w + b)
            loss_expr = cp.sum(
                alpha_asym * cp.logistic(cp.pos(residual))
                + (1.0 - alpha_asym) * cp.logistic(cp.pos(-residual))
            ) / (2.0 * len(y_np))
            obj = cp.Minimize(loss_expr + lambda_reg * cp.norm(w, 2))
            prob = cp.Problem(obj)
            prob = _apply_coef_stability(
                prob, w, constraint_type=constraint_type,
                coef_cap=coef_cap, stability_lambda=stability_lambda, directional_pos_cap=directional_pos_cap, directional_neg_cap=directional_neg_cap, lag_decay_rho=lag_decay_rho, volatility_eta=volatility_eta,
                feature_names=feat_cols, volatility_ratio=volatility_ratio
            )
            _solve_cvxpy_adaptive(
                prob, loss_name=loss, constraint_type=constraint_type,
                solver_backend=solver_backend, scs_max_iters=6000
            )
            if prob.status not in ("optimal", "optimal_inaccurate"):
                raise RuntimeError(f"Asymmetric log-cosh failed with status {prob.status}.")
            w_prev = np.array(w.value, dtype=float)
            b_val = float(b.value)

        elif loss == "log_cosh":

            X = cp.Constant(X_np)
            y = cp.Constant(y_np)
            n, d = X_np.shape

            w = cp.Variable(d)
            b = cp.Variable()
            residual = y - (X @ w + b)

            rcol = cp.reshape(
                residual,
                (len(y_np), 1)
            )

            R = cp.hstack([rcol, -rcol])

            loss_expr = (
                cp.sum(
                    cp.log_sum_exp(R, axis=1)
                    - np.log(2)
                )
            ) / len(y_np)

            obj = cp.Minimize(
                loss_expr
                + 0.5 * lambda_reg * cp.sum_squares(w)
            )

            prob = cp.Problem(obj)
            prob = _apply_coef_stability(
                prob, w, constraint_type=constraint_type,
                coef_cap=coef_cap, stability_lambda=stability_lambda, directional_pos_cap=directional_pos_cap, directional_neg_cap=directional_neg_cap, lag_decay_rho=lag_decay_rho, volatility_eta=volatility_eta,
                feature_names=feat_cols, volatility_ratio=volatility_ratio
            )
            if _solver_is_scipy_for_loss(solver_backend, loss, constraint_type):
                _w_scipy, _b_scipy = _scipy_smooth_primal_fit(
                    X_np, y_np, loss_name=loss, lambda_reg=lambda_reg,
                    constraint_type=constraint_type, coef_cap=coef_cap,
                    directional_pos_cap=directional_pos_cap,
                    directional_neg_cap=directional_neg_cap,
                    lag_decay_rho=lag_decay_rho, volatility_eta=volatility_eta,
                    feature_names=feat_cols, volatility_ratio=volatility_ratio,
                    solver_backend=solver_backend,
                )
                w.value = _w_scipy
                b.value = _b_scipy
            else:
                _solve_cvxpy_adaptive(
                    prob, loss_name=loss, constraint_type=constraint_type,
                    solver_backend=solver_backend, scs_max_iters=6000
                )

            w_prev = np.array(w.value, dtype=float)
            b_val = float(b.value)

        else:
            continue

        # Input must represent origin T, not lagged training row T.
        # At future target T+h: lag_h = y_T, lag_(h+j) = y_(T-j).
        latest_lags = make_origin_feature_vector(
            df, value_col="sales_norm", k=max_lag_k,
            include_ewm=include_ewm, include_roll=include_roll,
            ewm_halflives=ewm_halflives, roll_windows=roll_windows,
            min_periods=min_periods,
        )
        if len(latest_lags) != X_np.shape[1]:
            raise ValueError("Training and prediction feature counts differ.")

        if w_prev is None or b_val is None or not np.all(np.isfinite(np.asarray(w_prev, dtype=float))) or not np.isfinite(b_val):
            raise RuntimeError(f"Invalid coefficients for loss={loss}, horizon={h}, mode={constraint_type}.")
        pred_norm = float(
            np.dot(w_prev, latest_lags) + b_val
        )

        pred_denorm = (
            pred_norm * std_sales + mean_sales
        )

        forecast_date = (
            last_date
            + relativedelta(months=h)
            + MonthEnd(0)
        )

        results.append(
            (forecast_date, pred_denorm, h)
        )

    return pd.DataFrame(
        results,
        columns=["monthly", "sales_prediction", "Horizon"]
    )


# Optuna validation objectives.



def optimize_bmrm_with_optuna(
    df,
    start_date,
    *,
    max_forecast_horizon: int = 6,
    max_lag_k: int = 7,
    include_ewm: bool = True,
    include_roll: bool = True,
    ewm_halflives=(2, 3, 4),
    roll_windows=(3, 4, 5, 6),
    min_periods: int = 1,
    epsilon=0.1,
    recency_half_life=24.0,
    damped_phi=0.85,
    damped_trend_weight=0.05,
    gamma_pos=0.05,
    gamma_neg=0.05,
    loss_coef_under_linear=1.0,
    loss_coef_over_linear=1.0,
    loss_coef_under_quad=1.0,
    loss_coef_over_quad=1.0,
    lambda_reg=0.1,
    lambda_l1=0.01,
    lambda_l2=0.1,
    owa_power=1.0,
    max_iter=100,
    bundle_size=10,
    rho=1.0,
    loss="epsilon",
    tau=0.5,
    alpha_asym=0.7,
    delta=1.0,
    n_trials=100,
    constraint_type="none",
    coef_cap=1.5,
    directional_pos_cap=1.0,
    directional_neg_cap=1.0,
    lag_decay_rho=0.25,
    volatility_eta=0.5,

    stability_lambda=0.1,
    optimize_stability=False,
    search_constraint_type=False,
    optimize_features=False,
    allowed_constraint_types=STABILITY_TYPES,
    validation_mode="horizon_only",
    horizon_std_weight=1.0,  # Weight of the standard deviation.
    random_seed=42, relative_floor_ratio=0.05, solver_backend="AUTO",
    validation_origins=4, tuning_metric="MAPE"
):

    df = df.copy()
    df = df[df["monthly"] <= start_date].copy()
    df["monthly"] = pd.to_datetime(df["monthly"])

    if validation_mode not in ("horizon_only", "original_prefix", "original_prefix_mean_std"):
        raise ValueError(
            "Choose horizon_only, original_prefix or original_prefix_mean_std."
        )
    if not np.isfinite(float(horizon_std_weight)) or float(horizon_std_weight) < 0.0:
        raise ValueError("horizon_std_weight must be finite and nonnegative.")
    _validate_stability(constraint_type, coef_cap, stability_lambda,
                        directional_pos_cap, directional_neg_cap, lag_decay_rho, volatility_eta)
    best_params_per_horizon = {}

    for forecast_horizon in range(
        1,
        max_forecast_horizon + 1
    ):

        anchor_offsets = [
            forecast_horizon + i
            for i in range(validation_origins)
        ][::-1]

        def objective(trial):

            # Use a single regularization range per trial.


            wide_lambda_losses = (
                "epsilon_bundle", "log_cosh", "softplus_sym",
                "asymmetric_log_cosh", "asymmetric_epsilon_insensitive",
                "damped_trend_asymmetric_epsilon"
            )
            lambda_reg_min = 0.001 if loss in wide_lambda_losses else 0.01
            # Elastic net uses separate L1 and L2 penalties.

            lambda_reg_trial = (
                float(lambda_reg) if loss == "elastic_net_svr" else
                trial.suggest_float("lambda_reg", lambda_reg_min, 1.0, log=True)
            )

            epsilon_trial = 0.1
            recency_half_life_trial = recency_half_life
            damped_phi_trial = damped_phi
            damped_trend_weight_trial = damped_trend_weight
            gamma_pos_trial = gamma_pos
            gamma_neg_trial = gamma_neg
            loss_coef_under_linear_trial = loss_coef_under_linear
            loss_coef_over_linear_trial = loss_coef_over_linear
            loss_coef_under_quad_trial = loss_coef_under_quad
            loss_coef_over_quad_trial = loss_coef_over_quad
            tau_trial = 0.5
            alpha_asym_trial = 0.5
            rho_trial = 1.0
            delta_trial = 1.0

            lambda_l1_trial = lambda_l1
            lambda_l2_trial = lambda_l2
            owa_power_trial = owa_power

            stability_mode_trial = (
                trial.suggest_categorical("constraint_type", list(allowed_constraint_types))
                if optimize_stability and search_constraint_type else constraint_type
            )
            if optimize_stability and stability_mode_trial in ("sum_cap", "l1_cap", "lag_decay_weighted_l1_cap", "volatility_adaptive_l1_cap"):
                coef_cap_trial = trial.suggest_float("coef_cap", 0.75, 1.5)
            else:
                coef_cap_trial = coef_cap
            # Directional constraints: separate, independently tuned sign caps.
            directional_pos_cap_trial = directional_pos_cap
            directional_neg_cap_trial = directional_neg_cap
            if optimize_stability and stability_mode_trial == "directional_cap":
                directional_pos_cap_trial = trial.suggest_float(
                    "directional_pos_cap", 0.25, 1.50)
                directional_neg_cap_trial = trial.suggest_float(
                    "directional_neg_cap", 0.25, 1.50)
            lag_decay_rho_trial = lag_decay_rho
            volatility_eta_trial = volatility_eta
            if optimize_stability and stability_mode_trial == "lag_decay_weighted_l1_cap":
                lag_decay_rho_trial = trial.suggest_float("lag_decay_rho", 0.0, 0.75)
            if optimize_stability and stability_mode_trial == "volatility_adaptive_l1_cap":
                volatility_eta_trial = trial.suggest_float("volatility_eta", 0.0, 2.0)
            # Kept for API compatibility.
            stability_lambda_trial = stability_lambda
            k_trial = trial.suggest_int("lag_k", 1, max_lag_k) if optimize_features else max_lag_k
            use_ewm_trial = trial.suggest_categorical("include_ewm", [False, True]) if optimize_features else include_ewm
            use_roll_trial = trial.suggest_categorical("include_roll", [False, True]) if optimize_features else include_roll
            mape_all = []

            if loss == "epsilon":

                epsilon_trial = trial.suggest_float(
                    "epsilon",
                    0.005,
                    0.5,
                    log=True
                )

                # Tune rho only for the bundle method.


            elif loss == "relative_epsilon":
                epsilon_trial = trial.suggest_float(
                    "epsilon", 0.005, 0.15, log=True
                )

            elif loss == "asymmetric_relative_epsilon":
                epsilon_trial = trial.suggest_float(
                    "epsilon", 0.005, 0.15, log=True
                )
                # >0.5 penalizes under-prediction; <0.5 penalizes over-prediction.
                alpha_asym_trial = trial.suggest_float(
                    "alpha_asym", 0.4, 0.6
                )

            elif loss == "epsilon_bundle":

                epsilon_trial = trial.suggest_float(
                    "epsilon",
                    0.005,
                    0.50,
                    log=True
                )

                rho_trial = trial.suggest_float(
                    "rho",
                    0.001,
                    1.0,
                    log=True
                )


            elif loss == "pinball":

                tau_trial = trial.suggest_float(
                    "tau",
                    0.25,
                    0.75,
                    log=True
                )

            elif loss == "asymmetric":

                alpha_asym_trial = trial.suggest_float(
                    "alpha_asym",
                    0.4,
                    0.6,
                    log=True
                )

            elif loss == "huber":

                delta_trial = trial.suggest_float(
                    "delta",
                    0.05,
                    2.0,
                    log=True
                )

            elif loss == "huber_e_insensitive":

                delta_trial = trial.suggest_float(
                    "delta",
                    0.05,
                    2.0,
                    log=True
                )

                epsilon_trial = trial.suggest_float(
                    "epsilon",
                    0.005,
                    0.5,
                    log=True
                )

            elif loss == "m_quantile":

                tau_trial = trial.suggest_float(
                    "tau",
                    0.25,
                    0.75
                )

                delta_trial = trial.suggest_float(
                    "delta",
                    0.05,
                    2.0,
                    log=True
                )

            elif loss == "elastic_net_svr":

                epsilon_trial = trial.suggest_float(
                    "epsilon",
                    0.005,
                    0.5,
                    log=True
                )

                lambda_l1_trial = trial.suggest_float(
                    "lambda_l1",
                    0.0001,
                    0.1,
                    log=True
                )

                lambda_l2_trial = trial.suggest_float(
                    "lambda_l2",
                    0.001,
                    1.0,
                    log=True
                )

            elif loss == "owa_svr":

                epsilon_trial = trial.suggest_float(
                    "epsilon",
                    0.005,
                    0.5,
                    log=True
                )

                owa_power_trial = trial.suggest_float(
                    "owa_power",
                    0.05,
                    3.0,
                    log=True
                )



            elif loss == "asymmetric_log_cosh":


                alpha_asym_trial = trial.suggest_float(
                    "alpha_asym",
                    0.4,
                    0.6,
                    log=True
                )

            elif loss == "asymmetric_epsilon_insensitive":


                alpha_asym_trial = trial.suggest_float(
                    "alpha_asym",
                    0.4,
                    0.6,
                    log=True
                )

                epsilon_trial = trial.suggest_float(
                    "epsilon",
                    0.005,
                    0.5,
                    log=True
                )

            elif loss == "damped_trend_asymmetric_epsilon":
                epsilon_trial = trial.suggest_float("epsilon", 0.005, 0.5, log=True)
                alpha_asym_trial = trial.suggest_float("alpha_asym", 0.4, 0.6)
                damped_phi_trial = trial.suggest_float("damped_phi", 0.55, 0.98)
                damped_trend_weight_trial = trial.suggest_float(
                    "damped_trend_weight", 0.001, 0.5, log=True
                )

            elif loss == "asymmetric_signed_variance_epsilon":
                # Fixed-reference sign-group variances, separately weighted.
                epsilon_trial = trial.suggest_float("epsilon", 0.005, 0.5, log=True)
                alpha_asym_trial = trial.suggest_float("alpha_asym", 0.4, 0.6)
                gamma_pos_trial = trial.suggest_float("gamma_pos", 0.001, 0.3, log=True)
                gamma_neg_trial = trial.suggest_float("gamma_neg", 0.001, 0.3, log=True)

            elif loss == "recency_weighted_asymmetric_epsilon":
                epsilon_trial = trial.suggest_float("epsilon", 0.005, 0.5, log=True)
                alpha_asym_trial = trial.suggest_float("alpha_asym", 0.4, 0.6)
                # Search half-lives from 6 to 72 months.
                recency_half_life_trial = trial.suggest_float("recency_half_life", 6.0, 72.0, log=True)

            elif loss == "asymmetric_epsilon_huber":
                epsilon_trial = trial.suggest_float("epsilon", 0.005, 0.5, log=True)
                alpha_asym_trial = trial.suggest_float("alpha_asym", 0.4, 0.6)
                delta_trial = trial.suggest_float("delta", 0.05, 2.0, log=True)

            elif loss == "asymmetric_squared_epsilon":
                epsilon_trial = trial.suggest_float("epsilon", 0.005, 0.5, log=True)
                alpha_asym_trial = trial.suggest_float("alpha_asym", 0.4, 0.6)

            elif loss == "asymmetric_linear_quadratic_epsilon":
                epsilon_trial = trial.suggest_float("epsilon", 0.005, 0.5, log=True)
                loss_coef_under_linear_trial = trial.suggest_float("loss_coef_under_linear", 0.05, 2.0, log=True)
                loss_coef_over_linear_trial = trial.suggest_float("loss_coef_over_linear", 0.05, 2.0, log=True)
                loss_coef_under_quad_trial = trial.suggest_float("loss_coef_under_quad", 0.05, 2.0, log=True)
                loss_coef_over_quad_trial = trial.suggest_float("loss_coef_over_quad", 0.05, 2.0, log=True)

            for offset in anchor_offsets:

                anchor_date = (
                    df["monthly"].max()
                    - pd.DateOffset(months=offset)
                    + MonthEnd(0)
                )

                train_df = df[
                    df["monthly"] <= anchor_date
                ].copy()

                try:
                    forecast_df = true_bundle_bmrm_forecast(
                        train_df,
                        start_date=anchor_date,
                        forecast_horizon=forecast_horizon,
                    only_horizon=(forecast_horizon if validation_mode == "horizon_only" else None),
                    solver_backend=solver_backend,
                        max_lag_k=k_trial,
                        include_ewm=use_ewm_trial,
                        include_roll=use_roll_trial,
                        ewm_halflives=ewm_halflives,
                        roll_windows=roll_windows,
                        min_periods=min_periods,
                        epsilon=epsilon_trial,
                        recency_half_life=recency_half_life_trial,
                        damped_phi=damped_phi_trial,
                        damped_trend_weight=damped_trend_weight_trial,
                        gamma_pos=gamma_pos_trial,
                        gamma_neg=gamma_neg_trial,
                        loss_coef_under_linear=loss_coef_under_linear_trial,
                        loss_coef_over_linear=loss_coef_over_linear_trial,
                        loss_coef_under_quad=loss_coef_under_quad_trial,
                        loss_coef_over_quad=loss_coef_over_quad_trial,
                        rho=rho_trial,
                        lambda_reg=lambda_reg_trial,
                        lambda_l1=lambda_l1_trial,
                        lambda_l2=lambda_l2_trial,
                        owa_power=owa_power_trial,
                        tau=tau_trial,
                        alpha_asym=alpha_asym_trial,
                        loss=loss,
                        delta=delta_trial,
                        relative_floor_ratio=relative_floor_ratio,
                        constraint_type=stability_mode_trial,
                        coef_cap=coef_cap_trial,
                        directional_pos_cap=directional_pos_cap_trial,
                        directional_neg_cap=directional_neg_cap_trial,
                        lag_decay_rho=lag_decay_rho_trial,
                        volatility_eta=volatility_eta_trial,
                        stability_lambda=stability_lambda_trial,
                        # Use the same bundle settings for validation and final training.
                        max_iter=max_iter,
                        bundle_size=bundle_size
                    )

                except (RuntimeError, ValueError, ArithmeticError) as exc:
                    trial.set_user_attr("fit_error", str(exc))
                    return float("inf")

                scored = forecast_df.set_index("monthly").sort_index()
                steps = [forecast_horizon] if validation_mode == "horizon_only" else range(1, forecast_horizon + 1)
                dates = pd.DatetimeIndex([anchor_date + MonthEnd(step) for step in steps])
                actuals = df.set_index("monthly")["sales"].reindex(dates).to_numpy(float)
                forecasts = scored["sales_prediction"].reindex(dates).to_numpy(float)
                errors = np.abs(actuals - forecasts)
                if tuning_metric == "MAPE":
                    if (actuals == 0).any():
                        raise ValueError("Inner validation includes zero targets. Set TUNING_METRIC to MAE.")
                    errors = errors / np.abs(actuals)
                elif tuning_metric != "MAE":
                    raise ValueError("TUNING_METRIC must be MAPE or MAE.")
                if not np.isfinite(errors).all():
                    return float("inf")
                score = errors.mean()
                if validation_mode == "original_prefix_mean_std":
                    score += horizon_std_weight * errors.std()
                mape_all.append(float(score))

            return float(np.mean(mape_all))

        if n_trials <= 0:
            best_params_per_horizon[forecast_horizon] = {}
            continue
        study = optuna.create_study(
            direction="minimize", sampler=optuna.samplers.TPESampler(seed=random_seed+forecast_horizon)
        )

        study.optimize(
            objective,
            n_trials=n_trials
        )

        if not np.isfinite(study.best_value):
            raise ValueError(f"No valid Optuna trials at T+{forecast_horizon}. "
                             "Check validation history, solver and lag settings. "
                             f"Last error: {study.trials[-1].user_attrs.get('fit_error', 'invalid prediction')}")
        best_params_per_horizon[
            forecast_horizon
        ] = study.best_params

    return best_params_per_horizon


def forecast_all_horizons(
    df,
    start_date,
    *,
    max_forecast_horizon: int = 6,
    max_lag_k: int = 7,
    include_ewm: bool = True,
    include_roll: bool = True,
    ewm_halflives=(2, 3, 4),
    roll_windows=(3, 4, 5, 6),
    min_periods: int = 1,
    epsilon=0.1,
    recency_half_life=24.0,
    damped_phi=0.85,
    damped_trend_weight=0.05,
    gamma_pos=0.05,
    gamma_neg=0.05,
    loss_coef_under_linear=1.0,
    loss_coef_over_linear=1.0,
    loss_coef_under_quad=1.0,
    loss_coef_over_quad=1.0,
    lambda_reg=0.1,
    lambda_l1=0.01,
    lambda_l2=0.1,
    owa_power=1.0,
    max_iter=10,
    bundle_size=10,
    rho=0.1,
    loss="epsilon",
    tau=0.5,
    alpha_asym=0.7,
    delta=1.0,
    n_trials=100,
    constraint_type="none", coef_cap=1.5, stability_lambda=0.1,
    directional_pos_cap=1.0,
    directional_neg_cap=1.0,
    lag_decay_rho=0.25,
    volatility_eta=0.5,
    optimize_stability=False, search_constraint_type=False, optimize_features=False,
    validation_mode="horizon_only", horizon_std_weight=1.0, random_seed=42, relative_floor_ratio=0.05,
    solver_backend="AUTO", optuna_trace_dir=None, validation_origins=4, tuning_metric="MAPE"
):

    all_forecasts = []
    effective_params_per_horizon = {}

    best_params_per_horizon = optimize_bmrm_with_optuna(
        df=df,
        start_date=start_date,
        loss=loss,
        max_forecast_horizon=max_forecast_horizon,
        max_lag_k=max_lag_k,
        include_ewm=include_ewm,
        include_roll=include_roll,
        ewm_halflives=ewm_halflives,
        roll_windows=roll_windows,
        min_periods=min_periods,
        epsilon=epsilon,
        recency_half_life=recency_half_life,
        damped_phi=damped_phi,
        damped_trend_weight=damped_trend_weight,
        gamma_pos=gamma_pos,
        gamma_neg=gamma_neg,
            loss_coef_under_linear=loss_coef_under_linear,
            loss_coef_over_linear=loss_coef_over_linear,
            loss_coef_under_quad=loss_coef_under_quad,
            loss_coef_over_quad=loss_coef_over_quad,
        lambda_reg=lambda_reg,
        lambda_l1=lambda_l1,
        lambda_l2=lambda_l2,
        owa_power=owa_power,
        max_iter=max_iter,
        bundle_size=bundle_size,
        rho=rho,
        tau=tau,
        alpha_asym=alpha_asym,
        delta=delta,
        relative_floor_ratio=relative_floor_ratio,
        n_trials=n_trials,
        constraint_type=constraint_type, coef_cap=coef_cap,
        directional_pos_cap=directional_pos_cap,
        directional_neg_cap=directional_neg_cap,
        lag_decay_rho=lag_decay_rho,
        volatility_eta=volatility_eta,
        stability_lambda=stability_lambda,
        optimize_stability=optimize_stability,
        optimize_features=optimize_features,
        search_constraint_type=search_constraint_type,
        validation_mode=validation_mode, horizon_std_weight=horizon_std_weight, random_seed=random_seed,
        solver_backend=solver_backend, validation_origins=validation_origins, tuning_metric=tuning_metric
    )

    for h in range(
        1,
        max_forecast_horizon + 1
    ):

        params = best_params_per_horizon.get(
            h,
            {}
        )

        epsilon_h = params.get("epsilon", epsilon)
        recency_half_life_h = params.get("recency_half_life", recency_half_life)
        damped_phi_h = params.get("damped_phi", damped_phi)
        damped_trend_weight_h = params.get("damped_trend_weight", damped_trend_weight)
        gamma_pos_h = params.get("gamma_pos", gamma_pos)
        gamma_neg_h = params.get("gamma_neg", gamma_neg)
        loss_coef_under_linear_h = params.get("loss_coef_under_linear", loss_coef_under_linear)
        loss_coef_over_linear_h = params.get("loss_coef_over_linear", loss_coef_over_linear)
        loss_coef_under_quad_h = params.get("loss_coef_under_quad", loss_coef_under_quad)
        loss_coef_over_quad_h = params.get("loss_coef_over_quad", loss_coef_over_quad)
        tau_h = params.get("tau", tau)
        alpha_asym_h = params.get(
            "alpha_asym",
            alpha_asym
        )
        lambda_reg_h = params.get(
            "lambda_reg",
            lambda_reg
        )
        rho_h = params.get("rho", rho)
        delta_h = params.get("delta", delta)
        lambda_l1_h = params.get(
            "lambda_l1",
            lambda_l1
        )
        lambda_l2_h = params.get(
            "lambda_l2",
            lambda_l2
        )
        owa_power_h = params.get(
            "owa_power",
            owa_power
        )

        lag_h = int(params.get("lag_k", max_lag_k))
        ewm_h = params.get("include_ewm", include_ewm)
        roll_h = params.get("include_roll", include_roll)
        mode_h = params.get("constraint_type", constraint_type)
        cap_h = params.get("coef_cap", coef_cap)
        directional_pos_cap_h = params.get("directional_pos_cap", directional_pos_cap)
        directional_neg_cap_h = params.get("directional_neg_cap", directional_neg_cap)
        lag_decay_rho_h = params.get("lag_decay_rho", lag_decay_rho)
        volatility_eta_h = params.get("volatility_eta", volatility_eta)
        stab_l2_h = params.get("stability_lambda", stability_lambda)

        # Combine tuned values and defaults for the final fit.

        effective_params_per_horizon[str(h)] = dict(
            epsilon=epsilon_h, recency_half_life=recency_half_life_h,
            damped_phi=damped_phi_h, damped_trend_weight=damped_trend_weight_h,
            gamma_pos=gamma_pos_h, gamma_neg=gamma_neg_h,
            tau=tau_h, alpha_asym=alpha_asym_h,
            loss_coef_under_linear=loss_coef_under_linear_h, loss_coef_over_linear=loss_coef_over_linear_h, loss_coef_under_quad=loss_coef_under_quad_h, loss_coef_over_quad=loss_coef_over_quad_h,
            lambda_reg=lambda_reg_h, rho=rho_h, delta=delta_h,
            lambda_l1=lambda_l1_h, lambda_l2=lambda_l2_h,
            owa_power=owa_power_h, lag_k=lag_h, include_ewm=ewm_h,
            include_roll=roll_h, constraint_type=mode_h, coef_cap=cap_h,
            directional_pos_cap=directional_pos_cap_h,
            directional_neg_cap=directional_neg_cap_h,
            lag_decay_rho=lag_decay_rho_h, volatility_eta=volatility_eta_h,
            stability_lambda=stab_l2_h,
            max_iter=max_iter, bundle_size=bundle_size,
            ewm_halflives=ewm_halflives, roll_windows=roll_windows,
            min_periods=min_periods, relative_floor_ratio=relative_floor_ratio,
            loss=loss, validation_mode=validation_mode, horizon_std_weight=horizon_std_weight, random_seed=random_seed,
            solver_backend=solver_backend
        )

        # Record raw and normalized weights.
        if loss == "asymmetric_linear_quadratic_epsilon":
            raw_weights = np.asarray([
                loss_coef_under_linear_h, loss_coef_over_linear_h,
                loss_coef_under_quad_h, loss_coef_over_quad_h,
            ], dtype=float)
            normalized_weights = raw_weights / raw_weights.sum()
            effective_params_per_horizon[str(h)].update({
                "normalized_" + name: float(weight)
                for name, weight in zip(
                    ("loss_coef_under_linear", "loss_coef_over_linear",
                     "loss_coef_under_quad", "loss_coef_over_quad"),
                    normalized_weights
                )
            })

        forecast_df = true_bundle_bmrm_forecast(
            df=df,
            start_date=start_date,
            forecast_horizon=max_forecast_horizon,
            only_horizon=h,
            max_lag_k=lag_h,
            include_ewm=ewm_h,
            include_roll=roll_h,
            ewm_halflives=ewm_halflives,
            roll_windows=roll_windows,
            min_periods=min_periods,
            epsilon=epsilon_h,
            recency_half_life=recency_half_life_h,
            damped_phi=damped_phi_h,
            damped_trend_weight=damped_trend_weight_h,
            gamma_pos=gamma_pos_h,
            gamma_neg=gamma_neg_h,
            loss_coef_under_linear=loss_coef_under_linear_h,
            loss_coef_over_linear=loss_coef_over_linear_h,
            loss_coef_under_quad=loss_coef_under_quad_h,
            loss_coef_over_quad=loss_coef_over_quad_h,
            rho=rho_h,
            lambda_reg=lambda_reg_h,
            lambda_l1=lambda_l1_h,
            lambda_l2=lambda_l2_h,
            owa_power=owa_power_h,
            tau=tau_h,
            alpha_asym=alpha_asym_h,
            loss=loss,
            delta=delta_h,
            relative_floor_ratio=relative_floor_ratio,
            constraint_type=mode_h, coef_cap=cap_h,
            directional_pos_cap=directional_pos_cap_h,
            directional_neg_cap=directional_neg_cap_h,
            lag_decay_rho=lag_decay_rho_h, volatility_eta=volatility_eta_h,
            stability_lambda=stab_l2_h,
            max_iter=max_iter, bundle_size=bundle_size,
            solver_backend=solver_backend
        )

        # Collect predictions without logging individual iterations.

        all_forecasts.append(
            forecast_df[
                forecast_df["Horizon"] == h
            ]
        )

    result = pd.concat(
        all_forecasts,
        ignore_index=True
    )
    # Record selected parameters after successful prediction.
    if optuna_trace_dir is not None:
        trace_file = Path(optuna_trace_dir) / f"origin_{pd.Timestamp(start_date):%Y-%m-%d}.json"
        trace_payload = {
            "origin": str(pd.Timestamp(start_date).date()),
            "loss": loss, "constraint_type": constraint_type,
            "n_trials_per_horizon": n_trials,
            "optuna_best_params_by_horizon": _checkpoint_jsonable(best_params_per_horizon),
            "effective_params_by_horizon": _checkpoint_jsonable(effective_params_per_horizon),
        }
        _atomic_write_text(trace_file, json.dumps(trace_payload, ensure_ascii=False, indent=2))
    return result


def _checkpoint_jsonable(obj):
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    if isinstance(obj, (tuple, list)):
        return [_checkpoint_jsonable(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _checkpoint_jsonable(v) for k, v in sorted(obj.items())}
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    raise TypeError(f"Unsupported checkpoint object type {type(obj)}.")

def _atomic_write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def score_table(detail, groups):
    rows = []
    for key, block in detail.groupby(groups, sort=False):
        if not isinstance(key, tuple):
            key = (key,)
        err = block.error.to_numpy()
        denom = block.actual.abs().sum()
        rows.append(dict(zip(groups, key)) | {
            "n": len(err), "RMSE": np.sqrt(np.mean(err**2)), "MAE": np.abs(err).mean(),
            "WAPE_pct": 100*np.abs(err).sum()/denom if denom else np.nan,
            "MAPE_pct": block.APE_pct.mean(), "MAPE_n": int(block.APE_pct.count()),
            "Bias_pct": 100*err.sum()/denom if denom else np.nan,
        })
    return pd.DataFrame(rows)

def evaluate(raw, frame):
    detail = raw.merge(frame.rename(columns={"monthly":"target_date", "sales":"actual"}),
                       on="target_date", how="left", validate="many_to_one")
    if detail.actual.isna().any() or detail.duplicated(["model","origin","horizon"]).any():
        raise ValueError("Missing or duplicate records when matching predictions to observations.")
    detail["error"] = detail.prediction - detail.actual
    detail["APE_pct"] = 100 * detail.error.abs() / detail.actual.abs().replace(0, np.nan)
    return detail, score_table(detail, ["model"]), score_table(detail, ["model","forecast_no","origin"]), score_table(detail, ["model","horizon"])
