import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.linalg import cholesky, solve_triangular
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

# Set random seed for reproducibility
np.random.seed(42)

# =========================
# Model Parameters
# =========================
initial_degradation = 0.0         # Initial degradation level (X0)
initial_drift_rate = 0.5          # Initial drift rate (kappa)
true_drift_diffusion = 0.1        # True diffusion coefficient for adaptive drift (k_true)
true_process_noise_std = 0.2      # True standard deviation of the Wiener process (sigma_true)
true_shape_parameter = 1.0         # True shape parameter for degradation function S(t; alpha) = t^alpha (alpha_true)
failure_threshold = 10.0           # Failure threshold (D)

# =========================
# Simulation Settings
# =========================
total_time = 50.0                   # Total simulation time (T)
time_step = 0.1                     # Time increment (dt)
num_time_steps = int(total_time / time_step)
time_vector = np.linspace(0, total_time, num_time_steps + 1)

# =========================
# Degradation Function and Its Derivative
# =========================

def degradation_function(time, alpha):
    """
    Degradation function S(t; alpha) = t^alpha.

    Parameters:
        time (float or np.ndarray): Time variable.
        alpha (float): Shape parameter.

    Returns:
        float or np.ndarray: Degradation function value(s).
    """
    return time ** alpha

def degradation_slope(time, alpha):
    """
    Derivative of the degradation function with respect to time.

    S'(t; alpha) = dS/dt = alpha * t^(alpha - 1).

    Parameters:
        time (float or np.ndarray): Time variable.
        alpha (float): Shape parameter.

    Returns:
        float or np.ndarray: Slope of the degradation function.
    """
    epsilon = 1e-8  # Small value to prevent division by zero
    return alpha * (time + epsilon) ** (alpha - 1)

# =========================
# Simulation of Adaptive Wiener Process
# =========================

def simulate_adaptive_wiener(initial_degradation, initial_drift_rate, drift_diffusion, 
                            process_noise_std, shape_param, failure_threshold, 
                            total_time, time_step):
    """
    Simulate the degradation process using an adaptive Wiener process model.

    Parameters:
        initial_degradation (float): Initial degradation level (X0).
        initial_drift_rate (float): Initial drift rate (kappa).
        drift_diffusion (float): Diffusion coefficient for adaptive drift (k).
        process_noise_std (float): Standard deviation of the Wiener process (sigma).
        shape_param (float): Shape parameter for degradation function (alpha).
        failure_threshold (float): Failure threshold (D).
        total_time (float): Total simulation time (T).
        time_step (float): Time increment (dt).

    Returns:
        tuple:
            time (np.ndarray): Time vector up to failure or total_time.
            degradation_levels (np.ndarray): Simulated degradation levels.
            drift_rates (np.ndarray): Simulated drift rates.
            failure_occurred (bool): Whether failure occurred within total_time.
    """
    
    num_steps = int(total_time / time_step)
    time = np.linspace(0, total_time, num_steps + 1)
    degradation_levels = np.zeros(num_steps + 1)
    drift_rates = np.zeros(num_steps + 1)
    
    degradation_levels[0] = initial_degradation
    drift_rates[0] = initial_drift_rate
    
    failure_occurred = False
    
    for step in range(1, num_steps + 1):
        # Increment of Brownian motion for adaptive drift
        delta_wiener_drift = np.random.normal(0, np.sqrt(time_step))
        
        # Update drift rate with adaptive Wiener process
        drift_rates[step] = drift_rates[step - 1] + drift_diffusion * delta_wiener_drift
        
        # Increment of degradation with current drift and process noise
        degradation_increment = drift_rates[step - 1] * time_step + np.random.normal(0, process_noise_std * np.sqrt(time_step))
        degradation_levels[step] = degradation_levels[step - 1] + degradation_increment
        
        # Check for failure condition
        if degradation_levels[step] >= failure_threshold:
            failure_occurred = True
            # Truncate arrays to the point of failure
            degradation_levels = degradation_levels[:step + 1]
            time = time[:step + 1]
            drift_rates = drift_rates[:step + 1]
            break
                
    return time, degradation_levels, drift_rates, failure_occurred

# =========================
# Simulate Degradation Data
# =========================

simulation_time, simulated_degradation, simulated_drift, has_failed = simulate_adaptive_wiener(
    initial_degradation,
    initial_drift_rate,
    true_drift_diffusion,
    true_process_noise_std,
    true_shape_parameter,
    failure_threshold,
    total_time,
    time_step
)

print(f"Failure occurred: {has_failed} at time {simulation_time[-1]:.2f}")

# =========================
# Maximum Likelihood Estimation (MLE)
# =========================

def compute_degradation_function_values(time, alpha):
    """
    Compute the degradation function S(t; alpha) for all time points.

    Parameters:
        time (np.ndarray): Time vector.
        alpha (float): Shape parameter.

    Returns:
        np.ndarray: Values of S(t; alpha) at each time point.
    """
    return degradation_function(time, alpha)

def negative_log_likelihood(params, observed_degradation, time, failure_threshold, regularization=1e-3):
    """
    Compute the negative log-likelihood for the adaptive Wiener process model.

    Parameters:
        params (list or np.ndarray): Model parameters [v0, k, alpha, sigma].
        observed_degradation (np.ndarray): Observed degradation data (X).
        time (np.ndarray): Time vector corresponding to observations.
        failure_threshold (float): Failure threshold (D).
        regularization (float): Regularization term to ensure positive definiteness.

    Returns:
        float: Negative log-likelihood value.
    """
    v0, k, alpha, sigma = params
    
    # Enforce positivity of parameters
    if sigma <= 0 or k <= 0 or alpha <= 0 or v0 <= 0:
        print(f"Invalid parameters: v0={v0}, k={k}, alpha={alpha}, sigma={sigma}")
        return np.inf
    
    # Compute S(t; alpha) for all time points
    S_t = compute_degradation_function_values(time, alpha)
    num_observations = len(time)
    
    # Compute pairwise minimum of time points for covariance matrix
    min_time_matrix = np.minimum(time[:, np.newaxis], time[np.newaxis, :])
    
    # Construct Covariance Matrix based on the adaptive Wiener process model
    # Cov[X(t_i), X(t_j)] = (k^2 * min(t_i, t_j)^(2*alpha +1)) / (2*alpha +1) + sigma^2 * min(t_i, t_j)
    covariance_matrix = (k ** 2) * (min_time_matrix ** (2 * alpha + 1)) / (2 * alpha + 1) + (sigma ** 2) * min_time_matrix
    
    # Regularization to ensure positive definiteness of the covariance matrix
    covariance_matrix += regularization * np.eye(num_observations)
    
    # Diagnostic Checks
    if not np.all(np.isfinite(covariance_matrix)):
        print("Covariance matrix contains non-finite values.")
        return np.inf
    if np.linalg.cond(covariance_matrix) > 1e12:
        print("Covariance matrix is ill-conditioned.")
        return np.inf
    
    try:
        # Perform Cholesky decomposition for numerical stability
        cholesky_factor = cholesky(covariance_matrix, lower=True)
    except np.linalg.LinAlgError:
        print("Cholesky decomposition failed.")
        return np.inf
    
    # Compute log determinant of the covariance matrix using Cholesky factor
    log_determinant = 2 * np.sum(np.log(np.diag(cholesky_factor)))
    
    # Compute residuals (Observed - Mean)
    mean_degradation = v0 * S_t
    residuals = observed_degradation - mean_degradation
    
    # Solve for residuals using the Cholesky factor
    standardized_residuals = solve_triangular(cholesky_factor, residuals, lower=True)
    quadratic_form = np.dot(standardized_residuals, standardized_residuals)
    
    # Compute log-likelihood
    log_likelihood = -0.5 * (num_observations * np.log(2 * np.pi) + log_determinant + quadratic_form)
    
    return -log_likelihood  # Negative log-likelihood for minimization

# =========================
# Initial Parameter Guesses and Bounds
# =========================

initial_guess = [0.5, 0.1, 1.0, 0.2]  # [v0, k, alpha, sigma]
parameter_bounds = [(1e-5, None),  # v0 > 0
                   (1e-5, None),  # k > 0
                   (1e-5, None),  # alpha > 0
                   (1e-5, None)]  # sigma > 0

# =========================
# Perform MLE Optimization
# =========================

print("Starting Maximum Likelihood Estimation (MLE) Optimization...")

mle_result = minimize(
    negative_log_likelihood,
    initial_guess,
    args=(simulated_degradation, simulation_time, failure_threshold),
    bounds=parameter_bounds,
    method='L-BFGS-B',
    options={'maxiter': 1000, 'disp': True}
)

if mle_result.success:
    estimated_v0, estimated_k, estimated_alpha, estimated_sigma = mle_result.x
    print(f"\nMLE Estimates:")
    print(f"Initial Drift Rate (v0): {estimated_v0:.4f}")
    print(f"Drift Diffusion Coefficient (k): {estimated_k:.4f}")
    print(f"Shape Parameter (alpha): {estimated_alpha:.4f}")
    print(f"Process Noise Std Dev (sigma): {estimated_sigma:.4f}")
else:
    print("\nMLE Optimization failed. Diagnostics:")
    print(mle_result)
    raise RuntimeError("MLE Optimization failed.")

# =========================
# Kalman Filter Implementation
# =========================

def kalman_filter_estimation(observed_degradation, time, model_params, time_step):
    """
    Apply the Kalman Filter to estimate the state (drift rate and degradation level).

    Parameters:
        observed_degradation (np.ndarray): Observed degradation data (X).
        time (np.ndarray): Time vector corresponding to observations.
        model_params (list or np.ndarray): Estimated model parameters [v0, k, alpha, sigma].
        time_step (float): Time increment (dt).

    Returns:
        tuple:
            estimated_states (np.ndarray): Estimated state vectors [v, X] over time.
            estimated_covariances (np.ndarray): Estimated covariance matrices over time.
    """
    v0, k, alpha, sigma = model_params
    num_observations = len(observed_degradation)
    
    # Define the state transition matrix F
    # State Vector: [Drift Rate (v), Degradation Level (X)]^T
    F_matrix = np.array([[1, 0],
                         [time_step ** alpha, 1]])
    
    # Define the process noise covariance matrix Q_kf
    Q_kf_matrix = np.array([[k ** 2 * time_step, 0],
                            [0, sigma ** 2 * time_step]])
    
    # Define the observation matrix H (we observe only the degradation level)
    H_matrix = np.array([[0, 1]])
    
    # Define the observation noise covariance matrix R (assumed to be sigma^2)
    R_matrix = np.array([[sigma ** 2]])
    
    # Initialize state estimates and covariance matrices
    estimated_states = np.zeros((2, num_observations))
    estimated_covariances = np.zeros((2, 2, num_observations))
    
    # Initial state estimate: [v0, X0]
    estimated_states[:, 0] = [v0, observed_degradation[0]]
    estimated_covariances[:, :, 0] = np.eye(2)
    
    for i in range(1, num_observations):
        # =====================
        # Prediction Step
        # =====================
        predicted_state = F_matrix @ estimated_states[:, i - 1]
        predicted_covariance = F_matrix @ estimated_covariances[:, :, i - 1] @ F_matrix.T + Q_kf_matrix
        
        # =====================
        # Update Step
        # =====================
        observation = observed_degradation[i]
        innovation = observation - (H_matrix @ predicted_state)
        innovation_covariance = H_matrix @ predicted_covariance @ H_matrix.T + R_matrix
        
        try:
            kalman_gain = predicted_covariance @ H_matrix.T @ np.linalg.inv(innovation_covariance)
        except np.linalg.LinAlgError:
            # If inversion fails, skip the update
            kalman_gain = np.zeros((2, 1))
        
        # Update state estimate with measurement
        updated_state = predicted_state + (kalman_gain.flatten() * innovation)
        
        # Update covariance estimate
        updated_covariance = (np.eye(2) - kalman_gain @ H_matrix) @ predicted_covariance
        
        # Store estimates
        estimated_states[:, i] = updated_state
        estimated_covariances[:, :, i] = updated_covariance
        
    return estimated_states, estimated_covariances

# =========================
# Apply Kalman Filter to Estimate States
# =========================

estimated_states, estimated_covariances = kalman_filter_estimation(
    simulated_degradation,
    simulation_time,
    [estimated_v0, estimated_k, estimated_alpha, estimated_sigma],
    time_step
)

estimated_drift_rates = estimated_states[0, :]
estimated_degradation_estimates = estimated_states[1, :]

# =========================
# Remaining Useful Life (RUL) Prediction
# =========================

def compute_rul_probability_density(current_degradation, current_drift, drift_diffusion, 
                                   process_noise_std, future_S, time_future, 
                                   failure_threshold, shape_param):
    """
    Compute the Probability Density Function (PDF) for Remaining Useful Life (RUL).

    Parameters:
        current_degradation (float): Current degradation level (X_n).
        current_drift (float): Current drift rate estimate (v_n).
        drift_diffusion (float): Drift diffusion coefficient (k).
        process_noise_std (float): Process noise standard deviation (sigma).
        future_S (np.ndarray): Future degradation function values S(t_u; alpha).
        time_future (np.ndarray): Future time increments for RUL prediction.
        failure_threshold (float): Failure threshold (D).
        shape_param (float): Shape parameter (alpha).

    Returns:
        np.ndarray: PDF values of RUL for each future time increment.
    """
    # Compute psi(t_u) as per the model
    psi_t_u = (drift_diffusion ** 2) * (future_S ** (2 * shape_param + 1)) / (2 * shape_param + 1) + (process_noise_std ** 2) * time_future
    
    # Compute derivative of S(t; alpha) with respect to time
    degradation_slope_future = degradation_slope(time_future, shape_param)
    
    # Compute the numerator of the PDF expression
    numerator = (failure_threshold - current_degradation - current_drift * future_S)
    
    # Compute the exponent part of the PDF
    exponent = - (numerator ** 2) / (2 * psi_t_u)
    
    # Compute the PDF of RUL
    pdf_rul = (1 / np.sqrt(2 * np.pi * psi_t_u)) * (current_drift * degradation_slope_future) * np.exp(exponent)
    
    # Ensure no negative densities due to numerical errors
    pdf_rul = np.maximum(pdf_rul, 0)
    
    return pdf_rul

# =========================
# Define Future Time Horizon for RUL Prediction
# =========================

future_time_horizon = 10.0                # Predict RUL up to 10 time units ahead
future_time_step = time_step               # Time increment for future predictions
future_time_steps = int(future_time_horizon / future_time_step)
future_time_vector = np.linspace(future_time_step, future_time_horizon, future_time_steps)

# Compute future degradation function values S(t_u; alpha)
future_degradation_S = degradation_function(future_time_vector, estimated_alpha)

# Current degradation level and drift rate (at the latest observation)
current_degradation_level = estimated_degradation_estimates[-1]
current_drift_rate = estimated_drift_rates[-1]

# Compute RUL PDF
rul_pdf = compute_rul_probability_density(
    current_degradation_level,
    current_drift_rate,
    estimated_k,
    estimated_sigma,
    future_degradation_S,
    future_time_vector,
    failure_threshold,
    estimated_alpha
)

# Compute Expected RUL by integrating the PDF
expected_rul = np.sum(rul_pdf * future_time_step)
print(f"Expected Remaining Useful Life (RUL): {expected_rul:.2f} time units")

# =========================
# Visualization and Plotting
# =========================

# Plotting the degradation process and drift estimation
def plot_degradation_and_drift(time_sim, true_degradation, estimated_degradation, 
                               failure_threshold, time_sim_drift, true_drift, 
                               estimated_drift):
    """
    Plot the true and estimated degradation levels along with the true and estimated drift rates.

    Parameters:
        time_sim (np.ndarray): Time vector for degradation.
        true_degradation (np.ndarray): True degradation levels from simulation.
        estimated_degradation (np.ndarray): Estimated degradation levels from Kalman Filter.
        failure_threshold (float): Failure threshold (D).
        time_sim_drift (np.ndarray): Time vector for drift rates.
        true_drift (np.ndarray): True drift rates from simulation.
        estimated_drift (np.ndarray): Estimated drift rates from Kalman Filter.
    """
    plt.figure(figsize=(14, 6))
    
    # Degradation Process Plot
    plt.subplot(1, 2, 1)
    plt.plot(time_sim, true_degradation, label='True Degradation', linewidth=2)
    plt.plot(time_sim, estimated_degradation, label='Estimated Degradation', linestyle='--')
    plt.axhline(failure_threshold, color='r', linestyle=':', label='Failure Threshold')
    plt.xlabel('Time')
    plt.ylabel('Degradation Level')
    plt.title('Degradation Process')
    plt.legend()
    plt.grid(True)
    
    # Drift Rate Estimation Plot
    plt.subplot(1, 2, 2)
    plt.plot(time_sim_drift, true_drift, label='True Drift Rate', linewidth=2)
    plt.plot(time_sim_drift, estimated_drift, label='Estimated Drift Rate', linestyle='--')
    plt.xlabel('Time')
    plt.ylabel('Drift Rate (v(t))')
    plt.title('Drift Rate Estimation via Kalman Filter')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('degradation_and_drift.png')  # Save the plot as a PNG file
    plt.close()

# Plot degradation and drift estimates
plot_degradation_and_drift(
    simulation_time,
    simulated_degradation,
    estimated_degradation_estimates,
    failure_threshold,
    simulation_time,
    simulated_drift,
    estimated_drift_rates
)

# Plotting the RUL Probability Density Function (PDF)
def plot_rul_pdf(future_time, rul_probability_density, expected_rul):
    """
    Plot the Remaining Useful Life (RUL) Probability Density Function.

    Parameters:
        future_time (np.ndarray): Future time increments for RUL prediction.
        rul_probability_density (np.ndarray): PDF values of RUL.
        expected_rul (float): Expected RUL value.
    """
    plt.figure(figsize=(10, 6))
    plt.plot(future_time, rul_probability_density, label='RUL PDF')
    plt.axvline(expected_rul, color='r', linestyle='--', label=f'Expected RUL: {expected_rul:.2f}')
    plt.xlabel('Remaining Useful Life (RUL)')
    plt.ylabel('Probability Density')
    plt.title('Remaining Useful Life Prediction')
    plt.legend()
    plt.grid(True)
    plt.savefig('rul_prediction.png')  # Save the plot as a PNG file
    plt.close()

# Plot RUL PDF
plot_rul_pdf(future_time_vector, rul_pdf, expected_rul)

print("Plots have been saved as 'degradation_and_drift.png' and 'rul_prediction.png'.")
