"""Synthetic coal quality generator with correlated multivariate distributions.

Citations:
1. Ministry of Coal, Government of India: Grading and classification of Indian Coal
   (FSA coal with ash 30-45% and GCV 3500-4500 kcal/kg corresponds to grades G11 to G14).
2. USGS Coal Quality Database: Specifications of typical US bituminous coals imported
   to industrial plants (Ash 8-15%, GCV 6000-6700 kcal/kg).
3. WBCSD Cement CSI: Fuel characteristics guidelines for Cement Kilns
   (Petroleum coke features low ash <1.0%, high GCV >7500 kcal/kg, and VM 6-12%).
"""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_correlated_properties(
    means: list[float],
    stds: list[float],
    corr_matrix: np.ndarray,
    num_samples: int,
    bounds: list[tuple[float, float]],
    random_state: np.random.Generator
) -> np.ndarray:
    """Generate multivariate normal samples with a specified correlation and clip to bounds.

    Args:
        means: Mean values of the variables.
        stds: Standard deviations of the variables.
        corr_matrix: Target correlation matrix.
        num_samples: Number of samples to generate.
        bounds: List of (min, max) bounds for each variable.
        random_state: NumPy random generator instance.

    Returns:
        Array of shape (num_samples, num_variables) with correlated and bounded values.
    """
    num_vars = len(means)
    
    # Construct the covariance matrix
    # Cov(X_i, X_j) = corr(X_i, X_j) * std_i * std_j
    cov_matrix = np.zeros((num_vars, num_vars))
    for i in range(num_vars):
        for j in range(num_vars):
            cov_matrix[i, j] = corr_matrix[i, j] * stds[i] * stds[j]
            
    # Check PSDness and resolve if needed (adding small value to diagonal)
    eigvals = np.linalg.eigvals(cov_matrix)
    if np.any(eigvals < 0):
        cov_matrix += np.eye(num_vars) * 1e-6

    # Generate samples
    samples = random_state.multivariate_normal(means, cov_matrix, size=num_samples)
    
    # Clip to bounds row by row
    for i in range(num_vars):
        min_b, max_b = bounds[i]
        samples[:, i] = np.clip(samples[:, i], min_b, max_b)
        
    return samples


def generate_coal_quality(dates: pd.Series, seed: int = 42) -> pd.DataFrame:
    """Generate correlated GCV, Ash, Moisture, VM, and FC for FSA, US Coal, and Petcoke.

    Proximate analysis constraint is enforced: FC = 100 - (Ash + Moisture + VM).

    Args:
        dates: Series of date tag strings.
        seed: Random seed.

    Returns:
        DataFrame with date tag as index and synthetic coal quality properties as columns.
    """
    n_samples = len(dates)
    rng = np.random.default_rng(seed)
    
    # ------------------ FSA Indian Coal Specifications ------------------
    # GCV (kcal/kg), Ash (%), Moisture (%), VM (%)
    fsa_means = [4000.0, 37.5, 11.5, 25.0]
    fsa_stds = [200.0, 2.5, 1.0, 1.5]
    fsa_bounds = [
        (3200.0, 4800.0),  # GCV
        (28.0, 48.0),      # Ash
        (7.0, 16.0),       # Moisture
        (18.0, 32.0),      # VM
    ]
    fsa_corr = np.array([
        [1.0, -0.92, -0.40, 0.50],
        [-0.92, 1.0, 0.10, -0.40],
        [-0.40, 0.10, 1.0, -0.20],
        [0.50, -0.40, -0.20, 1.0]
    ])
    
    fsa_samples = generate_correlated_properties(
        fsa_means, fsa_stds, fsa_corr, n_samples, fsa_bounds, rng
    )
    
    # ------------------ US Imported Coal Specifications ------------------
    us_means = [6350.0, 11.5, 8.0, 35.0]
    us_stds = [150.0, 1.5, 0.8, 1.5]
    us_bounds = [
        (5800.0, 6900.0),  # GCV
        (7.0, 17.0),       # Ash
        (5.0, 11.0),       # Moisture
        (28.0, 42.0),      # VM
    ]
    us_corr = np.array([
        [1.0, -0.90, -0.45, 0.60],
        [-0.90, 1.0, 0.10, -0.50],
        [-0.45, 0.10, 1.0, -0.20],
        [0.60, -0.50, -0.20, 1.0]
    ])
    
    us_samples = generate_correlated_properties(
        us_means, us_stds, us_corr, n_samples, us_bounds, rng
    )
    
    # ------------------ Petcoke Specifications ------------------
    pet_means = [8000.0, 0.6, 2.0, 9.0]
    pet_stds = [150.0, 0.1, 0.3, 0.8]
    pet_bounds = [
        (7400.0, 8600.0),  # GCV
        (0.2, 1.2),        # Ash
        (0.5, 4.0),        # Moisture
        (5.0, 13.0),       # VM
    ]
    pet_corr = np.array([
        [1.0, -0.80, -0.50, 0.40],
        [-0.80, 1.0, 0.10, -0.30],
        [-0.50, 0.10, 1.0, -0.10],
        [0.40, -0.30, -0.10, 1.0]
    ])
    
    pet_samples = generate_correlated_properties(
        pet_means, pet_stds, pet_corr, n_samples, pet_bounds, rng
    )
    
    # Construct the resulting DataFrame
    df_quality = pd.DataFrame(index=dates)
    
    # Assign FSA
    df_quality["fsa_gcv"] = fsa_samples[:, 0]
    df_quality["fsa_ash"] = fsa_samples[:, 1]
    df_quality["fsa_moisture"] = fsa_samples[:, 2]
    df_quality["fsa_vm"] = fsa_samples[:, 3]
    df_quality["fsa_fc"] = 100.0 - (df_quality["fsa_ash"] + df_quality["fsa_moisture"] + df_quality["fsa_vm"])
    
    # Assign US Coal
    df_quality["us_gcv"] = us_samples[:, 0]
    df_quality["us_ash"] = us_samples[:, 1]
    df_quality["us_moisture"] = us_samples[:, 2]
    df_quality["us_vm"] = us_samples[:, 3]
    df_quality["us_fc"] = 100.0 - (df_quality["us_ash"] + df_quality["us_moisture"] + df_quality["us_vm"])
    
    # Assign Petcoke
    df_quality["petcoke_gcv"] = pet_samples[:, 0]
    df_quality["petcoke_ash"] = pet_samples[:, 1]
    df_quality["petcoke_moisture"] = pet_samples[:, 2]
    df_quality["petcoke_vm"] = pet_samples[:, 3]
    df_quality["petcoke_fc"] = 100.0 - (df_quality["petcoke_ash"] + df_quality["petcoke_moisture"] + df_quality["petcoke_vm"])
    
    # Reset index to include TAG column
    df_quality = df_quality.reset_index()
    
    return df_quality
