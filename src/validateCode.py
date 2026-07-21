import numpy as np
from starter_code import W, dW_dtheta, coherence_sequence_raw

"""
    theta: environmental coupling - the strength of how much the environmental modes couples to our system's modes
    r: number of cycles - i.e. number of times the qubit system (S) and environment (E) interacted. it's also 0.5*number of partial-swap operations performed
"""

EPSILON = 1e-5

def validate_W(theta=np.pi/4):
    W_matrix = W(theta)
    W_dagger = W_matrix.conjugate().T 
    identity_check = W_dagger @ W_matrix
    I_8 = np.eye(8, dtype=complex)

    # np.allclose checks if two matrices are identical down to numerical precision
    is_unitary = np.allclose(identity_check, I_8)
    print(f"Check 1: W^dagger W == I  ->  {'PASSED' if is_unitary else 'FAILED'}")


# Eq 35 - c1
def one_cycle_attenuation(theta):
    return 0.5 * (np.cos(theta)**2)  * np.exp(-2j * theta)


# Eq 37 - 2 cycle attenuation
def two_cycle_attenuation(theta):
    return 0.5 * ( ((np.cos(theta)**4)  * np.exp(-4j * theta)) - (2 * np.cos(theta) * (np.sin(theta)**2) * np.exp(-3j*theta)) )


def validate_coherence(theta=np.pi/4):
    # 1. Get numerical results for 2 cycles
    c_r_num = coherence_sequence_raw(theta, rmax=2)
    c1_num = c_r_num[0]
    c2_num = c_r_num[1]
    
    c1_analytical = one_cycle_attenuation(theta)
    c2_analytical = two_cycle_attenuation(theta)
    
    # If you want to test multiple thetas, you'd write out the full trig formulas 
    # from Eqs 35 and 37 here instead of hardcoding the pi/4 results.

    # 3. Compare using np.isclose
    pass_c1 = np.isclose(c1_num, c1_analytical)
    pass_c2 = np.isclose(c2_num, c2_analytical)
    
    print(f"Check 2: 1-Cycle Coherence (Eq 35) -> {'PASSED' if pass_c1 else 'FAILED'} (Num: {c1_num:.4f}, Ana: {c1_analytical:.4f})")
    print(f"Check 3: 2-Cycle Coherence (Eq 37) -> {'PASSED' if pass_c2 else 'FAILED'} (Num: {c2_num:.4f}, Ana: {c2_analytical:.4f})")



# calculates exact drivative. This is Eq. 61 from the paper "Structued Quantum Noise"
def exact_derivative_Wr(theta, r):
    zero_matrix = np.zeros((8, 8), dtype=complex)
    D_exact = zero_matrix # D_exact starts at 0 (but the zero matrix)
    W_theta = W(theta)
    dW_dth = dW_dtheta(theta)
    for m in range(r):
        W_m = np.linalg.matrix_power(W_theta,m)
        W_r_m = np.linalg.matrix_power(W_theta, (r-1-m))
        current_product = W_m @ dW_dth @ W_r_m
        D_exact += current_product
    return D_exact


# calculates a close-enough drivative from evolving the state with W
def numeric_derivative_Wr(theta, r, epsilon=EPSILON):
    W_theta_plus_e = W(theta + epsilon) #W(θ + ε)
    Wr_theta_plus_e = np.linalg.matrix_power(W_theta_plus_e, r) #W(θ + ε)^r
    W_theta_minus_e = W(theta- epsilon) #W(θ - ε)
    Wr_theta_minus_e = np.linalg.matrix_power(W_theta_minus_e, r) #W(θ - ε)^r
    D_numerics = (Wr_theta_plus_e - Wr_theta_minus_e) / (2*epsilon)
    return D_numerics


def validate_D_exact(theta=np.pi/4, r=5):
    D_exact = exact_derivative_Wr(theta, r)
    D_num = numeric_derivative_Wr(theta, r)
    # Check if they are practically identical
    # atol=EPSILON (1e-5) means we tolerate a difference of up to 0.00001 
    # (which is expected due to the epsilon approximation)
    is_equal = np.allclose(D_exact, D_num, atol=EPSILON)

    # Calculate the actual maximum difference to see how close they are
    max_diff = np.max(np.abs(D_exact - D_num))
    print(f"Check 4: Exact vs Numeric Derivative (r={r}) -> {'PASSED' if is_equal else 'FAILED'}")
    print(f"         Maximum matrix element difference: {max_diff:.2e}")


validate_W()
validate_coherence()
validate_D_exact()
