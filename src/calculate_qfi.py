import numpy as np
import matplotlib.pyplot as plt

from starter_code import W, psi0, partial_trace_N
from validateCode import exact_derivative_Wr

def drho_dtheta_exact(theta, r):
    # 1. Prepare the current state
    W_theta = W(theta)
    Wr = np.linalg.matrix_power(W_theta, r)
    state = Wr @ psi0()

    # 2. Get the exact derivative of Wr (which you wrote in exact_derivative_Wr)
    dWr = exact_derivative_Wr(theta, r)

    # 3. Calculate the derivative of the state vector
    d_state = dWr @ psi0()

    # 4. Apply the product rule to build the full 8x8 derivative density matrix
    # Note: np.outer handles the complex conjugate correctly when state.conj() is passed in
    term1 = np.outer(d_state, state.conj())
    term2 = np.outer(state, d_state.conj())
    d_rho = term1 + term2

    # 5. Trace out the memory qubit using the existing partial trace function
    d_rho_AB = partial_trace_N(d_rho)
    return d_rho_AB

# calculate the Symmetric Logarithmic Derivative (SLD)
def calculate_sld(rho_AB, d_rho_AB):
    # 1. Find eigenvalues and eigenvectors of rho_AB
    # eigh is highly optimized for Hermitian matrices like density matrices
    evals, evecs = np.linalg.eigh(rho_AB) 
    
    # Initialize L in the eigenbasis
    L_eigenbasis = np.zeros((4, 4), dtype=complex)
    
    # 2. Calculate L matrix elements
    for i in range(4):
        for j in range(4):
            denominator = evals[i] + evals[j]
            # Numerical tolerance check to prevent division by zero for empty states
            if denominator > 1e-10: 
                # <i | d_rho | j> 
                numerator = evecs[:, i].conj().T @ d_rho_AB @ evecs[:, j]
                L_eigenbasis[i, j] = (2.0 / denominator) * numerator
                
    # 3. Transform L back to the computational basis
    L = evecs @ L_eigenbasis @ evecs.conj().T
    
    return L


def qfi_sequence(theta, rmax=200):
    qfi_vals = []
    
    for r in range(1, rmax+1):
        # 1. Get the current density matrix (rho_AB)
        W_theta = W(theta)
        Wr = np.linalg.matrix_power(W_theta, r)
        state = Wr @ psi0()
        rho = np.outer(state, state.conj())
        rho_AB = partial_trace_N(rho)

        # 2. Get the derivative (d_rho_AB)
        d_rho_AB = drho_dtheta_exact(theta, r)

        # 3. Calculate SLD (L)
        L = calculate_sld(rho_AB, d_rho_AB)

        # 4. Calculate QFI
        # np.trace sums the diagonal elements
        qfi = np.trace(rho_AB @ L @ L)
        
        # The QFI is technically always real, but numerical artifacts might leave 
        # a tiny imaginary part like +0.00000001j, so we take the real part.
        qfi_vals.append(np.real(qfi))
        
    return np.array(qfi_vals)




if __name__ == "__main__":
    R_MAX = 200
    qfi_sequence = qfi_sequence(np.pi/4, R_MAX)
    plt.figure()
    plt.plot(np.arange(1, R_MAX + 1), qfi_sequence, label='QFI') 
    plt.xlabel('r')
    plt.ylabel('QFI')
    plt.title('Quantum Fisher Information over Cycles')
    plt.grid(True) # Optional: adds a grid for easier reading
    plt.savefig('QFI_over_200_cycles_pi_over_4.png',dpi=300)
