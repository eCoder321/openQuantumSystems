"""
Simulation of the exact embedded partial-swap model from
"Structured Quantum Noise: Hyperentanglement, DOF-Resolved Dynamics
and Coherence Redistribution" (Sidhu).

Reproduces the paper's four figures:
  Fig 1 - Bell-sector coherence |c_r|: memory-retained vs memory-reset
  Fig 2 - Mixed-state QFI F_Q^(r) = 4 r^2 |c_r|^2 (L == r): retained vs reset
  Fig 3 - Reconstruction of the paper's missing figure: effective QFI vs
          interrogation depth L, with an analytic attenuation-only reference
  Fig 4 - Heatmap of retained-memory QFI over (cycle r, swap angle theta)

Only three imports are used. The first (files) is unused - it was requested
explicitly and is kept here as-is rather than dropped.
"""

from importlib.metadata import files   # requested import, intentionally unused
import numpy as np
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------
# 3-qubit (A, B, N) basis: index = 4*a + 2*b + n,  a, b, n in {0, 1}
# ----------------------------------------------------------------------

def basis_index(a, b, n):
    return 4 * a + 2 * b + n


def build_swap(which):
    """Permutation matrix for S_AN ('AN') or S_BN ('BN')."""
    P = np.zeros((8, 8))
    for a in (0, 1):
        for b in (0, 1):
            for n in (0, 1):
                i = basis_index(a, b, n)
                if which == 'AN':
                    j = basis_index(n, b, a)      # |a b n> -> |n b a>
                else:
                    j = basis_index(a, n, b)      # |a b n> -> |a n b>
                P[j, i] = 1.0
    return P


S_AN = build_swap('AN')
S_BN = build_swap('BN')
I8 = np.eye(8)


def partial_swap(S, theta):
    """U(theta) = cos(theta) I - i sin(theta) S. Exactly unitary since S^2 = I."""
    return np.cos(theta) * I8 - 1j * np.sin(theta) * S


def cycle_unitary(theta):
    """One full cycle: W(theta) = U_BN(theta) U_AN(theta)."""
    U_AN = partial_swap(S_AN, theta)
    U_BN = partial_swap(S_BN, theta)
    return U_BN @ U_AN


def partial_trace_N(rho_full):
    """Trace out qubit N from an 8x8 density matrix -> 4x4 rho_AB
    (basis order 00, 01, 10, 11)."""
    T = rho_full.reshape(4, 2, 4, 2)
    return np.einsum('injn->ij', T)


def initial_state():
    """|Psi_0> = (|000> + |110>) / sqrt(2)."""
    psi0 = np.zeros(8, dtype=complex)
    psi0[basis_index(0, 0, 0)] = 1 / np.sqrt(2)
    psi0[basis_index(1, 1, 0)] = 1 / np.sqrt(2)
    return psi0


def sanity_check(theta):
    """Confirm W is exactly unitary and that the 1- and 2-cycle coherences
    match the paper's closed-form Eqs. (35) and (37)."""
    W = cycle_unitary(theta)
    assert np.allclose(W.conj().T @ W, I8), "W is not unitary!"

    c1_analytic = 0.5 * np.cos(theta) ** 2 * np.exp(-2j * theta)
    c2_analytic = 0.5 * (np.cos(theta) ** 4 * np.exp(-4j * theta)
                          - 2 * np.cos(theta) * np.sin(theta) ** 2 * np.exp(-3j * theta))

    psi0 = initial_state()
    rho = np.outer(psi0, psi0.conj())

    rho = W @ rho @ W.conj().T
    c1_numeric = partial_trace_N(rho)[0, 3]
    assert np.allclose(c1_numeric, c1_analytic), "1-cycle coherence mismatch!"

    rho = W @ rho @ W.conj().T
    c2_numeric = partial_trace_N(rho)[0, 3]
    assert np.allclose(c2_numeric, c2_analytic), "2-cycle coherence mismatch!"

    print("Sanity check passed: W unitary, c1 and c2 match analytic Eqs. (35),(37).")


# ----------------------------------------------------------------------
# Dynamics
# ----------------------------------------------------------------------

def run_dynamics(theta, r_max, reset):
    """Evolve the model for r = 1..r_max cycles.

    reset=False : memory qubit N is carried forward untouched (retained).
    reset=True  : N is traced out and re-prepared in |0> after every cycle.

    Returns arrays of the Bell-sector coherence c_r, negativity, and the
    L==r mixed-state QFI, following the paper's own Eqs. (54) and (58).
    """
    W = cycle_unitary(theta)
    psi0 = initial_state()
    rho_full = np.outer(psi0, psi0.conj())

    coherences, negativities, qfis = [], [], []

    for r in range(1, r_max + 1):
        rho_full = W @ rho_full @ W.conj().T
        rho_AB = partial_trace_N(rho_full)

        c = rho_AB[0, 3]                       # <00| rho_AB |11>
        coherences.append(c)
        negativities.append(abs(c) / 2)        # Eq. (58)
        qfis.append(4 * r ** 2 * abs(c) ** 2)  # Eq. (54), L == r

        if reset:
            N0 = np.array([[1, 0], [0, 0]], dtype=complex)
            rho_full = np.kron(rho_AB, N0)

    return np.array(coherences), np.array(negativities), np.array(qfis)


# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------

def make_figure_1(theta, r_max):
    c_ret, _, _ = run_dynamics(theta, r_max, reset=False)
    c_res, _, _ = run_dynamics(theta, r_max, reset=True)
    r = np.arange(1, r_max + 1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(r, np.abs(c_ret), label='memory retained')
    ax.plot(r, np.abs(c_res), '--', label='memory reset')
    ax.set_xlabel('cycle number r')
    ax.set_ylabel(r'Bell-sector coherence $|(\rho_{AB}^{(2r)})_{00,11}|$')
    ax.set_title(r'Exact Coherence: Memory-Retained vs Memory-Reset Dynamics at $\theta=\pi/4$')
    ax.legend()
    fig.tight_layout()
    fig.savefig('../data/outputs/paper/fig1_coherence.png', dpi=150)
    return fig


def make_figure_2(theta, r_max):
    _, _, q_ret = run_dynamics(theta, r_max, reset=False)
    _, _, q_res = run_dynamics(theta, r_max, reset=True)
    r = np.arange(1, r_max + 1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(r, q_ret, label='memory retained: exact ABN unitary')
    ax.plot(r, q_res, '--', label='memory reset after each cycle')
    ax.set_xlabel('cycle number r')
    ax.set_ylabel(r'mixed-state QFI $F_Q(\rho_{AB}^{(2r)}(\theta))$')
    ax.set_title(r'Exact QFI: Memory-Retained vs Memory-Reset Dynamics at $\theta=\pi/4$')
    ax.legend()
    fig.tight_layout()
    fig.savefig('../data/outputs/paper/fig2_qfi.png', dpi=150)
    return fig


def make_figure_3(theta, r_max):
    """Reconstruction of the paper's missing Fig. 3 ('Missing file:
    fig4_qfi_vs_L_exact_memory.pdf' in the source PDF). Same retained/reset
    curves as Fig. 2, relabelled against interrogation depth L (L == r, per
    Sec. 5.4), plus a scalar-attenuation-only reference F_eff(L) = L^2 e^{-gamma L}.
    gamma is fixed to the model's own memory-reset decay rate,
    gamma = -2 ln(cos theta), so the reference curve is not an arbitrary
    number but the natural Markovian envelope implied by resetting every cycle.
    """
    _, _, q_ret = run_dynamics(theta, r_max, reset=False)
    _, _, q_res = run_dynamics(theta, r_max, reset=True)
    L = np.arange(1, r_max + 1)

    gamma = -2 * np.log(np.cos(theta))
    q_attenuation_only = L ** 2 * np.exp(-gamma * L)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(L, q_ret, label='memory retained (exact)')
    ax.plot(L, q_res, '--', label='memory reset')
    ax.plot(L, q_attenuation_only, ':', label='attenuation-only reference')
    ax.set_xlabel('coherent interrogation depth L')
    ax.set_ylabel(r'effective QFI $F_Q^{\mathrm{eff}}(L)$')
    ax.set_title('Effective QFI vs Interrogation Depth L')
    ax.legend()
    fig.tight_layout()
    fig.savefig('../data/outputs/paper/fig3_qfi_vs_L.png', dpi=150)
    return fig


def make_figure_4(r_max, n_theta):
    thetas = np.linspace(0.01, np.pi / 2 - 0.01, n_theta)
    heat = np.zeros((n_theta, r_max))

    for i, theta in enumerate(thetas):
        _, _, q_ret = run_dynamics(theta, r_max, reset=False)
        heat[i, :] = q_ret

    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.pcolormesh(np.arange(1, r_max + 1), thetas, heat, shading='auto')
    fig.colorbar(im, ax=ax, label=r'QFI $F_Q^{(r)}(\theta)$')
    ax.set_xlabel('cycle number r')
    ax.set_ylabel(r'partial-swap angle $\theta$')
    ax.set_title('Exact QFI Dependence on Cycle Number and Swap Angle')
    fig.tight_layout()
    fig.savefig('../data/outputs/paper/fig4_qfi_theta_dependence.png', dpi=150)
    return fig


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

if __name__ == '__main__':
    THETA = np.pi / 4
    R_MAX = 200

    sanity_check(THETA)   # verifies W unitary, matches paper's Eq. (35),(37)

    make_figure_1(THETA, R_MAX)
    make_figure_2(THETA, R_MAX)
    make_figure_3(THETA, R_MAX)
    make_figure_4(r_max=200, n_theta=200)

    plt.show()