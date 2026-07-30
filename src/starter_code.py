from importlib.metadata import files
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

OUTPUT_DIR = "../data/outputs/active/"

def main():
    theta = np.pi/4
    R_MAX = 200
    y = test_leakage(theta, 11)
    y.to_csv(f'{OUTPUT_DIR}leakage.csv', index=False)
    x = coherence_sequence(theta,R_MAX)
    np.savetxt(f'{OUTPUT_DIR}coherence_sequence.csv', x, delimiter=',')
    print('|c1|=',x[0],' | expected',0.25)
    print('|c2|=',x[1],' | expected', np.sqrt(5)/8)
    plt.figure()
    plt.plot(np.arange(1,R_MAX+1),x)
    plt.xlabel('r')
    plt.ylabel('|c_r|')
    plt.savefig(f'{OUTPUT_DIR}cr_coherence_pi_over_4.png',dpi=300)

    #plot a bell chart of coherence, where cr is on x-axis, and the grouping of how much it (or similar numbers) appears is on y-axis
    #what's the proper name of this? distribution histogram, or bell chart? it is a 
    plt.figure()
    plt.hist(x,bins=100)
    plt.xlabel('|c_r|')
    plt.ylabel('frequency')
    plt.savefig(f'{OUTPUT_DIR}bell_chart_coherence_pi_over_4.png',dpi=300)

    # """
    # compute FFT spectrum of |c_r|
    f,p = fft_spectrum(x)
    # print("\n frequencies_pi_over_4: ", f, "\n power_spectrum_pi_over_4: ", p)
    plt.figure()
    plt.plot(f[1:],p[1:])
    plt.xlabel('frequency')
    plt.ylabel('power')
    plt.savefig(f'{OUTPUT_DIR}fft_cr_pi_over_4.png',dpi=300)
    
    # theta sweep. compute the coherence sequence, FFT, and eigenphases for various theta values
    thetas = np.linspace(0.001,np.pi/2-0.001,200)
    coherence_sequences=[]
    periods=[]
    fft_power_spectrum_grid=[]
    # eigenvalues_grid=[]
    eigenphases_grid=[]
    for th in thetas:
        # print(f"\n theta: {th}")
        # compute the coherence sequence for the current coupling parameter theta
        coherence_sequence_i = coherence_sequence(th,R_MAX)
        coherence_sequences.append(coherence_sequence_i)
        
        # compute the FFT of coherence to find the dominant frequencies/periods
        freqs,power_spectrum = fft_spectrum(coherence_sequence_i)
        # print(f"\n freqs_{th}: ", freqs, "\n power_spectrum_{th}: ", power_spectrum)
        fft_power_spectrum_grid.append(power_spectrum)
        # print(f"\n fft_power_spectrum_grid: {fft_power_spectrum_grid}")
        period, reliable = refine_dominant_period(freqs, power_spectrum)
        # print(f"\n period{th}: {period} | reliable: {reliable}")
        periods.append(period if reliable else np.nan)
        # print(f"\n periods: {periods}")
    
    #compute the eigenvalues of W_theta
    eigenphases_grid = track_eigenphases(thetas, W)

    
    print("\ndone with theta sweep")
    # print("\n coherence_sequences[:2]: ", coherence_sequences[:2])
    # print("\n fft_power_spectrum_grid[:2]: ", fft_power_spectrum_grid[:2])
    # print("\n eigenphases_grid: ", eigenphases_grid)
    coherence_sequences = np.array(coherence_sequences)
    fft_power_spectrum_grid = np.array(fft_power_spectrum_grid)
    eigenphases_grid = np.array(eigenphases_grid)
    
    # Plot 1: Heatmap of coherence (|c_r|) vs cycle number (r) and parameter (theta)
    plt.figure()
    plt.imshow(coherence_sequences,origin='lower',aspect='auto',extent=[1,R_MAX,thetas[0],thetas[-1]])
    plt.colorbar(label='|c_r|')
    plt.xlabel('r')
    plt.ylabel('theta')
    plt.savefig(f'{OUTPUT_DIR}cr_coherence_vs_r_theta.png',dpi=300)
    
    # Plot 2: Heatmap of FFT power vs frequency and parameter theta
    plt.figure()
    plt.imshow(fft_power_spectrum_grid,origin='lower',aspect='auto',extent=[freqs[0],freqs[-1],thetas[0],thetas[-1]])
    plt.colorbar(label='FFT Power')
    plt.xlabel('frequency')
    plt.ylabel('theta')
    plt.savefig(f'{OUTPUT_DIR}fft_power_spectrum_vs_frequency_theta.png',dpi=300)
    
    # Plot 3: Dominant oscillation period of coherence vs parameter theta
    plt.figure()
    plt.plot(thetas,periods)
    plt.xlabel('theta')
    plt.ylabel('dominant period')
    plt.savefig(f'{OUTPUT_DIR}period_vs_theta.png',dpi=300)

    # Plot 4: eigenphase vs theta
    plt.figure()
    plt.plot(thetas,eigenphases_grid)
    plt.xlabel('theta')
    plt.ylabel('eigenphases')
    plt.savefig(f'{OUTPUT_DIR}eigenphase_vs_theta.png',dpi=300)
    # """


def idx(a,b,n): return 4*a+2*b+n

def build_S_AN():
    S=np.zeros((8,8),complex)
    for a in [0,1]:
      for b in [0,1]:
        for n in [0,1]: S[idx(n,b,a),idx(a,b,n)]=1
    return S

def build_S_BN():
    S=np.zeros((8,8),complex)
    for a in [0,1]:
      for b in [0,1]:
        for n in [0,1]: S[idx(a,n,b),idx(a,b,n)]=1
    return S

#build the I8 array
I8 = np.eye(8,dtype=complex)
S_AN = build_S_AN()
S_BN = build_S_BN()

#define the U matrix: 
#   U_AN(theta) = cos(theta)I8 - i sin(theta)S_AN
#   U_BN(theta) = cos(theta)I8 - i sin(theta)S_BN
def U(theta,S): return np.cos(theta)*I8-1j*np.sin(theta)*S

#define the dU/D_theta matrix:
def dU_dtheta(theta, S): return -np.sin(theta)*I8 - 1j*np.cos(theta)*S

#define W matrix: W = U_AN * U_BN
def W(theta) -> np.ndarray: return U(theta,S_BN)@U(theta,S_AN)

#define dW/d_theta
# remember: given f(x) = g(x)h(x), then f'(x) = g'(x)h(x) + g(x)h'(x)
def dW_dtheta(theta) -> np.ndarray: return dU_dtheta(theta,S_BN)@U(theta,S_AN) + U(theta, S_BN)@dU_dtheta(theta, S_AN)

#define initial state psi0:
def psi0():
    p = np.zeros(8,dtype=complex)
    p[idx(0,0,0)] = 1/np.sqrt(2)
    p[idx(1,1,0)] = 1/np.sqrt(2)
    return p

# define partial trace over N
def partial_trace_N(rho):
    out = np.zeros((4,4),complex)
    for a in [0,1]:
      for b in [0,1]:
        row = 2*a + b
        for ap in [0,1]:
          for bp in [0,1]:
            col = 2*ap + bp
            out[row,col] = sum(rho[idx(a,b,n),idx(ap,bp,n)] for n in [0,1])
    return out

def partial_trace_N_new(rho_full):
    """Trace out qubit N from an 8x8 density matrix -> 4x4 rho_AB
    (basis order 00, 01, 10, 11)."""
    T = rho_full.reshape(4, 2, 4, 2)
    return np.einsum('injn->ij', T)

# coherence values |c_r| for running rmax cycles
def coherence_sequence(theta,rmax=200):
    wt = W(theta)
    state = psi0()
    vals=[]
    for r in range(1,rmax+1):
        state = wt@state
        rho = np.outer(state,state.conj())
        rhoAB = partial_trace_N(rho)
        vals.append(abs(rhoAB[0,3]))
    return np.array(vals)

# test leakage from the states |01> and |10>
def test_leakage(theta, rmax=200):
    wt = W(theta)
    state = psi0()
    leaks=[]
    for r in range(1,rmax+1):
        state = wt@state
        rho = np.outer(state,state.conj())
        rhoAB = partial_trace_N(rho)
        print(f"rhoAB: {rhoAB} \n rhoAB[0,3] {rhoAB[0,3]}")
        rhoAB_new = partial_trace_N_new(rho)
        print(f"\n rhoAB_new: {rhoAB_new} \n rhoAB_new[0,3] : {rhoAB_new[0,3]}")
        leak = (rhoAB[1,1] + rhoAB[2,2]).real
        leaks.append({"cycle_num": r, "leak": {leak}})
        df = pd.DataFrame(leaks)
    return df
   

# coherence values c_r for running rmax cycles and comparing to the 1- and 2-cycle formulas
def coherence_sequence_raw(theta,rmax=200):
    wt = W(theta)
    state = psi0()
    vals=[]
    for r in range(1,rmax+1):
        state = wt@state
        rho = np.outer(state,state.conj())
        rhoAB = partial_trace_N(rho)
        vals.append(rhoAB[0,3])
    return np.array(vals)


# define FFT spectrum of |c_r|
def fft_spectrum(x):
    x_mean = x - np.mean(x)
    freqs = np.fft.rfftfreq(len(x_mean),d=1.0)
    fft_vals = np.fft.rfft(x_mean)
    power_spectrum = np.abs(fft_vals)**2
    return freqs,power_spectrum


def track_eigenphases(thetas, W_func, dim=8):
    """
    Diagonalize W(theta) at each theta, and label eigenvalues so that
    label k tracks the SAME physical eigenvector across theta -- instead
    of trusting whatever order np.linalg.eig happens to return.

    How: at each step, compare every new eigenvector to every eigenvector
    from the previous step (via |<old|new>|, i.e. how similar their
    directions are), then greedily match each new one to its best-matching
    old label, most-confident match first.
    """
    n_theta = len(thetas)
    omega_grid = np.zeros((n_theta, dim))
    evecs_grid = np.zeros((n_theta, dim, dim), dtype=complex)

    # first theta: nothing to compare to yet, so just sort by value
    evals, evecs = np.linalg.eig(W_func(thetas[0]))
    omega = -np.angle(evals)
    order = np.argsort(omega)
    omega_grid[0] = omega[order]
    evecs_grid[0] = evecs[:, order]

    for i in range(1, n_theta):
        evals, evecs = np.linalg.eig(W_func(thetas[i]))
        omega = -np.angle(evals)

        # overlap[j, k] = how similar new eigenvector k is to
        # the PREVIOUS step's tracked eigenvector j
        overlap = np.abs(evecs_grid[i-1].conj().T @ evecs)

        # greedy best-match-first assignment
        pairs = sorted(
            ((overlap[j, k], j, k) for j in range(dim) for k in range(dim)),
            reverse=True
        )
        new_order = np.full(dim, -1)
        assigned_old, used_new = set(), set()
        for score, j, k in pairs:
            if j in assigned_old or k in used_new:
                continue
            new_order[j] = k
            assigned_old.add(j)
            used_new.add(k)
            if len(assigned_old) == dim:
                break

        omega_grid[i] = omega[new_order]
        evecs_grid[i] = evecs[:, new_order]

    return omega_grid

def refine_dominant_period(freqs, power_spectrum, prominence_ratio=0.1):
    """
    Find the dominant oscillation period in a power spectrum, robustly.

    - Ignores bin 0 (the DC / mean-level term -- not a real oscillation).
    - Only trusts a peak if it's genuinely PROMINENT: it must stick up by at
      least `prominence_ratio` times the spectrum's tallest value, not just
      be the tallest bit of flat background noise. Raise prominence_ratio
      to be stricter, lower it to be more lenient.
    - Once a real peak is confirmed, refines its exact location with a
      3-point parabolic fit, so the answer isn't limited to the raw bin
      spacing.

    Returns (period, is_reliable). If nothing qualifies as a real peak,
    period is np.nan and is_reliable is False.
    """
    spectrum = power_spectrum[1:]      # drop the DC bin
    freqs_ac = freqs[1:]

    min_prominence = prominence_ratio * np.max(spectrum)
    peak_indices, _ = find_peaks(spectrum, prominence=min_prominence)

    if len(peak_indices) == 0:
        return np.nan, False

    # take the tallest peak that passed the prominence bar
    best = peak_indices[np.argmax(spectrum[peak_indices])]

    # parabolic interpolation using the peak and its two neighbors
    if 0 < best < len(spectrum) - 1:
        y_minus, y0, y_plus = spectrum[best-1], spectrum[best], spectrum[best+1]
        denom = y_minus - 2*y0 + y_plus
        delta = 0.5 * (y_minus - y_plus) / denom if denom != 0 else 0.0
        delta = np.clip(delta, -0.5, 0.5)   # keep the correction sane
    else:
        delta = 0.0   # peak sits at the very edge, can't interpolate

    bin_spacing = freqs_ac[1] - freqs_ac[0]
    refined_freq = freqs_ac[best] + delta * bin_spacing
    if refined_freq <= 0:
        return np.nan, False

    return 1.0 / refined_freq, True

main()