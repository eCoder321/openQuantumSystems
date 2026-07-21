from importlib.metadata import files
import numpy as np
import matplotlib.pyplot as plt

def main():
    theta = np.pi/4
    R_MAX = 200
    x = coherence_sequence(theta,R_MAX)
    np.savetxt('coherence_sequence.csv', x, delimiter=',')
    print('|c1|=',x[0],' | expected',0.25)
    print('|c2|=',x[1],' | expected', np.sqrt(5)/8)
    plt.figure()
    plt.plot(np.arange(1,R_MAX+1),x)
    plt.xlabel('r')
    plt.ylabel('|c_r|')
    plt.savefig('fig1_cr_coherence_pi_over_4.png',dpi=300)

    # compute FFT spectrum of |c_r|
    f,p = fft_spectrum(x)
    print("\n frequencies_pi_over_4: ", f, "\n power_spectrum_pi_over_4: ", p)
    plt.figure()
    plt.plot(f[1:],p[1:])
    plt.xlabel('frequency')
    plt.ylabel('power')
    plt.savefig('fig2_fft_cr_pi_over_4.png',dpi=300)
    
    # theta sweep. compute the coherence sequence, FFT, and eigenphases for various theta values
    thetas = np.linspace(0.001,np.pi/2-0.001,200)
    coherence_sequences=[]
    periods=[]
    fft_power_spectrum_grid=[]
    eigenphases_grid=[]
    for th in thetas:
        # compute the coherence sequence for the current coupling parameter theta
        coherence_sequence_i = coherence_sequence(th,R_MAX)
        coherence_sequences.append(coherence_sequence_i)
        
        # compute the FFT of coherence to find the dominant frequencies/periods
        freqs,power_spectrum = fft_spectrum(coherence_sequence_i)
        fft_power_spectrum_grid.append(power_spectrum)
        dominant_frequency_index = np.argmax(power_spectrum[1:])+1
        periods.append(1/freqs[dominant_frequency_index])

        #compute the eigenvalues of W_theta
        w_theta = W(th)
        evals, evecs = np.linalg.eig(w_theta)
        omega = -np.angle(evals)
        eigenphases_grid.append(omega)

    coherence_sequences = np.array(coherence_sequences)
    fft_power_spectrum_grid = np.array(fft_power_spectrum_grid)
    eigenphases_grid = np.array(eigenphases_grid)
    
    # Plot 1: Heatmap of coherence (|c_r|) vs cycle number (r) and parameter (theta)
    plt.figure()
    plt.imshow(coherence_sequences,origin='lower',aspect='auto',extent=[1,R_MAX,thetas[0],thetas[-1]])
    plt.colorbar(label='|c_r|')
    plt.xlabel('r')
    plt.ylabel('theta')
    plt.savefig('cr_coherence_vs_r_theta.png',dpi=300)
    
    # Plot 2: Heatmap of FFT power vs frequency and parameter theta
    plt.figure()
    plt.imshow(fft_power_spectrum_grid,origin='lower',aspect='auto',extent=[freqs[0],freqs[-1],thetas[0],thetas[-1]])
    plt.colorbar(label='FFT Power')
    plt.xlabel('frequency')
    plt.ylabel('theta')
    plt.savefig('fft_power_spectrum_vs_frequency_theta.png',dpi=300)
    
    # Plot 3: Dominant oscillation period of coherence vs parameter theta
    plt.figure()
    plt.plot(thetas,periods)
    plt.xlabel('theta')
    plt.ylabel('dominant period')
    plt.savefig('period_vs_theta.png',dpi=300)

    # Plot 4: eigenphase vs theta
    plt.figure()
    plt.plot(thetas,eigenphases_grid)
    plt.xlabel('theta')
    plt.ylabel('eigenphases')
    plt.savefig('eigenphase_vs_theta.png',dpi=300)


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
def U(theta,S): return np.cos(theta)*I8-1j*np.sin(theta)*S

#define W matrix: W = U_AN * U_BN
def W(theta): return U(theta,S_BN)@U(theta,S_AN)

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

# define FFT spectrum of |c_r|
def fft_spectrum(x):
    x_mean = x - np.mean(x)
    freqs = np.fft.rfftfreq(len(x_mean),d=1.0)
    fft_vals = np.fft.rfft(x_mean)
    power_spectrum = np.abs(fft_vals)**2
    return freqs,power_spectrum


main()