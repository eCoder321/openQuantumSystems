import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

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
I8 = np.eye(8,dtype=complex)
S_AN, S_BN = build_S_AN(), build_S_BN()
def U(theta,S): return np.cos(theta)*I8-1j*np.sin(theta)*S
def W(theta): return U(theta,S_BN)@U(theta,S_AN)
def psi0():
    p = np.zeros(8,dtype=complex)
    p[idx(0,0,0)] = 1/np.sqrt(2); p[idx(1,1,0)] = 1/np.sqrt(2)
    return p
def partial_trace_N(rho):
    out = np.zeros((4,4),complex)
    for a in [0,1]:
      for b in [0,1]:
        row = 2*a+b
        for ap in [0,1]:
          for bp in [0,1]:
            col = 2*ap+bp
            out[row,col] = sum(rho[idx(a,b,n),idx(ap,bp,n)] for n in [0,1])
    return out

# ---- three versions of each quantity ----
def paper_qfi(c_r):                     return 4*np.abs(c_r)**2            # Eq. 52/65, literal
def paper_qfi_self_consistent(c_r):     return 4*np.abs(2*c_r)**2          # c = 2*c_r -> 16 c_r^2
def paper_negativity(c_r):              return np.abs(c_r)/2               # Eq. 58, literal
def paper_negativity_self_consistent(c_r): return np.abs(c_r)              # c = 2*c_r -> |c_r|

Jz = np.diag([1,0,0,-1]).astype(complex)
def qfi_exact(rho, G, tol=1e-12):
    lam, vecs = np.linalg.eigh(rho)
    G_mat = vecs.conj().T @ G @ vecs
    dim = len(lam)
    F = 0.0
    for a in range(dim):
        for b in range(dim):
            denom = lam[a]+lam[b]
            if denom > tol:
                F += 2*(lam[a]-lam[b])**2/denom * np.abs(G_mat[a,b])**2
    return F.real
def negativity_exact(rho):
    T = rho.reshape(2,2,2,2)
    rho_pt = T.transpose(0,3,2,1).reshape(4,4)
    eigs = np.linalg.eigvalsh(rho_pt)
    return np.sum(np.abs(eigs[eigs<0]))

theta = np.pi/4
r_max = 60
wt = W(theta); state = psi0()

r_vals, q_paper, q_sc, q_exact, n_paper, n_sc, n_exact = [], [], [], [], [], [], []
for r in range(1, r_max+1):
    state = wt @ state
    rho_full = np.outer(state, state.conj())
    rho_AB = partial_trace_N(rho_full)
    c_r = rho_AB[0,3]

    r_vals.append(r)
    q_paper.append(paper_qfi(c_r))
    q_sc.append(paper_qfi_self_consistent(c_r))
    q_exact.append(qfi_exact(rho_AB, Jz))
    n_paper.append(paper_negativity(c_r))
    n_sc.append(paper_negativity_self_consistent(c_r))
    n_exact.append(negativity_exact(rho_AB))

r_vals = np.array(r_vals)

# ---- Plot 1: QFI, three-way ----
fig1, ax1 = plt.subplots(figsize=(9,5))
ax1.plot(r_vals, q_paper, color='tab:green', label=r"paper's actual: $4c_r^2$ (Eq. 52/65, literal)")
ax1.plot(r_vals, q_sc,    color='tab:blue',  label=r"self-consistent: $16c_r^2$")
ax1.plot(r_vals, q_exact, color='tab:red',   label='exact QFI (true rho_AB)')
ax1.set_xlabel('cycle r'); ax1.set_ylabel('QFI')
ax1.set_title(r'QFI: paper (literal) vs self-consistent vs exact, at $\theta=\pi/4$')
ax1.legend()
fig1.tight_layout()
fig1.savefig('qfi_three_way.png', dpi=150)

# ---- Plot 2: Negativity, three-way ----
fig2, ax2 = plt.subplots(figsize=(9,5))
ax2.plot(r_vals, n_paper, color='tab:green', label=r"paper's actual: $|c_r|/2$ (Eq. 58, literal)")
ax2.plot(r_vals, n_sc,    color='tab:blue',  label=r"self-consistent: $|c_r|$")
ax2.plot(r_vals, n_exact, color='tab:red',   label='exact negativity (true rho_AB)')
ax2.set_xlabel('cycle r'); ax2.set_ylabel('Negativity')
ax2.set_title(r'Negativity: paper (literal) vs self-consistent vs exact, at $\theta=\pi/4$')
ax2.legend()
fig2.tight_layout()
fig2.savefig('negativity_three_way.png', dpi=150)

print("done")