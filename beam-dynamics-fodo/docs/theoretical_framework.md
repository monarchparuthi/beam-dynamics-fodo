# Theoretical framework

This note derives every equation the code implements. Section numbers match the
project brief (§4) and the technical report (§2).

## 1. From the Lorentz force to Hill's equation

A particle of charge $q$ and momentum $\mathbf p$ in a static magnetic field obeys

$$\frac{d\mathbf p}{dt} = q\,\mathbf v\times\mathbf B .$$

A magnetic field does no work, so $|\mathbf p|$ and $\gamma$ are constant. Using the
path length along the reference trajectory, $ds = v_z\,dt$, and $\mathbf v = \mathbf p/(\gamma m)$,

$$\frac{d\mathbf p}{ds} = \frac{q}{p_z}\,(\mathbf p\times\mathbf B),\qquad
\frac{dx}{ds} = \frac{p_x}{p_z},\qquad \frac{dy}{ds}=\frac{p_y}{p_z}. \tag{1}$$

Eq. (1) is **exact**; `src/particle_tracking.py::track_lorentz` integrates it directly.

An ideal quadrupole with gradient $G = \partial B_y/\partial x = \partial B_x/\partial y$
has $\mathbf B = G\,(y,\,x,\,0)$ (curl-free and divergence-free). For a particle moving
mainly along $z$:

$$\frac{dp_x}{ds} = -\frac{q}{p_z}\,p_z B_y = -qG\,x,\qquad
\frac{dp_y}{ds} = +qG\,y .$$

**Paraxial approximation**: $p_z \simeq p_0$, $x' = p_x/p_z \simeq p_x/p_0$. Dividing by $p_0$:

$$x'' + k\,x = 0,\qquad y'' - k\,y = 0,\qquad k = \frac{qG}{p_0} = \frac{G}{B\rho}. \tag{2}$$

$B\rho = p_0/q$ is the magnetic rigidity; for protons $B\rho\,[\mathrm{T\,m}] = p c\,[\mathrm{GeV}]/0.299792458$.
Along a lattice the coefficients are piecewise constant, giving Hill's equations

$$x'' + K_x(s)\,x = 0,\qquad y'' + K_y(s)\,y = 0,\qquad K_x = -K_y = k(s).$$

Note that $dp_x/ds = -qGx$ holds exactly in a hard-edge quadrupole with a straight
reference orbit ($p_z$ cancels). The only approximation is therefore kinematic,
$x' = p_x/p_z = (p_x/p_0)\,[1 + \tfrac12(x'^2+y'^2) + \dots]$: the neglected terms are
third order in amplitude. They are *measured* in this project by comparing Eq. (1)
with Eq. (2) (`results/figures/fig08_solver_agreement`). Fringe fields (which the hard-edge model omits and
which are needed to satisfy $\nabla\times\mathbf B = 0$ at the magnet ends) are
outside the scope.

Off-momentum particles, $p = p_0(1+\delta)$, see $k/(1+\delta)$: the linear chromatic effect.

## 2. Transfer matrices

For constant $K$ over length $L$ the general solution of $u'' + Ku = 0$ is linear in the
initial conditions, $\mathbf u(L) = M\,\mathbf u(0)$ with $\mathbf u = (u, u')^T$:

| element | $M$ |
|---|---|
| drift ($K=0$) | $\begin{pmatrix}1 & L\\ 0 & 1\end{pmatrix}$ |
| focusing ($K=k>0$), $\phi=\sqrt{k}L$ | $\begin{pmatrix}\cos\phi & \sin\phi/\sqrt k\\ -\sqrt k\sin\phi & \cos\phi\end{pmatrix}$ |
| defocusing ($K=-k<0$) | $\begin{pmatrix}\cosh\phi & \sinh\phi/\sqrt k\\ \sqrt k\sinh\phi & \cosh\phi\end{pmatrix}$ |
| thin lens (limit $L\to0$, $kL=1/f$) | $\begin{pmatrix}1 & 0\\ -1/f & 1\end{pmatrix}$ |

The columns are the cosine-like ($C$) and sine-like ($S$) solutions; their Wronskian
$CS'-SC'$ is constant and equals 1, so **$\det M = 1$**. In 2-D this is the symplectic
condition $M^TJM=J$; for the uncoupled 4×4 map it holds block by block.

A beamline traversed in the order $E_1,E_2,\dots,E_n$ has $M = M_n\cdots M_2M_1$. For the
FODO cell of the brief (QF → O → QD → O):

$$M_\text{cell} = M_{O_2}\,M_{QD}\,M_{O_1}\,M_{QF}.$$

The product is order-dependent, but its **trace is invariant under cyclic permutation**,
so the phase advance does not depend on where the period starts, whereas the Twiss
parameters at the period boundary do.

## 3. Stability and phase advance

For a periodic lattice the motion after $n$ periods is $M^n\mathbf u_0$. With
$\det M=1$ the eigenvalues satisfy $\lambda^2 - \mathrm{Tr}(M)\lambda + 1 = 0$:

* $|\mathrm{Tr}M|<2$: $\lambda = e^{\pm i\mu}$, $\cos\mu = \tfrac12\mathrm{Tr}M$ → bounded oscillation (stable);
* $|\mathrm{Tr}M|>2$: real eigenvalues, one with $|\lambda|>1$ → exponential growth.

$\mu$ is the **betatron phase advance per cell**. The tune of $N$ cells is $Q = N\mu/2\pi$.

**Thin-lens FODO** (equal $|f|$, symmetric spacing, cell length $L_c$):
$\sin(\mu/2) = L_c/(4f)$, so stability requires $f > L_c/4$. With lens powers
$a=1/f_F$, $b=-1/f_D$ and drifts $d_1,d_2$:

$$\mathrm{Tr}M = 2 - (a+b)(d_1+d_2) + ab\,d_1d_2 \;\xrightarrow{f_F=f_D=f}\; 2 - \frac{d_1d_2}{f^2},$$

so at fixed total drift the focusing is strongest for $d_1=d_2$ (`fig13_lattice_sweep`, panel d).

## 4. Twiss (Courant–Snyder) parameters

Any stable $M$ with $\det M = 1$ can be written

$$M = I\cos\mu + \begin{pmatrix}\alpha & \beta\\ -\gamma & -\alpha\end{pmatrix}\sin\mu,
\qquad \beta\gamma - \alpha^2 = 1,$$

giving the periodic (matched) solution

$$\beta = \frac{M_{12}}{\sin\mu},\quad \alpha=\frac{M_{11}-M_{22}}{2\sin\mu},\quad \gamma = \frac{1+\alpha^2}{\beta}.$$

The branch of $\mu\in(0,2\pi)$ is fixed by $\beta>0$, i.e. $\mathrm{sign}(\sin\mu)=\mathrm{sign}(M_{12})$.

The solution of Hill's equation is $u(s) = \sqrt{2J\beta(s)}\cos(\psi(s)+\psi_0)$ with
$\psi' = 1/\beta$, and the **Courant–Snyder invariant**

$$2J = \gamma u^2 + 2\alpha u u' + \beta u'^2$$

is conserved for each particle. Beta functions are propagated with the beam matrix:

$$\Sigma = \epsilon\begin{pmatrix}\beta & -\alpha\\ -\alpha & \gamma\end{pmatrix},\qquad
\Sigma_\text{out} = M\Sigma_\text{in}M^T ,$$

and the phase advance through an element is $\Delta\psi = \arctan\!\big[M_{12}/(\beta_0M_{11}-\alpha_0M_{12})\big]$.

## 5. Emittance

For an ensemble, $\epsilon_\text{rms} = \sqrt{\langle u^2\rangle\langle u'^2\rangle - \langle uu'\rangle^2} = \sqrt{\det\Sigma}$
(centred moments). Because $\det(M\Sigma M^T) = \det\Sigma$, the rms emittance is an **exact
invariant** of any linear symplectic, uncoupled map — for matched *and* mismatched beams.
It is a *statistical* statement; it changes only if (i) the map is not linear (e.g. the
exact Eq. (1)), (ii) different particles see different maps (chromaticity) *and* the beam
is mismatched, or (iii) the map is not symplectic (numerical error, damping, acceleration).

* Matched Gaussian beam: $\mathbf X\sim\mathcal N(0,\Sigma)$; $J/\epsilon \sim \chi^2_2$, so a fraction $1-e^{-n^2/2}$ lies inside the $n\sigma$ ellipse.
* Normalised emittance $\epsilon_n = \beta_r\gamma_r\,\epsilon$ is invariant under acceleration; at fixed $\epsilon_n$, $\epsilon \propto 1/p$.
* Mismatch: a beam with Twiss $(\beta_1,\alpha_1)$ in a lattice with $(\beta_0,\alpha_0)$ filaments to
  $\epsilon_\infty = B_\text{mag}\,\epsilon$ with $B_\text{mag} = \tfrac12(\beta_0\gamma_1 - 2\alpha_0\alpha_1 + \gamma_0\beta_1)\ge1$.
* Natural chromaticity: $\xi = dQ/d\delta = -\frac{1}{4\pi}\oint\beta(s)K(s)\,ds$ (first-order perturbation theory),
  checked here against an exact finite difference of the cell matrix.
