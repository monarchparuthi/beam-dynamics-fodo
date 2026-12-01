"""Reference particle kinematics and magnetic rigidity.

The normalised quadrupole strength is k = qG/p0 = G/(B rho), so for a fixed
field gradient the focusing gets weaker as the momentum increases. This module
converts between kinetic energy, momentum, rigidity and focusing strength.
"""

from dataclasses import dataclass

import numpy as np

C_LIGHT = 299_792_458.0  # m/s
E_CHARGE = 1.602_176_634e-19  # C
PROTON_MASS_MEV = 938.272_088_16  # MeV/c^2
ELECTRON_MASS_MEV = 0.510_998_950_00  # MeV/c^2

SPECIES = {
    "proton": (PROTON_MASS_MEV, +1),
    "electron": (ELECTRON_MASS_MEV, -1),
}


@dataclass(frozen=True)
class ReferenceParticle:
    """Reference (design) particle of the beam.

    Parameters
    ----------
    kinetic_energy_MeV : kinetic energy T in MeV.
    species : "proton" or "electron" (or supply mass/charge explicitly).
    """

    kinetic_energy_MeV: float = 100.0
    species: str = "proton"

    @property
    def mass_MeV(self) -> float:
        return SPECIES[self.species][0]

    @property
    def charge_number(self) -> int:
        return SPECIES[self.species][1]

    @property
    def total_energy_MeV(self) -> float:
        return self.kinetic_energy_MeV + self.mass_MeV

    @property
    def gamma(self) -> float:
        return self.total_energy_MeV / self.mass_MeV

    @property
    def beta(self) -> float:
        return np.sqrt(1.0 - 1.0 / self.gamma**2)

    @property
    def beta_gamma(self) -> float:
        return self.beta * self.gamma

    @property
    def momentum_MeV_c(self) -> float:
        """p c in MeV:  pc = sqrt(T^2 + 2 T m c^2)."""
        T, m = self.kinetic_energy_MeV, self.mass_MeV
        return np.sqrt(T * T + 2.0 * T * m)

    @property
    def rigidity_Tm(self) -> float:
        """Magnetic rigidity B*rho = p/(|q|) in T*m.  B rho[T m] = pc[GeV]/0.299792458."""
        return self.momentum_MeV_c * 1e6 / (C_LIGHT * abs(self.charge_number))

    def k_from_gradient(self, gradient_T_per_m: float) -> float:
        """Normalised strength k = G / (B rho) in m^-2."""
        return gradient_T_per_m / self.rigidity_Tm

    def gradient_from_k(self, k: float) -> float:
        """Field gradient G = k * (B rho) in T/m."""
        return k * self.rigidity_Tm

    def geometric_emittance(self, normalized_emittance: float) -> float:
        """eps_geo = eps_n / (beta*gamma)  (adiabatic damping)."""
        return normalized_emittance / self.beta_gamma

    def summary(self) -> str:
        return (
            f"{self.species} T = {self.kinetic_energy_MeV:.3f} MeV | "
            f"gamma = {self.gamma:.5f} | beta = {self.beta:.5f} | "
            f"pc = {self.momentum_MeV_c:.3f} MeV | B*rho = {self.rigidity_Tm:.4f} T m"
        )
