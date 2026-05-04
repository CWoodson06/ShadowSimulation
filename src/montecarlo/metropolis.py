import numpy as np
import math
from montecarlo.bitstring import BitString
from montecarlo.ising import IsingHamiltonian

class MetropolisSampler:
    def __init__(self, hamiltonian: IsingHamiltonian):
        self.hamiltonian = hamiltonian

    def run(self, T: float, n_samples: int, n_burn: int = 0):
        """
        Perform Metropolis sampling for the Ising model.
        Returns arrays of energies and magnetizations.
        """

        # Number of spins from the graph, NOT from ham.J
        N = self.hamiltonian.G.number_of_nodes()

        # Initialize configuration
        bs = BitString(N)
        E = self.hamiltonian.energy(bs)

        E_list = []
        M_list = []

        total_steps = n_burn + n_samples

        for step in range(total_steps):

            # One Monte Carlo sweep
            for n in range(N):

                # Propose flip
                bs.config[n] = 1 - bs.config[n]
                E_new = self.hamiltonian.energy(bs)
                dE = E_new - E

                # Accept / reject
                if dE <= 0 or np.random.rand() < math.exp(-dE / T):
                    E = E_new
                else:
                    bs.config[n] = 1 - bs.config[n]

            # Record after burn-in
            if step >= n_burn:
                M = bs.on() - bs.off()
                E_list.append(E)
                M_list.append(M)

        return np.array(E_list), np.array(M_list)
