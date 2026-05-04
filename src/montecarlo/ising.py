import numpy as np
import math
import networkx as nx
from montecarlo.bitstring import BitString


class IsingHamiltonian:
    def __init__(self, G: nx.Graph, J: float = 1.0):
        self.G = G
        self.J = J
        self.N = G.number_of_nodes()      
        self.mu = np.zeros(self.N)

    def set_mu(self, mu: np.ndarray):
        self.mu = mu

    def energy(self, bs: BitString) -> float:
        E = 0.0
        G = self.G

        # Pairwise interactions
        for i, j in G.edges:
            w = G.edges[i, j]['weight']
            s_i = 2 * bs.config[i] - 1
            s_j = 2 * bs.config[j] - 1
            E += w * s_i * s_j

    # External field term
        for i in range(self.N):
            s_i = 2 * bs.config[i] - 1
            E += self.mu[i] * s_i

        return E


    def compute_average_values(self, T: float):
        """
        Exact enumeration of all 2^N configurations:

        Z  = sum_c exp(-E(c)/T)
        <E>  = sum_c E(c)  exp(-E(c)/T) / Z
        <M>  = sum_c M(c)  exp(-E(c)/T) / Z
        HC   = ( <E^2> - <E>^2 ) / T^2
        MS   = ( <M^2> - <M>^2 ) / T
        """
        if T <= 0:
            raise ValueError("Temperature T must be positive.")

        N = self.G.number_of_nodes()
        bs = BitString(N)

        Z  = 0.0
        E_ave  = 0.0
        M_ave  = 0.0
        E2_ave = 0.0
        M2_ave = 0.0

        for i in range(2**N):
            bs.set_integer_config(i)

            E_c = self.energy(bs)

            # magnetization: sum s_i
            M_c = 0
            for k in range(N):
                s_k = 2 * bs.config[k] - 1
                M_c += s_k

            w = math.exp(-E_c / T)

            Z      += w
            E_ave  += E_c      * w
            M_ave  += M_c      * w
            E2_ave += (E_c**2) * w
            M2_ave += (M_c**2) * w

        E_ave  /= Z
        M_ave  /= Z
        E2_ave /= Z
        M2_ave /= Z

        HC = (E2_ave - E_ave**2) / (T**2)
        MS = (M2_ave - M_ave**2) / T

        return E_ave, M_ave, HC, MS