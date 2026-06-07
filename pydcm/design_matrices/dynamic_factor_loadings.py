import numpy as np


class DynamicFactorLoadingsModelMatrixBuilder:
    def __init__(self, n, p_top, p_bottom):
        self.n = n
        self.p_top = p_top
        self.p_bottom = p_bottom
        self.p = self.p_top + self.p_bottom
        self.m_unit = self.p_bottom
        self.n_lmbdas_top = self.m_unit if self.p_top > 0 else 0
        self.n_lmbdas_bottom = self.m_unit #+ (self.m_unit-1)#* self.m_unit
        self.n_lmbdas = self.n_lmbdas_top + self.n_lmbdas_bottom
        self.m_consts = self.p if self.p_top > 0 else 0
        self.m_tot = self.m_unit + self.m_consts

    def _n_lmbdas(self):
        return self.n_lmbdas

    def _n_pos_lmbdas(self):
        return self.p_bottom

    def _m_states(self):
        return self.m_tot

    def _m_unit_states(self):
        return self.m_unit

    def _m_constants(self):
        return self.m_consts

    @staticmethod
    def column_wise_stack(A, B):
        n, cols_A = A.shape
        n, cols_B = B.shape
        tot_cols = cols_A + cols_B
        A_tmp = np.concatenate((A, np.zeros((n, cols_B))), axis=1).reshape(n, tot_cols, 1)
        B_tmp = np.concatenate((np.zeros((n, cols_A)), B), axis=1).reshape(n, tot_cols, 1)
        return np.concatenate((A_tmp, B_tmp), axis=2)

    @staticmethod
    def row_wise_stack(A, B):
        n, cols_A = A.shape
        n, cols_B = B.shape
        return np.concatenate((A.reshape(n, cols_A, 1), B.reshape(n, cols_B, 1)), axis=1)

    @staticmethod
    def add_zeros(A, p, below=True):
        n, p_A = A.shape
        A_tmp = np.concatenate((A, np.zeros((p, p_A))), axis=0) if below else np.concatenate((np.zeros((n, p)), A), axis=1)
        n, p = A_tmp.shape
        return A_tmp.reshape(n,p)

    def accept_lmbdas(self):
        # lmbda1, lmbda2, lmbda3 = self.lmbdas.flatten()
        # accept = True if (lmbda1 < lmbda2) and (lmbda1 < lmbda3) else False
        # return accept
        return True

    def make_design_matrix(self, lmbdas: np.array):
        Ztop = lmbdas.flatten()[:self.n_lmbdas_top].reshape(1, self.n_lmbdas_top)
        Ztop = Ztop * np.ones((self.p_top, self.m_unit)) if self.p_top > 0 else Ztop
        # Zbottom_diag = np.diag(lmbdas.flatten()[-self.m_unit:])
        lmbdas_bottom = lmbdas.flatten()[self.n_lmbdas_top:]
        Zbottom = np.diag(np.ones(self.p_bottom-1), k=1)
        Zbottom[:, 0] = 1.
        Zbottom[-1, 1:] = - 1.
        for i in range(self.m_unit):
            Zbottom[:, i] *= lmbdas_bottom[i]

        # lmbdas_tmp = lmbdas.flatten()[self.n_lmbdas_top:self.n_lmbdas_top + (self.m_unit-1)]
        # lmbdas_tmp = np.concatenate((lmbdas_tmp, np.zeros(1)))
        # Zbottom_diag_flipped = np.fliplr(np.diag(lmbdas_tmp))
        # Zbottom = Zbottom_diag + Zbottom_diag_flipped



        Z = np.concatenate((Ztop, Zbottom), axis=0) if self.p_top > 0 else Zbottom
        # Z = Zbottom1.copy()
        Z = np.concatenate((Z, np.eye(self.p)), axis=1) if self.p_top > 0 else Z
        # Z = np.concatenate((self.add_zeros(np.ones((self.p_top,1)), self.p_bottom, below=True), Z), axis=1) if self.p_top > 0 else Z
        return np.kron(np.ones((self.n,1)), Z).reshape(self.n, self.p, self.m_tot)


# p_top = 1
# p_bottom = 2
# design = DynamicFactorLoadingsModelMatrixBuilder(10, p_top, p_bottom)
# Z = design.make_design_matrix(np.random.normal(size=(design._n_lmbdas(),1)))

