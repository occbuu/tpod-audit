"""Train-only linear completion adapted from Model_GeneToxi/scripts/conditional_curve.py."""
import numpy as np


class ConditionalCurveModel:
    """Probe-wise ridge conditioning with whole-chemical residual resampling."""

    def fit(self, wells, ridge=0.15):
        self.curves = wells.mean(axis=2)
        self.center = self.curves.mean(axis=0)
        self.residuals = self.curves - self.center
        self.offsets = wells - self.curves[:, :, None, :]
        self.cov = np.einsum("ndp,nep->pde", self.residuals, self.residuals) / (len(wells)-1)
        self.ridge = ridge
        return self

    def condition(self, inputs, observed, targets):
        # Only context values enter the conditional location.
        cross = self.cov[:, observed][:, :, targets]
        context_cov = self.cov[:, observed][:, :, observed].copy()
        diagonal = np.arange(len(observed))
        context_cov[:, diagonal, diagonal] += self.ridge * np.maximum(
            self.cov.diagonal(axis1=1, axis2=2).mean(axis=1), 1e-6
        )[:, None] + 1e-7
        weights = np.linalg.solve(context_cov, cross)
        def adjust(delta):
            return np.einsum("nop,pot->ntp", delta, weights)
        location = self.center[targets] + adjust(inputs-self.center[observed])
        errors = self.residuals[:, targets] - adjust(self.residuals[:, observed])
        return location, errors

    def condition_cross_probe(self, inputs, observed, targets, kernel_reg=1.0):
        """Probe-wise ridge location + cross-probe kernel ridge residual correction.

        Returns:
          hybrid_location: (N, |targets|, P) conditional expectation of 3-rep mean curves
          loo_errors:      (N_train, |targets|, P) exact LOO 3-rep-mean curve residuals
          base_location:   (N, |targets|, P) probe-wise ridge location before cross-probe step
          base_errors:     (N_train, |targets|, P) probe-wise residuals
        """
        location, residual = self.condition(inputs, observed, targets)
        training_inputs = self.curves[:, observed]
        scale = np.maximum(training_inputs.std(axis=0), 0.05)
        x = ((training_inputs - self.center[observed]) / scale).reshape(len(self.curves), -1)
        q = ((inputs - self.center[observed]) / scale).reshape(len(inputs), -1)
        kernel = (x @ x.T) / x.shape[1]
        kernel.flat[::len(self.curves) + 1] += kernel_reg
        inverse = np.linalg.inv(kernel)
        error_matrix = residual.reshape(len(self.curves), -1)
        coefficients = inverse @ error_matrix
        hybrid = location + (((q @ x.T) / x.shape[1]) @ coefficients).reshape(location.shape)
        loo_errors = (coefficients / np.diag(inverse)[:, None]).reshape(residual.shape)
        return hybrid.astype(np.float32), loo_errors.astype(np.float32), location.astype(np.float32), residual.astype(np.float32)

    @staticmethod
    def sample_mean_curves(location, loo_errors, nsample, rng):
        """Sample whole-chemical 3-replicate-mean curves preserving cross-dose & cross-probe covariance.

        location:   (N, |targets|, P) or (|targets|, P)
        loo_errors: (N_train, |targets|, P) empirical LOO residuals on 3-replicate means
        Returns:    (N, nsample, |targets|, P) or (nsample, |targets|, P)
        """
        single = location.ndim == 2
        loc = location[None] if single else location
        n_chem = len(loc)
        donors = rng.integers(len(loo_errors), size=(n_chem, nsample))
        draws = loc[:, None, :, :] + loo_errors[donors]
        return draws[0] if single else draws

