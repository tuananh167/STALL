import torch


class WhiteningTransform:
    def __init__(self, data=None, whitening_matrix=None, mean=None, n_components=None):
        # If data is numpy array, convert to torch tensor
        if data is not None and not isinstance(data, torch.Tensor):
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            data = torch.tensor(data, dtype=torch.float32, device=device)

        self.n_components = n_components
        self.fitted = False
        self.truncated_ = False
        self.used_components_ = None
        self.fit(data)
        self.fitted = True

    def to(self, device):
        """Move the instance to the specified device."""
        self.mean_ = self.mean_.to(device)
        self.whitening_matrix_ = self.whitening_matrix_.to(device)
        if hasattr(self, 'eigenvalues_'):
            self.eigenvalues_ = self.eigenvalues_.to(device)
        if hasattr(self, 'eigenvectors_'):
            self.eigenvectors_ = self.eigenvectors_.to(device)
        return self

    def fit(self, X):
        if self.fitted:
            raise ValueError("Instance is already fitted.")
        if not isinstance(X, torch.Tensor):
            raise TypeError("`X` must be a torch.Tensor")

        N, D = X.shape
        orig_dtype = X.dtype
        X64 = X.to(torch.float64)
        mean64 = X64.mean(dim=0)
        X_c = X64 - mean64

        if N > 1:
            cov = (X_c.T @ X_c) / (N - 1)
        else:
            cov = torch.zeros((D, D), dtype=torch.float64, device=X.device)
        cov = 0.5 * (cov + cov.T)

        eigenvalues_complex, eigenvectors_complex = torch.linalg.eigh(cov)

        eigenvalues = eigenvalues_complex.real
        eigenvectors = eigenvectors_complex.real
        idx = torch.argsort(eigenvalues, descending=True)
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        max_rank = max(min(N - 1, D), 0)
        self.truncated_ = max_rank < D
        eigenvalues = eigenvalues[:max_rank]
        eigenvectors = eigenvectors[:, :max_rank]

        if self.n_components is not None:
            r = min(self.n_components, max_rank)
            eigenvalues = eigenvalues[:r]
            eigenvectors = eigenvectors[:, :r]
        else:
            r = max_rank

        # Filter out invalid / numerical-noise eigenvalues using relative tolerance
        if eigenvalues.numel() == 0 or eigenvalues[0] <= 0:
            raise ValueError("All eigenvalues are too small or non-positive.")

        valid_mask = eigenvalues > (1e-6 * eigenvalues[0])
        if not torch.any(valid_mask):
            raise ValueError("All eigenvalues are too small or non-positive.")

        # Keep only stable eigenvectors/values
        eigenvalues = eigenvalues[valid_mask]
        eigenvectors = eigenvectors[:, valid_mask]
        self.used_components_ = int(eigenvalues.shape[0])

        diag_mat = torch.diag(1.0 / torch.sqrt(eigenvalues + 1e-5))
        whitening_matrix = eigenvectors @ diag_mat

        self.mean_ = mean64.to(orig_dtype)
        self.eigenvalues_ = eigenvalues.to(orig_dtype)
        self.eigenvectors_ = eigenvectors.to(orig_dtype)
        self.whitening_matrix_ = whitening_matrix.to(orig_dtype)

    def transform_numpy(self, X):
        if not isinstance(X, torch.Tensor):
            X = torch.tensor(X, dtype=torch.float32,device=self.mean_.device)
        return self.transform(X).numpy()

    def transform(self, X):
        if not self.fitted:
            raise ValueError("Call fit first")
        device = self.mean_.device
        X = X.to(device)
        X_centered = X - self.mean_
        return X_centered @ self.whitening_matrix_

    def get_eigenvalues(self):
        """
        Get the eigenvalues used in the whitening transformation.
        
        Returns:
            torch.Tensor: Eigenvalues in descending order Shape: (d,)
                         where d is the number of used components.
        
        Raises:
            ValueError: If the transform has not been fitted yet.
        """
        if not self.fitted:
            raise ValueError("Transform must be fitted before accessing eigenvalues")
        return self.eigenvalues_

    def get_eigenvectors(self):
        """
        Get the eigenvectors used in the whitening transformation.
        
        Returns:
            torch.Tensor: Eigenvectors in descending order.
                          Shape: (D, d)
                          where d is the number of used components.
        
        Raises:
            ValueError: If the transform has not been fitted yet.
        """
        if not self.fitted:
            raise ValueError("Transform must be fitted before accessing eigenvectors")
        return self.eigenvectors_

    def truncation_info(self):
        """
        Returns:
            truncated (bool): True if rank-truncation happened.
            used_components (int): final number of kept eigen-vectors.
        """
        return self.truncated_, self.used_components_
