import torch
import torch.nn as nn


class ChebyshevTransformator(nn.Module):
    def __init__(self, waves_size: int, waves_param: int, max_amplitude: float, max_detuning: float, phase_param_size: int):
        super().__init__()
        self.waves_size = waves_size
        self.waves_param = waves_param
        self.max_amplitude = max_amplitude
        self.max_detuning = max_detuning
        self.phase_param_size = phase_param_size

        basis = self.build_basis(waves_size, waves_param)

        # buffer per farlo spostare eventualmente su GPU insieme al modello
        self.register_buffer("cheby_basis", basis)

        # applicate dopo le onde cheby quindi waves_size
        # parametri NON APPRENDIBILI
        self.amp_norm = nn.LayerNorm(self.waves_size,elementwise_affine=False )
        self.det_norm = nn.LayerNorm(self.waves_size, elementwise_affine=False)

    @staticmethod
    def build_basis(waves_size: int, waves_param: int) -> torch.Tensor:
        """
        Inizializza la base di Chebyshev per la costruzione delle forme d'onda temporali.
        Da chiamare nell'__init__.
        """
        # tempo normalizzato da [0, 1] a [-1, 1] per Chebyshev
        t = torch.linspace(0.0, 1.0, waves_size)
        x = 2.0 * t - 1.0

        # matrice di base di Chebyshev [waves_size, waves_param]
        cheby_basis = torch.zeros(waves_size, waves_param, dtype=torch.float32)
        cheby_basis[:, 0] = 1.0
        if waves_param > 1:
            cheby_basis[:, 1] = x
        if waves_param > 2:
            for k in range(2, waves_param):
                # relazione di ricorrenza: T_k(x) = 2x * T_{k-1}(x) - T_{k-2}(x)
                cheby_basis[:, k] = 2.0 * x * cheby_basis[:, k - 1] - cheby_basis[:, k - 2]
        return cheby_basis

    def compute(self, coeffs: torch.Tensor) -> torch.Tensor:
        """
        coeffs: [B, N, K] (o [..., K])
        return: [B, N, W]
        """
        basis = self.cheby_basis.to(device=coeffs.device, dtype=coeffs.dtype)
        
        return torch.matmul(coeffs, basis.T)

    def compute_waves_from_param(self, x_projected):
        # chunking del tensore PyTorch
        amp_coeffs = x_projected[..., : self.waves_param]                     
        det_coeffs = x_projected[..., self.waves_param : 2 * self.waves_param]     
        phase_raw = x_projected[..., 2 * self.waves_param : 2 * self.waves_param + self.phase_param_size]
        # costruzione bin temporali tramite Chebyshev
        # matmul tra [..., 4] e [16, 4].T -> [..., 16]
        amp_raw_bins = self.compute(amp_coeffs)
        det_raw_bins = self.compute(det_coeffs)
        # normalizzare non ha senso se le features hanno domini diversi
        amp_raw_bins = self.amp_norm(amp_raw_bins)
        det_raw_bins = self.det_norm(det_raw_bins)
        # attivazioni fisiche corrette mantenendo il grafo di PyTorch
        amp_act = torch.sigmoid(amp_raw_bins) * self.max_amplitude  # positiva [0, max_amp]
        
        #amp_act = F.relu(abs(amp_raw_bins))
        det_act = torch.tanh(det_raw_bins) * self.max_detuning   # simmetrica [-max_det, +max_det]
        phase_act = torch.tanh(phase_raw) * 6.28 # Angolare [-2pi, +2pi] 

        # unisci i tensori attivati
        x_projected = torch.cat([amp_act, det_act, phase_act], dim=-1)
        return x_projected