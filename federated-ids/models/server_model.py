import torch

class Server:
    def __init__(
        self,
        global_model,
        enable_dp: bool = False,
        dp_clip_norm: float = 1.0,
        dp_noise_std: float = 0.0,
        enable_quantization: bool = False,
        quant_bits: int = 8,
    ):
        """
        Server coordinating federated training.

        enable_dp: if True, apply client update clipping and add Gaussian noise to the averaged update.
        dp_clip_norm: L2 clipping norm for client updates.
        dp_noise_std: std of Gaussian noise added to each parameter of the averaged update.
        enable_quantization: if True, quantize-dequantize the averaged update to given bit-width.
        quant_bits: number of bits for symmetric uniform quantization (e.g., 8).
        """
        self.global_model = global_model
        self.enable_dp = enable_dp
        self.dp_clip_norm = dp_clip_norm
        self.dp_noise_std = dp_noise_std
        self.enable_quantization = enable_quantization
        self.quant_bits = quant_bits

    @staticmethod
    def _quantize_dequantize(t: torch.Tensor, bits: int) -> torch.Tensor:
        if bits <= 0 or bits >= 32:
            return t
        with torch.no_grad():
            max_abs = t.abs().max()
            if max_abs == 0 or not torch.isfinite(max_abs):
                return torch.zeros_like(t)
            qmax = (1 << (bits - 1)) - 1  # e.g., 127 for 8-bit
            scale = max_abs / qmax
            qt = torch.round(t / scale).clamp_(-qmax - 1, qmax)  # include -128 for symmetry
            return qt * scale

    def aggregate(self, client_states):
        """
        Federated Averaging (FedAvg)
        client_states: list of state_dicts from clients
        """
        # Compute deltas relative to current global to support DP clipping and quantization on updates
        global_state = {k: v.detach() for k, v in self.global_model.state_dict().items()}
        deltas = []
        for cs in client_states:
            delta = {}
            # accumulate squared norms for clipping
            sq_sum = 0.0
            for k, w in cs.items():
                d = w - global_state[k]
                delta[k] = d
                sq_sum += float(d.detach().pow(2).sum().item())

            # Per-client clipping
            if self.enable_dp and self.dp_clip_norm is not None and self.dp_clip_norm > 0:
                norm = (sq_sum ** 0.5) + 1e-12
                factor = min(1.0, self.dp_clip_norm / norm)
                if factor < 1.0:
                    for k in delta:
                        delta[k] = delta[k] * factor
            deltas.append(delta)

        # Average deltas
        avg_delta = {}
        num = len(deltas)
        first_keys = deltas[0].keys()
        for k in first_keys:
            acc = deltas[0][k].clone()
            for d in deltas[1:]:
                acc += d[k]
            avg = acc / num

            # Add DP Gaussian noise
            if self.enable_dp and self.dp_noise_std and self.dp_noise_std > 0:
                noise = torch.normal(0.0, self.dp_noise_std, size=avg.shape, device=avg.device, dtype=avg.dtype)
                avg = avg + noise

            # Quantize-dequantize the averaged update
            if self.enable_quantization:
                avg = self._quantize_dequantize(avg, self.quant_bits)

            avg_delta[k] = avg

        # Apply update to get new global
        new_state = {}
        for k in global_state.keys():
            new_state[k] = global_state[k] + avg_delta[k]
        self.global_model.load_state_dict(new_state)
        return self.global_model

    def evaluate(self, test_data):
        """
        Evaluate global model on test dataset
        """
        self.global_model.eval()
        X_test, y_test = test_data
        with torch.no_grad():
            preds = torch.argmax(self.global_model(X_test), dim=1)
            acc = (preds == y_test).float().mean().item()
        return acc
