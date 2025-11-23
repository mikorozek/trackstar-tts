import torch


class GradientCollector:
    def __init__(self, device: torch.device | str = "cuda") -> None:
        self.device = torch.device(device)
        self.backbone_gradients: list[torch.Tensor] | None = None
        self.depformer_gradients: list[torch.Tensor] | None = None

    def accumulate_backbone(self, grads: list[torch.Tensor] | None):
        """Accumulate backbone gradients as a list of tensors (not flattened).

        Args:
            grads: List of gradient tensors in their original shape, one per parameter.
        """
        if grads is None:
            return

        grads_detached = [g.detach() for g in grads]

        if self.backbone_gradients is None:
            self.backbone_gradients = [g.clone() for g in grads_detached]
        else:
            # Accumulate each gradient tensor in place
            for i, grad in enumerate(grads_detached):
                self.backbone_gradients[i].add_(grad)

    def accumulate_depformer(self, grads: list[torch.Tensor] | None):
        """Accumulate depformer gradients as a list of tensors (not flattened).

        Args:
            grads: List of gradient tensors in their original shape, one per parameter.
        """
        if grads is None:
            return

        grads_detached = [g.detach() for g in grads]

        if self.depformer_gradients is None:
            self.depformer_gradients = [g.clone() for g in grads_detached]
        else:
            # Accumulate each gradient tensor in place
            for i, grad in enumerate(grads_detached):
                self.depformer_gradients[i].add_(grad)

    def get_backbone_gradient(self) -> list[torch.Tensor] | None:
        """Returns list of accumulated backbone gradients in original shapes."""
        return self.backbone_gradients

    def get_depformer_gradient(self) -> list[torch.Tensor] | None:
        """Returns list of accumulated depformer gradients in original shapes."""
        return self.depformer_gradients

    def reset(self):
        self.backbone_gradients = None
        self.depformer_gradients = None
