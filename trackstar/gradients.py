import torch


class GradientCollector:
    def __init__(self, device: torch.device | str = "cuda") -> None:
        self.device = torch.device(device)
        self.backbone_gradient: torch.Tensor | None = None
        self.depformer_gradient: torch.Tensor | None = None

    def accumulate_backbone(self, grad: torch.Tensor | None):
        if grad is None:
            return
        grad_detached = grad.detach()
        if self.backbone_gradient is None:
            self.backbone_gradient = grad_detached.clone()
        else:
            self.backbone_gradient.add_(grad_detached)

    def accumulate_depformer(self, grad: torch.Tensor | None):
        if grad is None:
            return
        grad_detached = grad.detach()
        if self.depformer_gradient is None:
            self.depformer_gradient = grad_detached.clone()
        else:
            self.depformer_gradient.add_(grad_detached)

    def get_backbone_gradient(self) -> torch.Tensor | None:
        return self.backbone_gradient

    def get_depformer_gradient(self) -> torch.Tensor | None:
        return self.depformer_gradient

    def reset(self):
        self.backbone_gradient = None
        self.depformer_gradient = None
