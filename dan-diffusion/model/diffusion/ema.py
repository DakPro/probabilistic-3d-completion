"""Exponential moving average of model weights (0.9999 by default; DoS does not say whether it uses one)."""
import copymo
import torch


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.9999, warmup: bool = True):
        self.decay = decay
        self.warmup = warmup
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.step = 0

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        self.step += 1
        d = min(self.decay, (1 + self.step) / (10 + self.step)) if self.warmup else self.decay
        for e, p in zip(self.model.parameters(), model.parameters()):
            e.mul_(d).add_(p.detach(), alpha=1 - d)
        for e, b in zip(self.model.buffers(), model.buffers()):
            e.copy_(b)

    def state_dict(self):
        return {"model": self.model.state_dict(), "step": self.step, "decay": self.decay}

    def load_state_dict(self, d):
        self.model.load_state_dict(d["model"])
        self.step = d["step"]
        self.decay = d.get("decay", self.decay)
