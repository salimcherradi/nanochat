"""
Quick checks of the hybrid attention on a GPU, to run BEFORE launching long trainings (takes ~1 minute):
1) the fast flash-linear-attention kernel gives the same result as the plain PyTorch reference
2) a d12 with Gated DeltaNet layers runs forward + backward, and how fast / how much memory compared to the d12 of reference

python -m scripts.check_hybride
"""
import time
import torch
import torch.nn.functional as F

from nanochat.common import COMPUTE_DTYPE
from nanochat.gpt import GPT, GPTConfig, gated_delta_rule_fla, gated_delta_rule_torch

assert torch.cuda.is_available(), "this script needs a GPU"
import fla
print(f"GPU: {torch.cuda.get_device_name()} | torch {torch.__version__} | fla {fla.__version__} | compute dtype {COMPUTE_DTYPE}")

# 1) kernel vs reference, at the d12 head size
torch.manual_seed(0)
B, T, H, D = 2, 256, 6, 128
q = F.normalize(torch.randn(B, T, H, D, device="cuda"), dim=-1).to(COMPUTE_DTYPE)
k = F.normalize(torch.randn(B, T, H, D, device="cuda"), dim=-1).to(COMPUTE_DTYPE)
v = torch.randn(B, T, H, D, device="cuda").to(COMPUTE_DTYPE).requires_grad_()
g = -F.softplus(torch.randn(B, T, H, device="cuda"))
beta = torch.rand(B, T, H, device="cuda")
o_fla = gated_delta_rule_fla(q, k, v, g, beta)
o_ref = gated_delta_rule_torch(q, k, v, g, beta)
err = (o_fla.float() - o_ref).abs().max().item() / o_ref.abs().max().item()
print(f"1) noyau fla vs reference PyTorch : erreur relative max = {err:.2e} ({'OK' if err < 2e-2 else 'PROBLEME'})")
o_fla.float().square().sum().backward()
print(f"   gradient fini : {torch.isfinite(v.grad).all().item()}")

# 2) d12 of reference vs hybrid d12, one forward + backward on a full batch
def run(name, **kw):
    cfg = GPTConfig(n_layer=12, n_head=6, n_kv_head=6, n_embd=768, **kw)
    with torch.device("meta"):
        model = GPT(cfg)
    model.to_empty(device="cuda")
    model.init_weights()
    idx = torch.randint(0, cfg.vocab_size, (8, cfg.sequence_len + 1), device="cuda")
    x, y = idx[:, :-1], idx[:, 1:]
    torch.cuda.reset_peak_memory_stats()
    for i in range(4): # the first iteration is a warmup
        if i == 1:
            torch.cuda.synchronize(); t0 = time.time()
        loss = model(x, y)
        loss.backward()
        model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    tok_per_sec = 3 * x.numel() / (time.time() - t0)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"2) {name:28s}: {n_params/1e6:6.1f} M params | loss init {loss.item():.3f} | {tok_per_sec:9,.0f} tok/s | memoire max {torch.cuda.max_memory_allocated()/2**30:.1f} Go")
    del model

run("d12 reference (SSSL)")
run("d12 + gated attention", attn_gate=True)
run("d12 hybride (DDDL + gate)", window_pattern="DDDL", attn_gate=True)
print("(sans torch.compile : les vitesses servent seulement a comparer les trois modeles entre eux)")
