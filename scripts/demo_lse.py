"""Demo: what the LSE read-out returns for every encoder / pooling combination."""
import torch
from skytraffic.models import HiMSNet

torch.manual_seed(0)
x = torch.randn(5, 10, 64)  # (N*P, T, C): 5 segments, 10 loop-detector steps, d_model=64

for rnn_type in ["lstm", "gru", "bilstm"]:
    for pooling in ["last", "mean"]:
        m = HiMSNet(rnn_type=rnn_type, pooling=pooling).eval()
        with torch.no_grad():
            out, _ = m.ld_temporal(x)                    # all hidden states
            z = m._encode_sequence(m.ld_temporal, x)     # read-out
            z64 = m.ld_rnn_proj(z)                       # back to d_model
        n_rnn = sum(p.numel() for p in m.ld_temporal.parameters())
        n_proj = sum(p.numel() for p in m.ld_rnn_proj.parameters())
        msg = f"{rnn_type:6s} {pooling:4s} out={tuple(out.shape)} z={tuple(z.shape)} -> {tuple(z64.shape)}  rnn params={n_rnn:,} proj={n_proj:,}"
        if pooling == "last" and rnn_type != "bilstm":
            msg += f"  z == out[:, -1]: {torch.allclose(z, out[:, -1])}"
        if pooling == "mean":
            msg += f"  z == out.mean(1): {torch.allclose(z, out.mean(1))}"
        if pooling == "last" and rnn_type == "bilstm":
            ok = torch.allclose(z[:, :64], out[:, -1, :64]) and torch.allclose(z[:, 64:], out[:, 0, 64:])
            msg += f"  z == [fwd at t=T ; bwd at t=1]: {ok}"
        print(msg)
