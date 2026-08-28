"""
11 forecasters behind ONE interface: preds = model(context, k, target=None, tf_prob=0.0)
context [B,n,C,H,W] in [0,1] -> preds [B,k,C,H,W]. See ALL_MODELS for names.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ======================================================================================
# ConvLSTM
# ======================================================================================
class ConvLSTMCell(nn.Module):
    def __init__(self, cin, chid, ks=5):
        super().__init__()
        self.chid = chid
        self.conv = nn.Conv2d(cin + chid, 4 * chid, ks, padding=ks // 2)

    def forward(self, x, h, c):
        i, f, o, g = torch.chunk(self.conv(torch.cat([x, h], 1)), 4, dim=1)
        i, f, o, g = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o), torch.tanh(g)
        c = f * c + i * g
        return o * torch.tanh(c), c


class ConvLSTM(nn.Module):
    kind = "recurrent"

    def __init__(self, channels=1, hid=64, layers=2, ks=5, patch=4):
        super().__init__()
        # Patch embedding (stride `patch`) puts the recurrence in a downsampled latent, as in the
        # standard OpenSTL ConvLSTM setup. Without it the 5x5 recurrent convolutions run at full
        # resolution for n+k steps, which costs ~16x more compute at no measured accuracy gain.
        self.patch = patch
        self.embed = nn.Conv2d(channels, hid, patch, stride=patch)
        self.cells = nn.ModuleList([ConvLSTMCell(hid, hid, ks) for _ in range(layers)])
        self.head = nn.ConvTranspose2d(hid, channels, patch, stride=patch)

    def _step(self, frame, state):
        x = self.embed(frame)
        for li, cell in enumerate(self.cells):
            h, c = cell(x, state[li][0], state[li][1])
            state[li] = (h, c); x = h
        return x, state

    def forward(self, context, k, target=None, tf_prob=0.0):
        B, n, C, H, W = context.shape
        dev = context.device
        hp, wp = H // self.patch, W // self.patch
        state = [(torch.zeros(B, cell.chid, hp, wp, device=dev),
                  torch.zeros(B, cell.chid, hp, wp, device=dev)) for cell in self.cells]
        for t in range(n):                                   # warm up on the context
            feat, state = self._step(context[:, t], state)
        prev = context[:, -1]
        preds = []
        for j in range(k):                                   # autoregressive rollout
            pred = (prev + self.head(feat)).clamp(0, 1)      # residual step
            preds.append(pred)
            if j < k - 1:
                use_tf = self.training and target is not None and torch.rand(()) < tf_prob
                prev = target[:, j].detach() if use_tf else pred.detach()
                feat, state = self._step(prev, state)
        return torch.stack(preds, 1)


# ======================================================================================
# SimVP family (direct multi-step): per-frame conv encoder/decoder + temporal translator
# ======================================================================================
class SConv(nn.Module):  # conv-GN-SiLU
    def __init__(self, cin, cout, stride=1, transpose=False):
        super().__init__()
        if transpose:
            self.c = nn.ConvTranspose2d(cin, cout, 4, stride=stride, padding=1)
        else:
            self.c = nn.Conv2d(cin, cout, 3, stride=stride, padding=1)
        self.n = nn.GroupNorm(8, cout); self.a = nn.SiLU()

    def forward(self, x):
        return self.a(self.n(self.c(x)))


class InceptionBlock(nn.Module):
    """SimVP-v1 style multi-scale temporal block over [B, T*hid, H', W']."""
    def __init__(self, ch, kernels=(3, 5, 7, 11)):
        super().__init__()
        self.branches = nn.ModuleList(
            [nn.Conv2d(ch, ch // len(kernels), ks, padding=ks // 2, groups=ch // len(kernels))
             for ks in kernels])
        self.mix = nn.Conv2d((ch // len(kernels)) * len(kernels), ch, 1)
        self.norm = nn.GroupNorm(8, ch)

    def forward(self, x):
        y = torch.cat([b(x) for b in self.branches], 1)
        return x + self.norm(self.mix(F.silu(y)))


class GSTABlock(nn.Module):
    """SimVP-v2 style gated spatiotemporal attention (large-kernel attention + gate)."""
    def __init__(self, ch, mlp_ratio=4):
        super().__init__()
        self.n1 = nn.GroupNorm(8, ch)
        self.dw = nn.Conv2d(ch, ch, 5, padding=2, groups=ch)
        self.dwd = nn.Conv2d(ch, ch, 7, padding=9, dilation=3, groups=ch)
        self.pw = nn.Conv2d(ch, ch, 1)
        self.gate = nn.Conv2d(ch, ch, 1)
        self.n2 = nn.GroupNorm(8, ch)
        self.mlp = nn.Sequential(nn.Conv2d(ch, ch * mlp_ratio, 1), nn.SiLU(),
                                 nn.Conv2d(ch * mlp_ratio, ch, 1))

    def forward(self, x):
        a = self.pw(self.dwd(self.dw(self.n1(x))))          # large-kernel attention map
        x = x + torch.sigmoid(self.gate(x)) * a             # gated
        return x + self.mlp(self.n2(x))


class SimVP(nn.Module):
    kind = "direct"

    def __init__(self, channels=1, n_in=5, k_out=5, hid=32, trans_hid=128, depth=4, version=2):
        super().__init__()
        self.k = k_out
        self.enc = nn.Sequential(SConv(channels, hid), SConv(hid, hid, stride=2),
                                 SConv(hid, hid), SConv(hid, hid, stride=2))
        self.to_trans = nn.Conv2d(n_in * hid, trans_hid, 1)
        Block = GSTABlock if version == 2 else InceptionBlock
        self.trans = nn.Sequential(*[Block(trans_hid) for _ in range(depth)])
        self.from_trans = nn.Conv2d(trans_hid, k_out * hid, 1)
        self.dec = nn.Sequential(SConv(hid, hid, stride=2, transpose=True), SConv(hid, hid),
                                 SConv(hid, hid, stride=2, transpose=True),
                                 nn.Conv2d(hid, channels, 3, padding=1))

    def forward(self, context, k, target=None, tf_prob=0.0):
        assert k == self.k, f"SimVP was built for k={self.k}, got {k}"
        B, n, C, H, W = context.shape
        z = self.enc(context.reshape(B * n, C, H, W))        # per-frame encode
        _, ch, h2, w2 = z.shape
        z = z.reshape(B, n * ch, h2, w2)
        z = self.from_trans(self.trans(self.to_trans(z)))    # temporal mixing
        z = z.reshape(B * k, ch, h2, w2)
        delta = self.dec(z).reshape(B, k, C, H, W)
        last = context[:, -1:].expand(-1, k, -1, -1, -1)     # residual over last frame
        return (last + delta).clamp(0, 1)


# ======================================================================================
# SwinLSTM-style (simplified): recurrent cell whose update is (shifted-)window attention
# ======================================================================================
class WindowAttnBlock(nn.Module):
    def __init__(self, dim, heads=4, win=4, shift=0):
        super().__init__()
        self.win, self.shift = win, shift
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))

    def forward(self, x):  # x: [B, C, H, W]
        B, C, H, W = x.shape; w = self.win
        if self.shift:
            x = torch.roll(x, (-self.shift, -self.shift), dims=(2, 3))
        t = x.permute(0, 2, 3, 1)                                      # [B,H,W,C]
        t = t.reshape(B, H // w, w, W // w, w, C).permute(0, 1, 3, 2, 4, 5)
        t = t.reshape(B * (H // w) * (W // w), w * w, C)               # windows as batch
        u = self.norm1(t)
        t = t + self.attn(u, u, u, need_weights=False)[0]
        t = t + self.mlp(self.norm2(t))
        t = t.reshape(B, H // w, W // w, w, w, C).permute(0, 1, 3, 2, 4, 5)
        x = t.reshape(B, H, W, C).permute(0, 3, 1, 2)
        if self.shift:
            x = torch.roll(x, (self.shift, self.shift), dims=(2, 3))
        return x


class SwinLSTMCell(nn.Module):
    """Hidden state updated by window attention over [x_t ; h], then GRU-style gating."""
    def __init__(self, dim, heads=4, win=4):
        super().__init__()
        self.inp = nn.Conv2d(dim * 2, dim, 1)
        self.blocks = nn.ModuleList([WindowAttnBlock(dim, heads, win, 0),
                                     WindowAttnBlock(dim, heads, win, win // 2)])
        self.gates = nn.Conv2d(dim * 2, dim * 2, 1)
        self.cand = nn.Conv2d(dim, dim, 1)

    def forward(self, x, h):
        u = self.inp(torch.cat([x, h], 1))
        for b in self.blocks:
            u = b(u)
        r, z = torch.chunk(torch.sigmoid(self.gates(torch.cat([u, h], 1))), 2, dim=1)
        cand = torch.tanh(self.cand(u) + r * h)
        return (1 - z) * h + z * cand


class SwinLSTM(nn.Module):
    kind = "recurrent"

    def __init__(self, channels=1, dim=96, heads=4, win=4, patch=4):
        super().__init__()
        self.patch = patch
        self.embed = nn.Conv2d(channels, dim, patch, stride=patch)
        self.cell = SwinLSTMCell(dim, heads, win)
        self.unembed = nn.ConvTranspose2d(dim, channels, patch, stride=patch)
        self.dim = dim

    def forward(self, context, k, target=None, tf_prob=0.0):
        B, n, C, H, W = context.shape
        h = torch.zeros(B, self.dim, H // self.patch, W // self.patch, device=context.device)
        for t in range(n):
            h = self.cell(self.embed(context[:, t]), h)
        prev = context[:, -1]
        preds = []
        for j in range(k):
            pred = (prev + self.unembed(h)).clamp(0, 1)
            preds.append(pred)
            if j < k - 1:
                use_tf = self.training and target is not None and torch.rand(()) < tf_prob
                prev = target[:, j].detach() if use_tf else pred.detach()
                h = self.cell(self.embed(prev), h)
        return torch.stack(preds, 1)

# ---------- TAU (Tan et al., CVPR 2023) : SimVP framework, TAU translator block ----------
class TAUBlock(nn.Module):
    """Temporal Attention Unit: statical (large-kernel dw) x dynamical (channel) attention."""
    def __init__(self, ch, mlp_ratio=4):
        super().__init__()
        self.n1 = nn.GroupNorm(8, ch)
        self.dw = nn.Conv2d(ch, ch, 5, padding=2, groups=ch)
        self.dwd = nn.Conv2d(ch, ch, 7, padding=9, dilation=3, groups=ch)
        self.pw = nn.Conv2d(ch, ch, 1)                      # statical attention (SA)
        self.fc = nn.Sequential(nn.AdaptiveAvgPool2d(1),    # dynamical attention (DA)
                                nn.Conv2d(ch, ch // 4, 1), nn.SiLU(),
                                nn.Conv2d(ch // 4, ch, 1), nn.Sigmoid())
        self.n2 = nn.GroupNorm(8, ch)
        self.mlp = nn.Sequential(nn.Conv2d(ch, ch * mlp_ratio, 1), nn.SiLU(),
                                 nn.Conv2d(ch * mlp_ratio, ch, 1))
    def forward(self, x):
        u = self.n1(x)
        att = self.pw(self.dwd(self.dw(u))) * self.fc(u)    # SA * DA
        x = x + att * u
        return x + self.mlp(self.n2(x))

# ---------- PredFormer-lite (Tang et al. 2024/25 style): pure gated transformer ----------
class GatedMLP(nn.Module):
    def __init__(self, d, ratio=4):
        super().__init__()
        self.a = nn.Linear(d, d * ratio); self.g = nn.Linear(d, d * ratio)
        self.o = nn.Linear(d * ratio, d)
    def forward(self, x):
        return self.o(F.silu(self.g(x)) * self.a(x))

class GTB(nn.Module):
    """Gated Transformer Block: attention over a chosen axis + gated MLP."""
    def __init__(self, d, heads=4):
        super().__init__()
        self.n1 = nn.LayerNorm(d); self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.n2 = nn.LayerNorm(d); self.mlp = GatedMLP(d)
    def forward(self, x):                                    # x [B*, L, D]
        u = self.n1(x)
        x = x + self.attn(u, u, u, need_weights=False)[0]
        return x + self.mlp(self.n2(x))

class PredFormerLite(nn.Module):
    """Factorized Temporal-Spatial gated transformer (TS pairs), direct multi-step."""
    kind = "direct"
    def __init__(self, channels=1, n_in=5, k_out=5, size=64, patch=8, dim=128, depth=3, heads=4):
        super().__init__()
        assert size % patch == 0
        self.k, self.n, self.p, self.d = k_out, n_in, patch, dim
        self.np = (size // patch) ** 2
        self.embed = nn.Conv2d(channels, dim, patch, stride=patch)
        self.pos_s = nn.Parameter(torch.zeros(1, self.np, dim))
        self.pos_t = nn.Parameter(torch.zeros(1, n_in, dim))
        self.t_blocks = nn.ModuleList([GTB(dim, heads) for _ in range(depth)])
        self.s_blocks = nn.ModuleList([GTB(dim, heads) for _ in range(depth)])
        self.time_map = nn.Linear(n_in, k_out)               # n tokens-in-time -> k
        self.head = nn.Linear(dim, channels * patch * patch)
        nn.init.trunc_normal_(self.pos_s, std=0.02); nn.init.trunc_normal_(self.pos_t, std=0.02)
    def forward(self, context, k, target=None, tf_prob=0.0):
        B, n, C, H, W = context.shape
        assert k == self.k and n == self.n
        z = self.embed(context.reshape(B * n, C, H, W))      # [B*n, D, h, w]
        h = w = H // self.p
        z = z.flatten(2).transpose(1, 2)                     # [B*n, N, D]
        z = z + self.pos_s
        z = z.reshape(B, n, self.np, self.d) + self.pos_t[:, :, None, :]
        for tb, sb in zip(self.t_blocks, self.s_blocks):     # factorized T then S
            z = z.permute(0, 2, 1, 3).reshape(B * self.np, n, self.d)
            z = tb(z).reshape(B, self.np, n, self.d).permute(0, 2, 1, 3)
            z = z.reshape(B * n, self.np, self.d)
            z = sb(z).reshape(B, n, self.np, self.d)
        z = self.time_map(z.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)   # n -> k along time
        out = self.head(z)                                   # [B, k, N, C*p*p]
        out = out.reshape(B, k, h, w, C, self.p, self.p).permute(0, 1, 4, 2, 5, 3, 6)
        delta = out.reshape(B, k, C, H, W)
        last = context[:, -1:].expand(-1, k, -1, -1, -1)
        return (last + delta).clamp(0, 1)

def enc_block(cin, cout, stride=1, transpose=False):
    conv = (nn.ConvTranspose2d(cin, cout, 4, stride=stride, padding=1) if transpose
            else nn.Conv2d(cin, cout, 3, stride=stride, padding=1))
    return nn.Sequential(conv, nn.GroupNorm(8, cout), nn.SiLU())


# ======================================================================================
# 1) CanvasNet — background/foreground decomposition (fixed-camera prior)
#    ASSUMPTION: with a fixed camera the scene = static canvas + sparse dynamics.
#    MECHANISM: canvas = temporal median of context (parameter-free, per-sample);
#      the network sees only foreground residuals and predicts k foreground frames
#      + a compositing gate; output = gate*fg + (1-gate)*canvas.
#    BACKING: PhyDNet's two-branch decomposition (physics + residual); classic
#      background-subtraction; MAU motion-aware units.
#    PREDICTION: biggest gains on fg-MSE in LOW-DATA regime; advantage shrinks
#      if camera shakes (assumption broken) — that contrast is itself a result.
# ======================================================================================
class CanvasNet(nn.Module):
    kind = "direct"

    def __init__(self, channels=1, n_in=5, k_out=5, hid=32, trans_hid=128, depth=4):
        super().__init__()
        self.k = k_out
        self.enc = nn.Sequential(enc_block(channels, hid), enc_block(hid, hid, 2),
                                 enc_block(hid, hid), enc_block(hid, hid, 2))
        self.to_t = nn.Conv2d(n_in * hid, trans_hid, 1)
        self.trans = nn.Sequential(*[self._gsta(trans_hid) for _ in range(depth)])
        self.from_t = nn.Conv2d(trans_hid, k_out * hid, 1)
        self.dec = nn.Sequential(enc_block(hid, hid, 2, True), enc_block(hid, hid),
                                 enc_block(hid, hid, 2, True))
        self.fg_head = nn.Conv2d(hid, channels, 3, padding=1)
        self.gate_head = nn.Conv2d(hid, 1, 3, padding=1)

    @staticmethod
    def _gsta(ch):
        class B(nn.Module):
            def __init__(s):
                super().__init__()
                s.n1 = nn.GroupNorm(8, ch)
                s.dw = nn.Conv2d(ch, ch, 5, padding=2, groups=ch)
                s.dwd = nn.Conv2d(ch, ch, 7, padding=9, dilation=3, groups=ch)
                s.pw = nn.Conv2d(ch, ch, 1); s.g = nn.Conv2d(ch, ch, 1)
                s.n2 = nn.GroupNorm(8, ch)
                s.mlp = nn.Sequential(nn.Conv2d(ch, ch * 4, 1), nn.SiLU(), nn.Conv2d(ch * 4, ch, 1))
            def forward(s, x):
                a = s.pw(s.dwd(s.dw(s.n1(x))))
                x = x + torch.sigmoid(s.g(x)) * a
                return x + s.mlp(s.n2(x))
        return B()

    def forward(self, context, k, target=None, tf_prob=0.0):
        B, n, C, H, W = context.shape
        canvas = context.median(dim=1).values                      # [B,C,H,W] static estimate
        fg_in = context - canvas.unsqueeze(1)                      # network sees only dynamics
        z = self.enc(fg_in.reshape(B * n, C, H, W))
        _, ch, h2, w2 = z.shape
        z = self.from_t(self.trans(self.to_t(z.reshape(B, n * ch, h2, w2))))
        z = self.dec(z.reshape(B * k, ch, h2, w2))
        fg = self.fg_head(z).reshape(B, k, C, H, W)
        gate = torch.sigmoid(self.gate_head(z)).reshape(B, k, 1, H, W)
        out = gate * (canvas.unsqueeze(1) + fg) + (1 - gate) * canvas.unsqueeze(1)
        return out.clamp(0, 1)


# ======================================================================================
# 2) WarpNet — flow-warp rollout (DMVFN-lite)
#    ASSUMPTION: most future pixels EXIST in the last frame, just displaced;
#      synthesis-from-scratch is what causes blur.
#    MECHANISM: per step, predict a voxel-flow-style (flow, occlusion-gate,
#      inpaint) triple; warp the previous frame with grid_sample and composite.
#      Rollout is on its OWN outputs (no teacher forcing needed).
#    BACKING: DMVFN (CVPR'23 highlight): voxel flow "contains the prediction of
#      object motion and occlusion"; Deep Voxel Flow.
#    PREDICTION: best SSIM/sharpness at long horizons on rigid motion; degrades
#      where new content appears (occlusion reveals) — check the gate maps there.
# ======================================================================================
class WarpNet(nn.Module):
    kind = "recurrent"          # rolls out, but self-conditioned (ignores tf_prob)

    def __init__(self, channels=1, n_in=5, hid=64):
        super().__init__()
        cin = channels * n_in
        self.net = nn.Sequential(enc_block(cin, hid), enc_block(hid, hid, 2),
                                 enc_block(hid, hid * 2, 2), enc_block(hid * 2, hid, 2, True),
                                 enc_block(hid, hid, 2, True))
        self.head = nn.Conv2d(hid, 2 + 1 + channels, 3, padding=1)   # flow(2)+gate(1)+inpaint(C)
        self.n_in = n_in

    @staticmethod
    def warp(img, flow):
        B, C, H, W = img.shape
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device=img.device),
                                torch.linspace(-1, 1, W, device=img.device), indexing="ij")
        grid = torch.stack([xx, yy], -1).unsqueeze(0) + flow.permute(0, 2, 3, 1) * 2 / max(H, W)
        return F.grid_sample(img, grid, align_corners=True, padding_mode="border")

    def forward(self, context, k, target=None, tf_prob=0.0):
        B, n, C, H, W = context.shape
        buf = [context[:, i] for i in range(n)]
        preds = []
        for _ in range(k):
            out = self.head(self.net(torch.cat(buf[-self.n_in:], 1)))
            flow, gate, paint = out[:, :2], torch.sigmoid(out[:, 2:3]), out[:, 3:]
            warped = self.warp(buf[-1], flow)
            pred = (gate * warped + (1 - gate) * (buf[-1] + paint)).clamp(0, 1)
            preds.append(pred)
            buf.append(pred.detach())
        return torch.stack(preds, 1)


# ======================================================================================
# 3) SpectralNet — Fourier-domain translator (AFNO/FNO-lite in the SimVP shell)
#    ASSUMPTION: scene-scale motion is a GLOBAL, low-frequency phenomenon; conv
#      stacks buy a global receptive field expensively, FFT gets it in one op.
#    MECHANISM: translator blocks mix tokens as complex multiplications in
#      rFFT2 space (learned per-frequency weights, soft-shrink sparsity) + MLP.
#    BACKING: FNO (Li et al.'21); AFNO/FourCastNet; WaST's frequency-vs-time
#      decomposition argument (AAAI'24).
#    PREDICTION: wins when motion is smooth/global; risks over-smoothing sharp
#      small objects — compare its SSIM vs WarpNet's to expose the trade-off.
# ======================================================================================
class SpectralBlock(nn.Module):
    def __init__(self, ch, h, w, shrink=0.01):
        super().__init__()
        self.wr = nn.Parameter(torch.randn(ch, h, w // 2 + 1) * 0.02)
        self.wi = nn.Parameter(torch.randn(ch, h, w // 2 + 1) * 0.02)
        self.shrink = shrink
        self.n = nn.GroupNorm(8, ch)
        self.mlp = nn.Sequential(nn.Conv2d(ch, ch * 2, 1), nn.SiLU(), nn.Conv2d(ch * 2, ch, 1))

    def forward(self, x):
        z = torch.fft.rfft2(self.n(x), norm="ortho")
        z = z * torch.complex(self.wr, self.wi)
        z = torch.sgn(z) * F.relu(z.abs() - self.shrink)            # soft-shrink sparsity
        x = x + torch.fft.irfft2(z, s=x.shape[-2:], norm="ortho")
        return x + self.mlp(x)


class SpectralNet(nn.Module):
    kind = "direct"

    def __init__(self, channels=1, n_in=5, k_out=5, size=64, hid=32, trans_hid=128, depth=4):
        super().__init__()
        self.k = k_out
        h2 = size // 4
        self.enc = nn.Sequential(enc_block(channels, hid), enc_block(hid, hid, 2),
                                 enc_block(hid, hid), enc_block(hid, hid, 2))
        self.to_t = nn.Conv2d(n_in * hid, trans_hid, 1)
        self.trans = nn.Sequential(*[SpectralBlock(trans_hid, h2, h2) for _ in range(depth)])
        self.from_t = nn.Conv2d(trans_hid, k_out * hid, 1)
        self.dec = nn.Sequential(enc_block(hid, hid, 2, True), enc_block(hid, hid),
                                 enc_block(hid, hid, 2, True), nn.Conv2d(hid, channels, 3, padding=1))

    def forward(self, context, k, target=None, tf_prob=0.0):
        B, n, C, H, W = context.shape
        z = self.enc(context.reshape(B * n, C, H, W))
        _, ch, h2, w2 = z.shape
        z = self.from_t(self.trans(self.to_t(z.reshape(B, n * ch, h2, w2))))
        delta = self.dec(z.reshape(B * k, ch, h2, w2)).reshape(B, k, C, H, W)
        last = context[:, -1:].expand(-1, k, -1, -1, -1)
        return (last + delta).clamp(0, 1)


# ======================================================================================
# 4) HorizonNet — horizon-conditioned "any-k" direct prediction (FiLM)
#    ASSUMPTION: the AR-vs-direct dilemma is false: one direct model can serve
#      EVERY horizon if the decoder knows WHICH horizon it is answering.
#    MECHANISM: shared encoder+translator; a sinusoidal horizon embedding FiLM-
#      modulates the decoder; query j=1..k in parallel (and any j at test time,
#      incl. beyond the trained range — extrapolation is a built-in experiment).
#    BACKING: FiLM conditioning (Perez et al.'18); horizon-conditioned direct
#      forecasting in time series; diffusion timestep-embedding practice.
#    PREDICTION: direct-like (flat-ish) error growth without per-horizon heads;
#      graceful degradation when queried past the trained k.
# ======================================================================================
class HorizonNet(nn.Module):
    kind = "direct"

    def __init__(self, channels=1, n_in=5, k_out=5, hid=48, trans_hid=128, depth=4, emb=64):
        super().__init__()
        self.k, self.emb = k_out, emb
        self.enc = nn.Sequential(enc_block(channels, hid), enc_block(hid, hid, 2),
                                 enc_block(hid, hid), enc_block(hid, hid, 2))
        self.to_t = nn.Conv2d(n_in * hid, trans_hid, 1)
        self.trans = nn.Sequential(*[CanvasNet._gsta(trans_hid) for _ in range(depth)])
        self.film = nn.Sequential(nn.Linear(emb, emb), nn.SiLU(), nn.Linear(emb, trans_hid * 2))
        self.from_t = nn.Conv2d(trans_hid, hid, 1)
        self.dec = nn.Sequential(enc_block(hid, hid, 2, True), enc_block(hid, hid),
                                 enc_block(hid, hid, 2, True), nn.Conv2d(hid, channels, 3, padding=1))

    def _embed(self, j, device):
        half = self.emb // 2
        freqs = torch.exp(-math.log(1000.0) * torch.arange(half, device=device) / half)
        a = j * freqs
        return torch.cat([torch.sin(a), torch.cos(a)])

    def forward(self, context, k, target=None, tf_prob=0.0):
        B, n, C, H, W = context.shape
        z = self.enc(context.reshape(B * n, C, H, W))
        _, ch, h2, w2 = z.shape
        z = self.trans(self.to_t(z.reshape(B, n * ch, h2, w2)))     # shared once
        last = context[:, -1]
        preds = []
        for j in range(1, k + 1):
            gb = self.film(self._embed(float(j), z.device))         # [2*trans_hid]
            g, b = gb.chunk(2)
            zj = z * (1 + g.view(1, -1, 1, 1)) + b.view(1, -1, 1, 1)
            delta = self.dec(self.from_t(zj))
            preds.append((last + delta).clamp(0, 1))
        return torch.stack(preds, 1)


# ======================================================================================
# 5) ProbSimVP — heteroscedastic mean+variance head (aleatoric uncertainty)
#    ASSUMPTION: unpredictability is spatially structured (moving edges >> walls);
#      a model that KNOWS where it can't know both trains better (learned loss
#      attenuation = auto foreground-weighting) and reports calibrated spread.
#    MECHANISM: SimVP2 backbone; head outputs (mean-delta, log sigma^2); train
#      with beta-NLL (beta=0.5) for stability. Deterministic eval uses the mean;
#      sigma maps come free. .prob=True flags the trainer to use NLL.
#    BACKING: Kendall & Gal (NeurIPS'17) aleatoric uncertainty; Seitzer et al.
#      (ICLR'22) beta-NLL; ties to the blur=multimodality story.
#    PREDICTION: sigma correlates with |error| (calibration plot), concentrates
#      on moving boundaries, and grows with horizon — the uncertainty cone, learned.
# ======================================================================================
class ProbSimVP(nn.Module):
    kind = "direct"
    prob = True

    def __init__(self, channels=1, n_in=5, k_out=5, hid=32, trans_hid=128, depth=4):
        super().__init__()
        self.k, self.c = k_out, channels
        self.enc = nn.Sequential(enc_block(channels, hid), enc_block(hid, hid, 2),
                                 enc_block(hid, hid), enc_block(hid, hid, 2))
        self.to_t = nn.Conv2d(n_in * hid, trans_hid, 1)
        self.trans = nn.Sequential(*[CanvasNet._gsta(trans_hid) for _ in range(depth)])
        self.from_t = nn.Conv2d(trans_hid, k_out * hid, 1)
        self.dec = nn.Sequential(enc_block(hid, hid, 2, True), enc_block(hid, hid),
                                 enc_block(hid, hid, 2, True), nn.Conv2d(hid, channels * 2, 3, padding=1))
        self.last_logvar = None

    def forward(self, context, k, target=None, tf_prob=0.0):
        B, n, C, H, W = context.shape
        z = self.enc(context.reshape(B * n, C, H, W))
        _, ch, h2, w2 = z.shape
        z = self.from_t(self.trans(self.to_t(z.reshape(B, n * ch, h2, w2))))
        out = self.dec(z.reshape(B * k, ch, h2, w2)).reshape(B, k, 2 * C, H, W)
        delta, logvar = out[:, :, :C], out[:, :, C:].clamp(-7, 2)
        self.last_logvar = logvar
        last = context[:, -1:].expand(-1, k, -1, -1, -1)
        return (last + delta).clamp(0, 1)


def beta_nll(pred, target, logvar, beta=0.5):
    """Seitzer et al. beta-NLL: NLL reweighted by sigma^(2*beta) (detached)."""
    var = logvar.exp()
    nll = 0.5 * (logvar + (pred - target) ** 2 / var)
    return (nll * var.detach() ** beta).mean()

# ======================================================================================
# SizeAdapter — makes size-sensitive backbones resolution-agnostic
#   Window attention (swinlstm), patch embedding (predformer) and fixed-frequency spectral
#   weights (spectralnet) all assume H is a multiple of some m. In the preliminary study these
#   three models were BUILT for size=64 but FED 244x244 frames, and all three crashed
#   (shape [1,15,4,15,4,96] invalid / pos-embed 900 vs 64 / rfft2 31 vs 9). The root cause was a
#   --size flag that disagreed with the data; this wrapper additionally removes the failure mode
#   by reflect-padding to the next multiple and cropping the prediction back.
# ======================================================================================
class SizeAdapter(nn.Module):
    def __init__(self, model, mult):
        super().__init__()
        self.model, self.mult = model, mult
        self.kind = model.kind
        self.prob = getattr(model, "prob", False)

    @property
    def last_logvar(self):
        return getattr(self.model, "last_logvar", None)

    @property
    def last_alpha(self):
        return getattr(self.model, "last_alpha", None)

    def forward(self, context, k, target=None, tf_prob=0.0):
        B, n, C, H, W = context.shape
        ph, pw = (-H) % self.mult, (-W) % self.mult
        if ph or pw:
            context = F.pad(context.reshape(B * n, C, H, W), (0, pw, 0, ph), mode="reflect")
            context = context.reshape(B, n, C, H + ph, W + pw)
            if target is not None:
                kk = target.shape[1]
                target = F.pad(target.reshape(B * kk, C, H, W), (0, pw, 0, ph), mode="reflect")
                target = target.reshape(B, kk, C, H + ph, W + pw)
        out = self.model(context, k, target=target, tf_prob=tf_prob)
        return out[..., :H, :W] if (ph or pw) else out


# ======================================================================================
# 15) Horizon-gated ensemble — the taxonomy says the families fail differently, so combine them
#   ASSUMPTION: rendering-oriented models (canvasnet) win at short horizons and texture;
#     physics-guided models (kineticnet) win at long horizons and stability; flow-based models
#     (warpnet) keep pixels sharp. The right member therefore depends on the queried horizon j
#     and, locally, on what that pixel is doing.
#   MECHANISM: members are FROZEN pre-trained checkpoints. Two learned parts only:
#     (a) a per-horizon logit table -> softmax convex weights over members,
#     (b) a small per-pixel gate CNN over the stacked member predictions, mixed with the global
#         weights by a learned scalar. Trained on the same data/budget; ~10^4 parameters.
class HorizonGatedEnsemble(nn.Module):
    kind = "direct"

    def __init__(self, members, member_names, channels=3, k_out=5, hid=16):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.member_names = list(member_names)
        for m in self.members:
            for p in m.parameters():
                p.requires_grad_(False)
        M = len(members)
        self.logits = nn.Parameter(torch.zeros(k_out, M))          # per-horizon convex weights
        self.gate = nn.Sequential(nn.Conv2d(M * channels + channels, hid, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(hid, hid, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(hid, M, 1))
        self.mix = nn.Parameter(torch.tensor(0.0))                 # sigmoid -> global vs per-pixel
        self.k = k_out

    def train(self, mode=True):
        super().train(mode)
        for m in self.members:
            m.eval()                                               # members stay frozen in eval
        return self

    def forward(self, context, k, target=None, tf_prob=0.0):
        B, n, C, H, W = context.shape
        with torch.no_grad():
            preds = torch.stack([m(context, k) for m in self.members], 0)      # [M,B,k,C,H,W]
        M = preds.shape[0]
        jj = torch.arange(k, device=context.device).clamp(max=self.k - 1)
        wg = torch.softmax(self.logits[jj], dim=-1)                            # [k,M]
        wg = wg.permute(1, 0)[:, None, :, None, None, None]                    # [M,1,k,1,1,1]
        flat = preds.permute(1, 2, 0, 3, 4, 5).reshape(B * k, M * C, H, W)
        last = context[:, -1:].expand(-1, k, -1, -1, -1).reshape(B * k, C, H, W)
        wp = torch.softmax(self.gate(torch.cat([flat, last], 1)), dim=1)       # [B*k,M,H,W]
        wp = wp.reshape(B, k, M, 1, H, W).permute(2, 0, 1, 3, 4, 5)            # [M,B,k,1,H,W]
        lam = torch.sigmoid(self.mix)
        w = (1 - lam) * wg + lam * wp
        return (preds * w).sum(0).clamp(0, 1)


# ======================================================================================
# TRAINING-FREE EXTRAPOLATION BASELINES
#
#   Copy-last-frame persistence is the weakest possible reference on a process that is slow,
#   smooth and near-monotone: it assumes the surface STOPS aging the instant the context ends.
#   The honest bar is a baseline that continues the observed trend. These three fit a curve to
#   the n context frames in closed form and extrapolate it -- no parameters, no training, no
#   gradient steps. If a trained model does not beat them, "it beats persistence" means nothing.
#
#   extraplin  : per-pixel least-squares LINE through the context, extrapolated.
#   extrapquad : per-pixel least-squares QUADRATIC -- the finite-sample analogue of the
#                parabolic oxide-growth law of Cabrera & Mott, which predicts film thickness
#                ~ sqrt(t) and hence a decelerating appearance change.
#   affinergb  : PaletteNet with the learning removed. Fits one global 3x3 colour matrix + bias
#                mapping the first context frame to each later one, extrapolates the sequence of
#                transforms linearly, and applies it to the last frame. If PaletteNet does not
#                beat this, its learned reaction coordinate is doing no work.
#
#   All three are clamped to [0,1] and, like every model here, are anchored so that j=0 would
#   reproduce the last context frame.
# ======================================================================================
class _PolyExtrapolation(nn.Module):
    """Per-pixel least-squares polynomial fit over the context, extrapolated forward."""
    kind = "direct"
    trainable = False

    def __init__(self, degree=1):
        super().__init__()
        self.degree = degree

    def forward(self, context, k, target=None, tf_prob=0.0):
        B, n, C, H, W = context.shape
        dev, dt = context.device, context.dtype
        t = torch.arange(n, device=dev, dtype=dt)
        # design matrix [n, deg+1]; solve the normal equations once, apply to every pixel
        A = torch.stack([t ** d for d in range(self.degree + 1)], 1)          # [n, D]
        y = context.reshape(B, n, -1)                                         # [B, n, P]
        # least squares: coef = (A^T A)^-1 A^T y   -- tiny system (D<=3), done in float64
        AtA = (A.t() @ A).double()
        pinv = torch.linalg.pinv(AtA) @ A.t().double()                        # [D, n]
        coef = torch.einsum("dn,bnp->bdp", pinv, y.double())                  # [B, D, P]
        tq = torch.arange(n, n + k, device=dev, dtype=torch.float64)          # future times
        Aq = torch.stack([tq ** d for d in range(self.degree + 1)], 1)        # [k, D]
        out = torch.einsum("kd,bdp->bkp", Aq, coef).to(dt)
        return out.reshape(B, k, C, H, W).clamp(0, 1)


class AffineRGBExtrapolation(nn.Module):
    """Global affine colour transform fitted over the context and extrapolated.

    For each context frame i we solve for the 3x3 matrix + bias that best maps frame 0 to frame
    i (a 12-parameter least-squares fit over all pixels). The resulting sequence of transforms is
    extrapolated linearly in i and applied to the LAST context frame."""
    kind = "direct"
    trainable = False

    def forward(self, context, k, target=None, tf_prob=0.0):
        B, n, C, H, W = context.shape
        dev, dt = context.device, context.dtype
        x0 = context[:, 0].reshape(B, C, -1).double()                         # [B,C,P]
        ones = torch.ones(B, 1, x0.shape[-1], device=dev, dtype=torch.float64)
        X = torch.cat([x0, ones], 1)                                          # [B,C+1,P]
        XXt = X @ X.transpose(1, 2)                                           # [B,C+1,C+1]
        Xpinv = torch.linalg.pinv(XXt) @ X                                    # [B,C+1,P]
        Ms = []
        for i in range(n):
            yi = context[:, i].reshape(B, C, -1).double()
            Ms.append(yi @ Xpinv.transpose(1, 2))                             # [B,C,C+1]
        Ms = torch.stack(Ms, 1)                                               # [B,n,C,C+1]
        idx = torch.arange(n, device=dev, dtype=torch.float64)
        tm, Mm = idx.mean(), Ms.mean(1, keepdim=True)
        var = ((idx - tm) ** 2).sum().clamp_min(1e-9)
        slope = ((idx.view(1, n, 1, 1) - tm) * (Ms - Mm)).sum(1) / var        # [B,C,C+1]
        last = context[:, -1].reshape(B, C, -1).double()
        lastX = torch.cat([last, ones], 1)                                    # [B,C+1,P]
        preds = []
        for j in range(1, k + 1):
            # transform from frame n-1 to frame n-1+j = j steps of the fitted drift
            Mj = Ms[:, -1] + slope * float(j)
            base = Ms[:, -1]
            delta = (Mj - base)
            y = last + (delta @ lastX)                                        # apply the drift
            preds.append(y.reshape(B, C, H, W).to(dt))
        return torch.stack(preds, 1).clamp(0, 1)


# ======================================================================================
# ** PatinaNet — the proposed architecture **
#
#   THE GAP. The three chemistry models above each encode ONE corrosion prior and discard the
#   others: KineticNet has a monotone per-pixel state but no spatial coupling and no shared
#   pace; ReactDiffNet couples space but its latent can move back toward clean metal;
#   PaletteNet has a monotone global pace but only a global colour transform, so it cannot say
#   WHERE the film grows. Real oxidation is all three at once: a global reaction rate, set by
#   the chemistry of the environment, drives film growth at locally varying susceptibility, and
#   the resulting front spreads to neighbouring sites.
#
#   THE ARCHITECTURE. PatinaNet factorises appearance evolution into
#
#       PACE (global, temporal)  x  SUSCEPTIBILITY (local, static)  ->  DIFFUSED, MONOTONE STATE
#
#   1. canvas C = temporal median of the context (parameter-free static base).
#   2. A GRU over pooled context features emits a monotone global reaction coordinate
#      alpha_j = alpha_{j-1} + softplus(.), whose INCREMENT d_alpha_j is the pace of the
#      reaction at step j (cf. Cabrera-Mott kinetics).
#   3. A single per-pixel susceptibility field rho(x) >= 0 -- ONE map for the whole rollout,
#      because which sites corrode fastest is a property of the surface, not of time. This is
#      what makes the model small: k frames come from evolving two objects, not from decoding
#      k independent feature maps.
#   4. MONOTONICITY-PRESERVING REACTION-DIFFUSION. The novel piece. Diffusing the state itself
#      (as ReactDiffNet does) lets a pixel lose "oxide" to its neighbours and slide back toward
#      bare metal. Here the non-negative INCREMENT is diffused and then rectified,
#
#          ds_j = relu( rho * d_alpha_j  +  D * laplacian(rho * d_alpha_j) ),   s_j = s_{j-1} + ds_j
#
#      so the corrosion front still spreads spatially while s is non-decreasing BY CONSTRUCTION.
#      D is a learnable positive per-channel diffusivity, reported alongside the results.
#   5. Appearance = a colour trajectory over the canvas: a global 3x3 matrix + bias generated
#      from alpha (identity-initialised) composed with a pixelwise MLP of (s(x), alpha, C(x)).
#   6. A context-derived gate exempts genuinely non-monotone regions (specular flecks, liquid)
#      via a small free-residual branch, so the monotone constraint is a prior, not a cage.
#
#   WHAT IS AND IS NOT GUARANTEED. The DEGRADATION STATE s is non-decreasing by construction:
#   the film never thins. APPEARANCE is deliberately NOT constrained to be monotone, because it
#   physically is not -- thin-film interference walks copper through gold -> orange -> deep red,
#   a path that reverses in individual colour channels. A model that forced monotone appearance
#   would be unable to represent the very sequence this dataset contains. So the guarantee is in
#   state space, and the appearance-space backslide statistic of E2 is an empirical measure, not
#   a tautology.
#
#   FALSIFIABLE PREDICTIONS: (i) lower fg-MSE than all three chemistry ancestors at a fraction
#   of KineticNet's size; (ii) EXACTLY zero backslide in state space at every horizon, and
#   markedly lower appearance backslide than the unconstrained baselines; (iii) an alpha(t) that
#   bends like a parabolic kinetic law rather than a straight line.
# ======================================================================================
class PatinaNet(nn.Module):
    kind = "direct"

    def __init__(self, channels=1, n_in=5, k_out=5, hid=32, trans_hid=64, gru=48, depth=2,
                 base="last"):
        super().__init__()
        # `base` = what the colour trajectory is applied to. The canvas (temporal median of the
        # context) is the natural "clean metal" reference, but on this data it is ~2 accelerated
        # units STALE, so a canvas-anchored model starts worse than persistence and must spend
        # capacity catching up. Anchoring the appearance on the last context frame instead starts
        # the model at the persistence baseline; the canvas is still used as the encoder's
        # reference so the network continues to see only dynamics. See Section 4.4.4.
        self.base_mode = base
        self.k, self.c = k_out, channels
        self.enc = nn.Sequential(enc_block(channels, hid), enc_block(hid, hid, 2),
                                 enc_block(hid, hid), enc_block(hid, hid, 2))
        self.to_t = nn.Conv2d(n_in * hid, trans_hid, 1)
        self.trans = nn.Sequential(*[CanvasNet._gsta(trans_hid) for _ in range(depth)])

        # --- local: one static susceptibility map + a gate + a small free residual ---
        self.rho_head = nn.Conv2d(trans_hid, 1, 3, padding=1)
        self.gate_head = nn.Conv2d(trans_hid, 1, 3, padding=1)
        self.free_head = nn.Conv2d(trans_hid, k_out * channels, 3, padding=1)
        nn.init.zeros_(self.free_head.weight); nn.init.zeros_(self.free_head.bias)

        # --- reaction-diffusion on the increment (Laplacian-initialised, positive D) ---
        lap = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]])
        self.lap = nn.Parameter(lap.view(1, 1, 3, 3))
        self.logD = nn.Parameter(torch.tensor([-2.0]))

        # --- global: monotone reaction coordinate ---
        self.gru = nn.GRUCell(hid, gru)
        self.rate = nn.Sequential(nn.Linear(gru, gru), nn.SiLU(), nn.Linear(gru, 1))
        self.color = nn.Sequential(nn.Linear(1, gru), nn.SiLU(),
                                   nn.Linear(gru, channels * channels + channels))
        nn.init.zeros_(self.color[-1].weight); nn.init.zeros_(self.color[-1].bias)

        # --- pixelwise appearance decoder: (state, alpha, canvas) -> colour delta ---
        self.palette = nn.Sequential(nn.Conv2d(2 + channels, hid, 1), nn.SiLU(),
                                     nn.Conv2d(hid, hid, 1), nn.SiLU(),
                                     nn.Conv2d(hid, channels, 1))
        nn.init.zeros_(self.palette[-1].weight); nn.init.zeros_(self.palette[-1].bias)

    def forward(self, context, k, target=None, tf_prob=0.0):
        B, n, C, H, W = context.shape
        canvas = context.median(dim=1).values                       # [B,C,H,W]
        z = self.enc((context - canvas.unsqueeze(1)).reshape(B * n, C, H, W))
        _, ch, h2, w2 = z.shape
        pooled = z.mean(dim=(2, 3)).reshape(B, n, ch)               # for the global branch
        zt = self.trans(self.to_t(z.reshape(B, n * ch, h2, w2)))    # [B,trans_hid,h2,w2]

        rho = F.softplus(self.rho_head(zt))                         # [B,1,h2,w2]  >= 0, static
        # exposed so the susceptibility map can be measured directly (diagnose_rho.py): the
        # claim that it is a specimen-specific prior is a claim about rho, not about the loss
        self.last_rho = rho
        gate = torch.sigmoid(self.gate_head(zt))                    # [B,1,h2,w2]
        free = self.free_head(zt).reshape(B, self.k, C, h2, w2)
        D = F.softplus(self.logD).view(1, -1, 1, 1)

        h = torch.zeros(B, self.gru.hidden_size, device=context.device)
        for t in range(n):
            h = self.gru(pooled[:, t], h)

        up = lambda x: F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False)
        gate_f = up(gate)
        anchor = context[:, -1] if self.base_mode == "last" else canvas
        s = torch.zeros(B, 1, h2, w2, device=context.device)
        alpha = torch.zeros(B, 1, device=context.device)
        preds, alphas, states = [], [], []
        for j in range(k):
            h = self.gru(torch.zeros_like(pooled[:, 0]), h)
            d_alpha = F.softplus(self.rate(h))                      # pace of the reaction, > 0
            alpha = alpha + d_alpha
            alphas.append(alpha)

            inc = rho * d_alpha.view(B, 1, 1, 1)                    # local rate x global pace
            inc = inc + D * F.conv2d(inc, self.lap, padding=1)      # front spreads...
            s = s + F.relu(inc)                                     # ...but s never decreases
            states.append(s)

            mb = self.color(alpha)                                  # global colour trajectory
            Mat = mb[:, :C * C].reshape(B, C, C) + torch.eye(C, device=context.device)
            bias = mb[:, C * C:].reshape(B, C, 1, 1)
            base = torch.einsum("bij,bjhw->bihw", Mat, anchor) + bias

            s_f = up(s)
            a_f = alpha.view(B, 1, 1, 1).expand(B, 1, H, W)
            aged = base + self.palette(torch.cat([s_f, a_f, anchor], 1))
            fj = up(free[:, min(j, self.k - 1)])   # held constant past the trained k
            preds.append((anchor + gate_f * (aged - anchor) + (1 - gate_f) * fj).clamp(0, 1))

        self.last_alpha = alpha
        self.last_alphas = torch.cat(alphas, 1) if alphas else None
        self.last_state = s
        self.last_states = torch.stack(states, 1) if states else None
        return torch.stack(preds, 1)


# ======================================================================================
# registry — 6 baselines + 5 novel + 3 chemistry + the proposed PatinaNet
#            (+ the ensemble, built separately from trained checkpoints)
# ======================================================================================
BASELINES = ["convlstm", "simvp1", "simvp2", "tau", "swinlstm", "predformer"]
TRAINFREE = ["extraplin", "extrapquad", "affinergb"]   # closed-form, zero-parameter baselines
NOVEL     = ["canvasnet", "warpnet", "spectralnet", "horizonnet", "probsimvp"]
CHEMICAL  = ["kineticnet", "reactdiff", "palettenet"]
PROPOSED  = ["patinanet"]
ENSEMBLE  = ["ensemble"]
ALL_MODELS = TRAINFREE + BASELINES + NOVEL + CHEMICAL + PROPOSED
ALL_MODELS_PLUS = ALL_MODELS + ENSEMBLE
ENSEMBLE_DEFAULT_MEMBERS = ["canvasnet", "warpnet", "patinanet"]

def build_model(name, channels, n, k, size):
    name = name.lower()
    if name == "convlstm":   return SizeAdapter(ConvLSTM(channels, hid=64, layers=2, patch=4), 4)
    if name == "swinlstm":
        return SizeAdapter(SwinLSTM(channels, dim=96, heads=4, win=4, patch=4), 16)
    if name == "simvp1":     return SimVP(channels, n, k, version=1)
    if name == "simvp2":     return SimVP(channels, n, k, version=2)
    if name == "tau":
        m = SimVP(channels, n, k, version=2)
        m.trans = nn.Sequential(*[TAUBlock(128) for _ in range(4)])
        return m
    if name == "predformer":
        p = 8; s = size + ((-size) % p)
        return SizeAdapter(PredFormerLite(channels, n, k, s, patch=p, dim=128, depth=3), p)
    if name == "canvasnet":  return CanvasNet(channels, n, k)
    if name == "warpnet":    return WarpNet(channels, n)
    if name == "spectralnet":
        s = size + ((-size) % 4)
        return SizeAdapter(SpectralNet(channels, n, k, s), 4)
    if name == "horizonnet": return HorizonNet(channels, n, k)
    if name == "probsimvp":  return ProbSimVP(channels, n, k)
    if name == "kineticnet": return KineticNet(channels, n, k)
    if name == "reactdiff":  return ReactDiffNet(channels, n)
    if name == "palettenet": return PaletteNet(channels, n, k)
    if name == "patinanet":  return PatinaNet(channels, n, k)
    if name == "extraplin":  return _PolyExtrapolation(degree=1)
    if name == "extrapquad": return _PolyExtrapolation(degree=2)
    if name == "affinergb":  return AffineRGBExtrapolation()
    raise ValueError(f"unknown model '{name}' (choose from {ALL_MODELS_PLUS})")


def build_ensemble(member_names, ckpts, channels, n, k, size, device="cpu"):
    """Load frozen member checkpoints and wrap them in the horizon-gated ensemble.

    Members are named by RUN DIRECTORY (e.g. "canvasnet_s0"), not by architecture, so the
    architecture is read back from the checkpoint's saved args rather than parsed out of the
    directory name -- which would break for any tag that is not "_s<digit>"."""
    members = []
    for nm, ck in zip(member_names, ckpts):
        blob = torch.load(ck, map_location=device)
        arch = blob.get("args", {}).get("model", nm)
        m = build_model(arch, channels, n, k, size)
        m.load_state_dict(blob["model"])
        m.eval()
        members.append(m)
    return HorizonGatedEnsemble(members, member_names, channels=channels, k_out=k)


# ======================================================================================
# CHEMICAL-AGING FAMILY — three CanvasNet descendants for surface-evolution forecasting
# (corrosion / tarnish / patina: appearance dynamics on a static scene)
# ======================================================================================
# 12) KineticNet — monotone degradation state
#   ASSUMPTION: chemical aging is (mostly) irreversible; film growth follows
#     monotone kinetics (parabolic/log laws). Video models that can "un-corrode"
#     waste capacity and flicker at long horizons.
#   MECHANISM: trunk predicts k per-pixel RATE maps; states = cumsum(softplus(rates))
#     -> monotone by construction. A pixelwise decoder maps (state, canvas) to an
#     appearance delta. A context-derived gate exempts non-monotone regions
#     (liquid, bubbles) via a small free-residual branch.
#   PREDICTION: best long-horizon stability + graceful extrapolation past trained k;
#     gate map should highlight liquid, not metal.
class KineticNet(nn.Module):
    kind = "direct"

    def __init__(self, channels=1, n_in=5, k_out=5, hid=32, trans_hid=128, depth=4):
        super().__init__()
        self.k = k_out
        self.enc = nn.Sequential(enc_block(channels, hid), enc_block(hid, hid, 2),
                                 enc_block(hid, hid), enc_block(hid, hid, 2))
        self.to_t = nn.Conv2d(n_in * hid, trans_hid, 1)
        self.trans = nn.Sequential(*[CanvasNet._gsta(trans_hid) for _ in range(depth)])
        self.from_t = nn.Conv2d(trans_hid, k_out * hid, 1)
        self.up = nn.Sequential(enc_block(hid, hid, 2, True), enc_block(hid, hid),
                                enc_block(hid, hid, 2, True))
        self.rate_head = nn.Conv2d(hid, 1, 3, padding=1)          # per-step rate (pre-softplus)
        self.free_head = nn.Conv2d(hid, channels, 3, padding=1)   # non-monotone residual
        self.gate_head = nn.Conv2d(hid, 1, 3, padding=1)          # 1 = trust monotone branch
        # pixelwise appearance decoder: (state, canvas) -> delta
        self.palette = nn.Sequential(nn.Conv2d(1 + channels, hid, 1), nn.SiLU(),
                                     nn.Conv2d(hid, hid, 1), nn.SiLU(),
                                     nn.Conv2d(hid, channels, 1))

    def forward(self, context, k, target=None, tf_prob=0.0):
        B, n, C, H, W = context.shape
        canvas = context.median(dim=1).values
        z = self.enc((context - canvas.unsqueeze(1)).reshape(B * n, C, H, W))
        _, ch, h2, w2 = z.shape
        z = self.from_t(self.trans(self.to_t(z.reshape(B, n * ch, h2, w2))))
        feat = self.up(z.reshape(B * k, ch, h2, w2))
        rates = F.softplus(self.rate_head(feat)).reshape(B, k, 1, H, W)
        states = torch.cumsum(rates, dim=1)                        # monotone degradation
        # Exposed so the state-space monotonicity check can be run on this model too, not
        # only on patinanet. Both carry a state-space guarantee, so refuting kineticnet's
        # card on an appearance statistic while exempting patinanet from the same statistic
        # would be an unequal test.
        self.last_states = states
        free = self.free_head(feat).reshape(B, k, C, H, W)
        gate = torch.sigmoid(self.gate_head(feat)).reshape(B, k, 1, H, W)
        preds = []
        for j in range(k):
            aged = self.palette(torch.cat([states[:, j], canvas], 1))
            preds.append((canvas + gate[:, j] * aged + (1 - gate[:, j]) * free[:, j]).clamp(0, 1))
        return torch.stack(preds, 1)


# 13) ReactDiffNet — learned reaction-diffusion propagator
#   ASSUMPTION: corrosion fronts SPREAD spatially (from edges/pits, autocatalytic),
#     i.e. reaction-diffusion dynamics — the standard electrochemical modeling frame.
#   MECHANISM: latent field h evolved k steps by an explicit PDE-style update
#     h <- h + f_react(h) + D * Laplacian(h), Laplacian-initialized depthwise conv,
#     learnable positive per-channel diffusivity D; decode each step over the canvas.
#   BACKING: reaction-diffusion corrosion models; PDE-Net / PhyDNet / PastNet
#     physical inductive biases; Neural Cellular Automata (local update rules).
#   PREDICTION: coherent front propagation; learned D is inspectable/reportable.
class ReactDiffNet(nn.Module):
    kind = "direct"

    def __init__(self, channels=1, n_in=5, hid=48):
        super().__init__()
        self.hid = hid
        self.enc = nn.Sequential(enc_block(channels * n_in, hid), enc_block(hid, hid, 2),
                                 enc_block(hid, hid))
        lap = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]])
        self.lap = nn.Parameter(lap.view(1, 1, 3, 3).repeat(hid, 1, 1, 1))
        self.logD = nn.Parameter(torch.full((hid,), -2.0))         # softplus -> positive D
        self.react = nn.Sequential(nn.Conv2d(hid, hid, 1), nn.SiLU(),
                                   nn.Conv2d(hid, hid, 3, padding=1), nn.SiLU(),
                                   nn.Conv2d(hid, hid, 1))
        self.dec = nn.Sequential(enc_block(hid, hid, 2, True), nn.Conv2d(hid, channels, 3, padding=1))

    def forward(self, context, k, target=None, tf_prob=0.0):
        B, n, C, H, W = context.shape
        canvas = context.median(dim=1).values
        h = self.enc((context - canvas.unsqueeze(1)).reshape(B, n * C, H, W))
        D = F.softplus(self.logD).view(1, -1, 1, 1)
        preds = []
        for _ in range(k):
            diff = F.conv2d(h, self.lap, padding=1, groups=self.hid)
            h = h + 0.2 * (self.react(h) + D * diff)               # explicit Euler step
            preds.append((canvas + self.dec(h)).clamp(0, 1))
        return torch.stack(preds, 1)


# 14) PaletteNet — global reaction coordinate + local texture
#   ASSUMPTION: tarnish/oxidation splits into (a) a GLOBAL color trajectory (thin-film
#     interference walks the whole plate through a color sequence) driven by one slow
#     reaction coordinate, and (b) LOCAL texture/defect evolution.
#   MECHANISM: a GRU advances a monotone scalar alpha per horizon step; an MLP maps
#     alpha to a global CxC color matrix + bias applied to the canvas; a light conv
#     stream adds local residual texture. alpha(t) is interpretable — compare its
#     shape against parabolic growth kinetics.
#   PREDICTION: near-best accuracy at the smallest parameter count on tarnish-style
#     data; alpha curve bends like a kinetic law, not a line.
class PaletteNet(nn.Module):
    kind = "direct"

    def __init__(self, channels=1, n_in=5, k_out=5, hid=32, gru=64):
        super().__init__()
        self.c = channels
        self.enc = nn.Sequential(enc_block(channels, hid), enc_block(hid, hid, 2),
                                 enc_block(hid, hid, 2))
        self.gru = nn.GRUCell(hid, gru)
        self.rate = nn.Sequential(nn.Linear(gru, gru), nn.SiLU(), nn.Linear(gru, 1))
        self.color = nn.Sequential(nn.Linear(1, gru), nn.SiLU(),
                                   nn.Linear(gru, channels * channels + channels))
        self.local = nn.Sequential(enc_block(channels * n_in, hid), enc_block(hid, hid),
                                   nn.Conv2d(hid, k_out * channels, 3, padding=1))
        self.n_in, self.k_out = n_in, k_out
        nn.init.zeros_(self.color[-1].weight); nn.init.zeros_(self.color[-1].bias)

    def forward(self, context, k, target=None, tf_prob=0.0):
        B, n, C, H, W = context.shape
        canvas = context.median(dim=1).values
        feats = self.enc(context.reshape(B * n, C, H, W)).mean(dim=(2, 3)).reshape(B, n, -1)
        h = torch.zeros(B, self.gru.hidden_size, device=context.device)
        for t in range(n):
            h = self.gru(feats[:, t], h)
        local = self.local(context.reshape(B, n * C, H, W)).reshape(B, self.k_out, C, H, W)
        alpha = torch.zeros(B, 1, device=context.device)
        preds = []
        for j in range(k):
            h = self.gru(torch.zeros_like(feats[:, 0]), h)
            alpha = alpha + F.softplus(self.rate(h))               # monotone reaction coordinate
            mb = self.color(alpha)
            Mat = mb[:, :C * C].reshape(B, C, C) + torch.eye(C, device=context.device)
            bias = mb[:, C * C:].reshape(B, C, 1, 1)
            base = torch.einsum("bij,bjhw->bihw", Mat, canvas) + bias
            preds.append((base + local[:, j % self.k_out]).clamp(0, 1))
        self.last_alpha = alpha
        return torch.stack(preds, 1)