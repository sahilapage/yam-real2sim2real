"""Small camera-only policy: 3 views + joint readings -> next 2 s of joint targets."""

import torch, torch.nn as nn, torchvision

CH, NQ, TRUTH = 20, 14, 7


class Policy(nn.Module):
    def __init__(self, d=384, enc=4, dec=4, weights=None):
        super().__init__()
        r = torchvision.models.resnet18(weights=None, norm_layer=torchvision.ops.FrozenBatchNorm2d)
        if weights:
            r.load_state_dict(torch.load(weights, map_location="cpu"), strict=False)
        self.cnn = nn.Sequential(*list(r.children())[:-2])
        self.proj = nn.Conv2d(512, d, 1)
        self.view = nn.Parameter(torch.randn(3, 1, d) * 0.02)
        self.pos = nn.Parameter(torch.randn(1, 60, d) * 0.02)
        self.st = nn.Sequential(nn.Linear(NQ, d), nn.GELU(), nn.Linear(d, d))
        self.aux_tok = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        L = lambda c: c(d, 8, d * 4, 0.1, "gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(L(nn.TransformerEncoderLayer), enc, enable_nested_tensor=False)
        self.dec = nn.TransformerDecoder(L(nn.TransformerDecoderLayer), dec)
        self.q = nn.Parameter(torch.randn(1, CH, d) * 0.02)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, NQ))
        self.aux = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, TRUTH))
        for k, n in (("qm", NQ), ("qs", NQ), ("dm", NQ), ("ds", NQ), ("tm", TRUTH), ("ts", TRUTH)):
            self.register_buffer(k, torch.zeros(n) if k[1] == "m" else torch.ones(n))
        self.register_buffer("im", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("isd", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, img, q):
        """img B,3,3,H,W in 0..1; q B,14 -> joint targets B,CH,14 (absolute) and normalised object poses"""
        B = len(img)
        f = self.proj(self.cnn((img.flatten(0, 1) - self.im) / self.isd))
        f = f.flatten(2).transpose(1, 2) + self.pos
        f = f.view(B, 3, 60, -1) + self.view
        m = self.enc(
            torch.cat([f.flatten(1, 2), self.st((q - self.qm) / self.qs)[:, None], self.aux_tok.expand(B, -1, -1)], 1)
        )
        h = self.dec(self.q.expand(B, -1, -1), m)
        base = q.clone()
        base[:, [6, 13]] = 0  # arms: offset from where they are; grippers: absolute
        return self.out(h) * self.ds + self.dm + base[:, None], self.aux(m[:, -1])
