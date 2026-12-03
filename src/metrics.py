"""Metrics for style quality, content preservation and coherence (my code; VGG-19 and CLIP weights are library)."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

STYLE_LAYERS = ["relu1_1", "relu2_1", "relu3_1", "relu4_1", "relu5_1"]


class Vgg19Features(nn.Module):
    """Frozen VGG-19. Returns the activations after the named ReLU layers for images in [0, 1]."""
    IDX = {"relu1_1": 1, "relu2_1": 6, "relu3_1": 11, "relu4_1": 20, "relu4_2": 22, "relu5_1": 29}

    def __init__(self, device):
        super().__init__()
        vgg = torchvision.models.vgg19(weights=torchvision.models.VGG19_Weights.IMAGENET1K_V1).features[:30]
        self.net = vgg.to(device).eval()
        for p in self.parameters():
            p.requires_grad = False
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))
        self.want = {v: k for k, v in self.IDX.items()}

    @torch.no_grad()
    def forward(self, x01):
        x = (x01 - self.mean) / self.std
        out = {}
        for i, layer in enumerate(self.net):
            x = layer(x)
            if i in self.want:
                out[self.want[i]] = x.clone()
        return out


def gram(f):
    """Gram matrix per image: (B, C, H, W) -> (B, C, C), normalised by C*H*W."""
    b, c, h, w = f.shape
    f = f.reshape(b, c, h * w)
    return f @ f.transpose(1, 2) / (c * h * w)


def mean_gram(feats_list):
    """Average Gram matrix over a set of reference images (one entry per style layer)."""
    return {k: torch.cat([gram(f[k]) for f in feats_list]).mean(0) for k in STYLE_LAYERS}


def gram_distance(feats, ref):
    """S1: for each layer ||G - G_ref||^2 / ||G_ref||^2, averaged over the 5 layers. Lower = closer to real paintings."""
    d = 0
    for k in STYLE_LAYERS:
        g = gram(feats[k])
        d = d + ((g - ref[k]) ** 2).sum((1, 2)) / (ref[k] ** 2).sum()
    return (d / len(STYLE_LAYERS)).cpu().numpy()
def pooled_features(feats):
    """Summarise each style layer by channel means and standard deviations -> (B, 2944) vector."""
    parts = []
    for k in STYLE_LAYERS:
        f = feats[k].flatten(2)
        parts += [f.mean(2), f.std(2)]
    return torch.cat(parts, 1)


class PaintingProbe:
    """Logistic regression: p(painting | image) = sigmoid(w . standardised_features + b)."""
    def fit(self, x_paint, x_photo, l2=1e-2, steps=400):
        x = torch.cat([x_paint, x_photo]).float()
        y = torch.cat([torch.ones(len(x_paint)), torch.zeros(len(x_photo))]).to(x.device)
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-6
        xs = (x - self.mu) / self.sd
        self.w = torch.zeros(xs.shape[1], device=x.device, requires_grad=True)
        self.b = torch.zeros(1, device=x.device, requires_grad=True)
        opt = torch.optim.Adam([self.w, self.b], lr=0.05)
        for _ in range(steps):
            loss = F.binary_cross_entropy_with_logits(xs @ self.w + self.b, y) + l2 * (self.w ** 2).sum()
            opt.zero_grad(); loss.backward(); opt.step()
        self.w, self.b = self.w.detach(), self.b.detach()
        return self

    def prob(self, x):
        return torch.sigmoid(((x.float() - self.mu) / self.sd) @ self.w + self.b).cpu().numpy()
def content_cosine(f_in, f_out):
    """C1: cosine similarity between relu4_2 feature maps of input and output (per image)."""
    a, b = f_in["relu4_2"].flatten(1), f_out["relu4_2"].flatten(1)
    return F.cosine_similarity(a, b, dim=1).cpu().numpy()


def gray(x):
    return (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2])[:, None]


def gaussian_blur(x, sigma):
    r = int(3 * sigma); k = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-k ** 2 / (2 * sigma ** 2)); k = k / k.sum()
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))


def sobel_magnitude(x):
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=x.device).view(1, 1, 3, 3)
    gx, gy = F.conv2d(x, kx, padding=1), F.conv2d(x, kx.transpose(2, 3), padding=1)
    return (gx ** 2 + gy ** 2).sqrt()


def edge_correlation(x_in, x_out, sigma=2.0):
    """C2: Pearson correlation of blurred Sobel edge maps of input and output (per image)."""
    a = sobel_magnitude(gaussian_blur(gray(x_in), sigma)).flatten(1)
    b = sobel_magnitude(gaussian_blur(gray(x_out), sigma)).flatten(1)
    a, b = a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)
    return ((a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1) + 1e-8)).cpu().numpy()


def high_frequency_ratio(x, cutoff=0.25):
    """H2: share of spectral energy (DC removed) at frequencies above `cutoff` cycles/pixel."""
    g = gray(x)[:, 0]
    g = g - g.mean((1, 2), keepdim=True)
    n = g.shape[-1]
    win = torch.hann_window(n, device=x.device)
    g = g * win[:, None] * win[None, :]                       # window: avoid fake edges at the border
    p = torch.fft.fft2(g).abs() ** 2
    fx = torch.fft.fftfreq(n, device=x.device)
    r = (fx[:, None] ** 2 + fx[None, :] ** 2).sqrt()
    return (p[:, r > cutoff].sum(1) / p.sum((1, 2)).clamp_min(1e-12)).cpu().numpy()


def style_uniformity(feats):
    """H1: mean pairwise relative Gram distance between the 4 quarters of relu3_1 (lower = same style everywhere)."""
    f = feats["relu3_1"]; h, w = f.shape[2] // 2, f.shape[3] // 2
    g = [gram(f[:, :, i:i + h, j:j + w]) for i in (0, h) for j in (0, w)]
    ds = []
    for a in range(4):
        for b in range(a + 1, 4):
            ds.append((g[a] - g[b]).flatten(1).norm(dim=1) / (0.5 * (g[a].flatten(1).norm(dim=1) + g[b].flatten(1).norm(dim=1))))
    return torch.stack(ds).mean(0).cpu().numpy()
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
CLIP_TEXT = {"vangogh": ["a painting by Van Gogh", "a photograph"], "ukiyoe": ["a Japanese ukiyo-e print", "a photograph"]}


def poly_kid(x, y):
    """Unbiased kernel MMD^2 with the cubic polynomial kernel k(a, b) = (a.b / d + 1)^3 (the KID statistic)."""
    d = x.shape[1]
    k = lambda a, b: (a @ b.T / d + 1) ** 3
    kxx, kyy, kxy = k(x, x), k(y, y), k(x, y)
    n, m = len(x), len(y)
    return float((kxx.sum() - kxx.diag().sum()) / (n * (n - 1)) + (kyy.sum() - kyy.diag().sum()) / (m * (m - 1)) - 2 * kxy.mean())


class Evaluator:
    def __init__(self, device, clip_path):
        from transformers import CLIPModel, CLIPTokenizer
        self.dev = device
        self.vgg = Vgg19Features(device)
        self.clip = CLIPModel.from_pretrained(clip_path).to(device).eval()
        self.tok = CLIPTokenizer.from_pretrained(clip_path)
        self.styles = {}

    def _vgg(self, x, bs=16):
        outs = [self.vgg(x[i:i + bs].to(self.dev)) for i in range(0, len(x), bs)]
        return {k: torch.cat([o[k] for o in outs]) for k in outs[0]}

    @torch.no_grad()
    def clip_image(self, x, bs=32):
        res = []
        for i in range(0, len(x), bs):
            b = F.interpolate(x[i:i + bs].to(self.dev), size=(224, 224), mode="bicubic", antialias=True, align_corners=False).clamp(0, 1)
            b = (b - torch.tensor(CLIP_MEAN, device=self.dev).view(1, 3, 1, 1)) / torch.tensor(CLIP_STD, device=self.dev).view(1, 3, 1, 1)
            e = self.clip.get_image_features(pixel_values=b)
            e = e if torch.is_tensor(e) else (getattr(e, "image_embeds", None) if getattr(e, "image_embeds", None) is not None else e.pooler_output)
            res.append(F.normalize(e.float(), dim=-1))
        return torch.cat(res)

    @torch.no_grad()
    def clip_text(self, texts):
        t = self.tok(texts, padding=True, return_tensors="pt").to(self.dev)
        e = self.clip.get_text_features(**t)
        e = e if torch.is_tensor(e) else (getattr(e, "text_embeds", None) if getattr(e, "text_embeds", None) is not None else e.pooler_output)
        return F.normalize(e.float(), dim=-1)

    def _summaries(self, x, bs=16):
        """Pooled features and Gram matrices of a set of images, computed batch by batch (keeps memory small)."""
        pooled, grams = [], {k: [] for k in STYLE_LAYERS}
        for i in range(0, len(x), bs):
            f = self.vgg(x[i:i + bs].to(self.dev))
            pooled.append(pooled_features(f))
            for k in STYLE_LAYERS:
                grams[k].append(gram(f[k]))
        return torch.cat(pooled), {k: torch.cat(v) for k, v in grams.items()}

    def fit_style(self, style, paint_train, photo_train, paint_test, photo_test):
        """Build everything that depends on a style from REAL images: reference Gram, painting probe, CLIP reference."""
        p_tr_p, _ = self._summaries(paint_train)
        p_tr_h, _ = self._summaries(photo_train)
        p_te_p, g_te_p = self._summaries(paint_test)
        p_te_h, _ = self._summaries(photo_test)
        probe = PaintingProbe().fit(p_tr_p, p_tr_h)
        pa, ph = probe.prob(p_te_p), probe.prob(p_te_h)
        acc = float(((pa > 0.5).sum() + (ph <= 0.5).sum()) / (len(pa) + len(ph)))
        ref = {k: g_te_p[k].mean(0) for k in STYLE_LAYERS}          # mean Gram matrix of held-out real paintings
        self.styles[style] = dict(ref=ref, probe=probe, clip_ref=self.clip_image(paint_test),
                                  text=self.clip_text(CLIP_TEXT[style]), probe_heldout_accuracy=acc)
        return acc

    def score(self, style, x_out, x_in=None, chunk=24):
        """All per-image metrics for outputs (N, 3, 256, 256) in [0, 1]; x_in = the input photos.
        Works in chunks of `chunk` images so that VGG feature maps never fill the GPU."""
        parts = [self._score_chunk(style, x_out[i:i + chunk], None if x_in is None else x_in[i:i + chunk])
                 for i in range(0, len(x_out), chunk)]
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

    def _score_chunk(self, style, x_out, x_in=None):
        st = self.styles[style]
        f_out = self._vgg(x_out)
        xo = x_out.to(self.dev)
        ce = self.clip_image(x_out)
        res = dict(S1_gram=gram_distance(f_out, st["ref"]), S2_probe=st["probe"].prob(pooled_features(f_out)),
                   H1_uniformity=style_uniformity(f_out), H2_hf=high_frequency_ratio(xo),
                   clip_style=torch.softmax(100 * ce @ st["text"].T, dim=1)[:, 0].cpu().numpy())
        if x_in is not None:
            f_in = self._vgg(x_in)
            res["C1_content"] = content_cosine(f_in, f_out)
            res["C2_edges"] = edge_correlation(x_in.to(self.dev), xo)
            res["clip_sim"] = (self.clip_image(x_in) * ce).sum(1).cpu().numpy()
        return res

    def kid(self, style, x_out):
        return poly_kid(self.clip_image(x_out), self.styles[style]["clip_ref"])
