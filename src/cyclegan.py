"""CycleGAN, written for this project (my code). Domain A = paintings, domain B = photos.
Names: G_p2a turns a photo into a painting, G_a2p turns a painting into a photo,
D_a judges paintings (real or generated), D_p judges photos."""
import argparse, csv, itertools, json, os, random, time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResnetBlock(nn.Module):
    """y = x + f(x), where f is conv -> norm -> ReLU -> conv -> norm."""
    def __init__(self, dim):
        super().__init__()
        self.f = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(dim, dim, 3), nn.InstanceNorm2d(dim), nn.ReLU(True),
            nn.ReflectionPad2d(1), nn.Conv2d(dim, dim, 3), nn.InstanceNorm2d(dim))

    def forward(self, x):
        return x + self.f(x)


class ResnetGenerator(nn.Module):
    """256x256 image in [-1, 1] -> 256x256 image in [-1, 1]: 7x7 conv, 2 downsamples, residual blocks, 2 upsamples."""
    def __init__(self, ngf=64, n_blocks=6):
        super().__init__()
        layers = [nn.ReflectionPad2d(3), nn.Conv2d(3, ngf, 7), nn.InstanceNorm2d(ngf), nn.ReLU(True)]
        for i in range(2):                      # shrink: 256 -> 128 -> 64, channels 64 -> 128 -> 256
            m = 2 ** i
            layers += [nn.Conv2d(ngf * m, ngf * m * 2, 3, stride=2, padding=1), nn.InstanceNorm2d(ngf * m * 2), nn.ReLU(True)]
        layers += [ResnetBlock(ngf * 4) for _ in range(n_blocks)]
        for i in range(2):                      # grow back: 64 -> 128 -> 256, channels 256 -> 128 -> 64
            m = 2 ** (2 - i)
            layers += [nn.ConvTranspose2d(ngf * m, ngf * m // 2, 3, stride=2, padding=1, output_padding=1),
                       nn.InstanceNorm2d(ngf * m // 2), nn.ReLU(True)]
        layers += [nn.ReflectionPad2d(3), nn.Conv2d(ngf, 3, 7), nn.Tanh()]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
class PatchDiscriminator(nn.Module):
    """70x70 PatchGAN: outputs a (1, 30, 30) grid of real/fake scores for a 256x256 input."""
    def __init__(self, ndf=64):
        super().__init__()
        def block(i, o, stride, norm=True):
            return [nn.Conv2d(i, o, 4, stride, 1)] + ([nn.InstanceNorm2d(o)] if norm else []) + [nn.LeakyReLU(0.2, True)]
        self.net = nn.Sequential(*block(3, ndf, 2, norm=False), *block(ndf, ndf * 2, 2), *block(ndf * 2, ndf * 4, 2),
                                 *block(ndf * 4, ndf * 8, 1), nn.Conv2d(ndf * 8, 1, 4, 1, 1))

    def forward(self, x):
        return self.net(x)


def init_weights(m):
    """Small random weights, as in the CycleGAN paper (normal with std 0.02)."""
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0.0, 0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
def l1(a, b):
    """Mean absolute difference between two image batches (used for cycle and identity)."""
    return (a - b).abs().mean()


def lsgan_discriminator_loss(score_real, score_fake):
    """Detective: wants D(real) -> 1 and D(fake) -> 0.  0.5 * [(D(real)-1)^2 + D(fake)^2]."""
    return 0.5 * (((score_real.float() - 1) ** 2).mean() + (score_fake.float() ** 2).mean())


def lsgan_generator_loss(score_fake):
    """Forger: wants the detective to say 1 for its fakes.  (D(fake)-1)^2."""
    return ((score_fake.float() - 1) ** 2).mean()


class ImagePool:
    """Keeps the last `size` generated images. The detective is trained on a mix of new and old fakes,
    which stops it from forgetting old tricks of the forger and makes training more stable."""
    def __init__(self, size):
        self.size, self.items = size, []

    def query(self, batch):
        if self.size == 0:
            return batch
        out = []
        for img in batch.split(1):               # one image at a time
            if len(self.items) < self.size:
                self.items.append(img.clone()); out.append(img)
            elif random.random() < 0.5:           # half of the time: hand back an old fake, store the new one
                k = random.randrange(self.size)
                out.append(self.items[k].clone()); self.items[k] = img.clone()
            else:
                out.append(img)
        return torch.cat(out, 0)
def set_requires_grad(nets, flag):
    for n in nets:
        for p in n.parameters():
            p.requires_grad = flag


def infinite(loader):
    while True:
        for batch in loader:
            yield batch


def train(style, cfg, ckpt_dir, out_dir):
    from src.common import set_seed, write_json
    from src.data import ImageFolderDataset, painting_paths, photo_paths
    dev = "cuda"
    torch.backends.cudnn.benchmark = True
    set_seed(cfg["seed"])
    steps = cfg["gan_steps"]
    ckpt_dir, out_dir = Path(ckpt_dir), Path(out_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True); out_dir.mkdir(parents=True, exist_ok=True)

    G_p2a, G_a2p = (ResnetGenerator(64, cfg["gan_blocks"]).to(dev) for _ in range(2))
    D_a, D_p = PatchDiscriminator().to(dev), PatchDiscriminator().to(dev)
    for net in (G_p2a, G_a2p, D_a, D_p):
        net.apply(init_weights)
    opt_G = torch.optim.Adam(itertools.chain(G_p2a.parameters(), G_a2p.parameters()), lr=cfg["gan_lr"], betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(itertools.chain(D_a.parameters(), D_p.parameters()), lr=cfg["gan_lr"], betas=(0.5, 0.999))
    half = steps // 2                              # constant learning rate, then linear decay to 0
    decay = lambda s: 1.0 if s < half else max(0.0, 1.0 - (s - half) / max(1, steps - half))
    sch_G = torch.optim.lr_scheduler.LambdaLR(opt_G, decay)
    sch_D = torch.optim.lr_scheduler.LambdaLR(opt_D, decay)

    step, train_seconds = 0, 0.0
    last = ckpt_dir / "last.pt"
    if last.exists():                              # resume after an interruption
        ck = torch.load(last, map_location=dev)
        for net, key in ((G_p2a, "G_p2a"), (G_a2p, "G_a2p"), (D_a, "D_a"), (D_p, "D_p")):
            net.load_state_dict(ck[key])
        for o, key in ((opt_G, "opt_G"), (opt_D, "opt_D"), (sch_G, "sch_G"), (sch_D, "sch_D")):
            o.load_state_dict(ck[key])
        step, train_seconds = ck["step"], ck["train_seconds"]
        print(f"resumed from step {step}", flush=True)

    mk = lambda paths: infinite(torch.utils.data.DataLoader(ImageFolderDataset(paths, cfg["image_size"]), batch_size=1,
                                shuffle=True, num_workers=4, drop_last=True, persistent_workers=True))
    it_a, it_p = mk(painting_paths(style, "train")), mk(photo_paths("train"))
    pool_a, pool_p = ImagePool(cfg["gan_pool"]), ImagePool(cfg["gan_pool"])
    lam_cyc, lam_idt = cfg["gan_lambda_cycle"], cfg["gan_lambda_identity"]

    log_path = out_dir / "loss_log.csv"
    new_log = not log_path.exists()
    log = open(log_path, "a", newline=""); writer = csv.writer(log)
    if new_log:
        writer.writerow(["step", "loss_G", "adv", "cycle", "identity", "loss_D", "lr", "train_seconds"])

    acc = dict(loss_G=0.0, adv=0.0, cycle=0.0, identity=0.0, loss_D=0.0); n_acc = 0
    t_last = time.time()
    while step < steps:
        real_a, real_p = next(it_a).to(dev), next(it_p).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            # ---- forger update (detectives frozen) ----
            set_requires_grad([D_a, D_p], False)
            fake_a, fake_p = G_p2a(real_p), G_a2p(real_a)            # photo -> painting, painting -> photo
            rec_p, rec_a = G_a2p(fake_a), G_p2a(fake_p)              # translate back: the round trip
            idt_a, idt_p = G_p2a(real_a), G_a2p(real_p)              # identity: a painting through the painter
            adv = lsgan_generator_loss(D_a(fake_a)) + lsgan_generator_loss(D_p(fake_p))
            cyc = l1(rec_p.float(), real_p) + l1(rec_a.float(), real_a)
            idt = l1(idt_a.float(), real_a) + l1(idt_p.float(), real_p)
            loss_G = adv + lam_cyc * cyc + lam_idt * idt
        opt_G.zero_grad(set_to_none=True); loss_G.backward(); opt_G.step()

        with torch.autocast("cuda", dtype=torch.bfloat16):
            # ---- detective update ----
            set_requires_grad([D_a, D_p], True)
            fa, fp = pool_a.query(fake_a.detach()), pool_p.query(fake_p.detach())
            loss_D = (lsgan_discriminator_loss(D_a(real_a), D_a(fa)) + lsgan_discriminator_loss(D_p(real_p), D_p(fp)))
        opt_D.zero_grad(set_to_none=True); loss_D.backward(); opt_D.step()
        sch_G.step(); sch_D.step(); step += 1

        for k, v in dict(loss_G=loss_G, adv=adv, cycle=cyc, identity=idt, loss_D=loss_D).items():
            acc[k] += float(v.detach())
        n_acc += 1
        if step % 100 == 0 or step == steps:
            now = time.time(); train_seconds += now - t_last; t_last = now
            writer.writerow([step] + [round(acc[k] / n_acc, 5) for k in ("loss_G", "adv", "cycle", "identity", "loss_D")]
                            + [opt_G.param_groups[0]["lr"], round(train_seconds, 1)]); log.flush()
            print(f"step {step}/{steps} G={acc['loss_G']/n_acc:.3f} cyc={acc['cycle']/n_acc:.3f} D={acc['loss_D']/n_acc:.3f} "
                  f"{train_seconds/step*1000 if step else 0:.0f} ms/step", flush=True)
            acc = {k: 0.0 for k in acc}; n_acc = 0
        if step in cfg["gan_snapshots"]:
            torch.save(G_p2a.state_dict(), ckpt_dir / f"G_p2a_step{step}.pt")
        if step % cfg["gan_save_every"] == 0 or step == steps:
            tmp = ckpt_dir / "last.pt.tmp"
            torch.save(dict(step=step, train_seconds=train_seconds, G_p2a=G_p2a.state_dict(), G_a2p=G_a2p.state_dict(),
                            D_a=D_a.state_dict(), D_p=D_p.state_dict(), opt_G=opt_G.state_dict(), opt_D=opt_D.state_dict(),
                            sch_G=sch_G.state_dict(), sch_D=sch_D.state_dict()), tmp)
            os.replace(tmp, last)

    torch.save(G_p2a.state_dict(), ckpt_dir / "G_p2a_final.pt")
    torch.save(G_a2p.state_dict(), ckpt_dir / "G_a2p_final.pt")
    write_json(ckpt_dir / "done.json", dict(style=style, steps=steps, train_seconds=train_seconds,
               gpu=torch.cuda.get_device_name(0), peak_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
               params_generator=sum(p.numel() for p in G_p2a.parameters()),
               params_discriminator=sum(p.numel() for p in D_a.parameters())))
    print("done", flush=True)


@torch.no_grad()
def translate(G, x01, device="cuda"):
    """Photo batch in [0, 1] -> stylised batch in [0, 1]."""
    G.eval()
    y = G(x01.to(device) * 2 - 1)
    return ((y.float() + 1) / 2).clamp(0, 1).cpu()


def load_generator(path, n_blocks=6, device="cuda"):
    G = ResnetGenerator(64, n_blocks).to(device)
    G.load_state_dict(torch.load(path, map_location=device))
    return G.eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--style", required=True)
    ap.add_argument("--cfg", required=True, help="path to results/config.json")
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    train(a.style, json.load(open(a.cfg)), a.ckpt_dir, a.out_dir)
