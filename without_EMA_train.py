import os
import torch
import torch.nn.functional as F
from torch.autograd import grad
from torch.amp import autocast, GradScaler
import torchvision.utils as vutils
from tqdm.auto import tqdm
from olb_but_gold_models import PixelGANAutoencoder, LatentDiscriminator
from data_preparing import get_loader

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_DIR = r"C:\Users\Dell\OneDrive\Desktop\Real Images"

# Hyperparameters
BATCH_SIZE = 32
Z_DIM = 400
LR = 1e-4
EPOCHS = 350
PRETRAIN_EPOCHS = 25

GP_FREQ = 4
LAMBDA_GP = 10.0
LAMBDA_RECON = 1.0
LAMBDA_ADV = 0.03
LAMBDA_LATENT = 0.05

SAMPLE_DIR = "samples"
CKPT_DIR = "checkpoints"

os.makedirs(SAMPLE_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

# --- Helper Functions ---

def gradient_penalty(disc, real, fake):
    B = real.size(0)
    alpha = torch.rand(B, 1, device=real.device)
    inter = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    d_inter = disc(inter)

    grads = grad(
        outputs=d_inter,
        inputs=inter,
        grad_outputs=torch.ones_like(d_inter),
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]

    grads = grads.view(B, -1)
    gp = ((grads.norm(2, dim=1) - 1) ** 2).mean()
    return gp

# update_ema ֆունկցիան հեռացված է

@torch.no_grad()
def sample_images(ae, epoch, n=9): # Այժմ օգտագործում է հիմնական ae-ն
    ae.eval()
    z = torch.randn(n, Z_DIM, device=DEVICE)
    logits = ae.decode(z)
    imgs = torch.sigmoid(logits)
    grid = vutils.make_grid(imgs, nrow=3)
    out = os.path.join(SAMPLE_DIR, f"epoch_{epoch}.png")
    vutils.save_image(grid, out)
    print(f"[SAMPLES] → {out}")

def save_checkpoint(epoch, ae, disc, opt_ae, opt_disc):
    ckpt = {
        "epoch": epoch,
        "ae": ae.state_dict(),
        "disc": disc.state_dict(),
        "opt_ae": opt_ae.state_dict(),
        "opt_disc": opt_disc.state_dict(),
    }
    path = os.path.join(CKPT_DIR, f"pixelgan_epoch_{epoch}.pth")
    torch.save(ckpt, path)
    print(f"[CKPT] → {path}")

# --- Main Training Loop ---

def train():
    loader = get_loader(DATA_DIR, batch_size=BATCH_SIZE)

    ae = PixelGANAutoencoder(Z_DIM).to(DEVICE)
    # ae_ema-ի ստեղծումը հեռացված է

    disc = LatentDiscriminator(Z_DIM).to(DEVICE)

    opt_ae = torch.optim.Adam(ae.parameters(), lr=LR, betas=(0.5, 0.999))
    opt_disc = torch.optim.Adam(disc.parameters(), lr=LR, betas=(0.5, 0.999))

    scaler = GradScaler()

    for epoch in range(1, EPOCHS + 1):
        ae.train() # Համոզվում ենք, որ մոդելը train ռեժիմում է
        pbar = tqdm(loader, desc=f"Epoch {epoch}/{EPOCHS}")

        for step, imgs in enumerate(pbar):
            imgs = imgs.to(DEVICE)
            B = imgs.size(0)

            # 1. Train Latent Discriminator
            if epoch > PRETRAIN_EPOCHS:
                z_real = torch.randn(B, Z_DIM, device=DEVICE)
                with torch.no_grad():
                    z_fake = ae.encode(imgs).detach()

                d_real = disc(z_real)
                d_fake = disc(z_fake)

                if step % GP_FREQ == 0:
                    gp = gradient_penalty(disc, z_real, z_fake)
                else:
                    gp = torch.tensor(0.0, device=DEVICE)

                loss_d = (d_fake.mean() - d_real.mean()) + LAMBDA_GP * gp

                opt_disc.zero_grad(set_to_none=True)
                loss_d.backward()
                opt_disc.step()
            else:
                loss_d = torch.tensor(0.0, device=DEVICE)

            # 2. Train Autoencoder (AE)
            with autocast(device_type="cuda", dtype=torch.float16):
                z_latent, logits = ae(imgs)

                recon_l1 = F.l1_loss(torch.sigmoid(logits), imgs)
                recon_bce = F.binary_cross_entropy_with_logits(logits, imgs)
                recon = 0.4 * recon_l1 + 0.6 * recon_bce

                if epoch > PRETRAIN_EPOCHS:
                    adv = -disc(z_latent).mean()
                else:
                    adv = torch.tensor(0.0, device=DEVICE)

                z_mean = z_latent.mean(dim=0)
                z_std = z_latent.std(dim=0) + 1e-6
                gauss_reg = (z_mean ** 2).mean() + ((z_std - 1) ** 2).mean()
                latent_reg = gauss_reg + (0.1 * z_latent.pow(2).mean())

                total_ae_loss = (
                    LAMBDA_RECON * recon +
                    LAMBDA_ADV * adv +
                    LAMBDA_LATENT * latent_reg
                )

            opt_ae.zero_grad(set_to_none=True)
            scaler.scale(total_ae_loss).backward()
            scaler.step(opt_ae)
            scaler.update()

            # update_ema(ae_ema, ae, EMA_DECAY) կանչը հեռացված է

            pbar.set_postfix({
                "D": f"{loss_d.item():.3f}",
                "Rec": f"{recon.item():.3f}",
                "Adv": f"{adv.item():.3f}",
                "Lat": f"{latent_reg.item():.3f}",
            })

        # Նկարների ստեղծում հիմնական ae-ով
        sample_images(ae, epoch, n=9)
        
        if epoch >= 100 and epoch % 5 == 0:
            save_checkpoint(epoch, ae, disc, opt_ae, opt_disc)

if __name__ == "__main__":
    train()