import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.spectral_norm as spectral_norm


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(ch)
        self.act = nn.LeakyReLU(0.2)

    def forward(self, x):
        h = self.conv1(x)
        h = self.bn1(h)
        h = self.act(h)
        h = self.conv2(h)
        h = self.bn2(h)
        return self.act(h + x)

class InceptionCell(nn.Module):
    def __init__(self, inp, f1, f3r, f3, f5r, f5, fpool):
        super().__init__()
        self.b1_conv = nn.Conv2d(inp, f1, 1)
        self.b1_bn = nn.BatchNorm2d(f1)
        
        self.b2_conv1 = nn.Conv2d(inp, f3r, 1)
        self.b2_bn1 = nn.BatchNorm2d(f3r)
        self.b2_conv2 = nn.Conv2d(f3r, f3, 3, padding=1)
        self.b2_bn2 = nn.BatchNorm2d(f3)

        self.b3_conv1 = nn.Conv2d(inp, f5r, 1)
        self.b3_bn1 = nn.BatchNorm2d(f5r)
        self.b3_conv2 = nn.Conv2d(f5r, f5, 3, padding=1)
        self.b3_bn2 = nn.BatchNorm2d(f5)
        self.b3_conv3 = nn.Conv2d(f5, f5, 3, padding=1)
        self.b3_bn3 = nn.BatchNorm2d(f5)

        self.b4_pool = nn.MaxPool2d(3, stride=1, padding=1)
        self.b4_conv = nn.Conv2d(inp, fpool, 1)
        self.b4_bn = nn.BatchNorm2d(fpool)

        self.act = nn.LeakyReLU(0.2)

    def forward(self, x):
        out1 = self.act(self.b1_bn(self.b1_conv(x)))
        out2 = self.act(self.b2_bn1(self.b2_conv1(x)))
        out2 = self.act(self.b2_bn2(self.b2_conv2(out2)))
        out3 = self.act(self.b3_bn1(self.b3_conv1(x)))
        out3 = self.act(self.b3_bn2(self.b3_conv2(out3)))
        out3 = self.act(self.b3_bn3(self.b3_conv3(out3)))
        out4 = self.b4_pool(x)
        out4 = self.act(self.b4_bn(self.b4_conv(out4)))
        return torch.cat([out1, out2, out3, out4], dim=1)

#Encoder

class Encoder(nn.Module):
    def __init__(self, z_dim=150):
        super().__init__()
        self.inc1 = InceptionCell(3, 64, 64, 32, 32, 32, 32)
        self.inc2 = InceptionCell(160, 32, 32, 32, 16, 16, 16)
        self.inc3 = InceptionCell(96, 32, 32, 32, 16, 16, 16)        
        self.res = ResBlock(96)
        self.conv1 = nn.Conv2d(96, 256, 4, 2, 1)
        self.bn1   = nn.BatchNorm2d(256)
        self.conv2 = nn.Conv2d(256, 512, 4, 2, 1)
        self.bn2   = nn.BatchNorm2d(512)
        self.conv3 = nn.Conv2d(512, 512, 4, 2, 1)
        self.bn3   = nn.BatchNorm2d(512)
        self.conv4 = nn.Conv2d(512, 768, 3, 2, 1)
        self.bn4   = nn.BatchNorm2d(768)
        self.pool = nn.AdaptiveAvgPool2d((5, 3)) 
        self.fc1 = nn.Linear(768 * 5 * 3, 4096)
        self.fc3 = nn.Linear(4096, z_dim)
        self.act = nn.LeakyReLU(0.2)

    def forward(self, x):
        x = self.inc1(x)
        x = self.inc2(x)
        x = self.inc3(x) 
        x = self.res(x)
        x = self.act(self.bn1(self.conv1(x)))
        x = self.act(self.bn2(self.conv2(x)))
        x = self.act(self.bn3(self.conv3(x)))
        x = self.act(self.bn4(self.conv4(x)))
        x = self.pool(x)
        x = x.view(x.size(0), -1) 
        x = self.act(self.fc1(x))
        z = self.fc3(x)
        return z




class MaskedConv2d(nn.Conv2d):
    """
    Column-major autoregressive mask:
    - Columns: left -> right
    - Within a column: bottom -> top

    For current pixel (i, j), allowed "past" pixels are:
      - any pixel in columns < j  (left columns)
      - pixels in same column j with row > i (below)
    """
    def __init__(self, in_c, out_c, ks, mask_type='B', **kw):
        super().__init__(in_c, out_c, ks, **kw)

        mask = torch.ones_like(self.weight)  # (out_c, in_c, ks, ks)
        _, _, Hk, Wk = mask.size()
        yc, xc = Hk // 2, Wk // 2  # center of kernel

        # Build mask for column-major ordering
        for ky in range(Hk):
            for kx in range(Wk):
                dy = ky - yc
                dx = kx - xc

                allow = True

                if dx < 0:
                    # left columns are always "past"
                    allow = True
                elif dx > 0:
                    # right columns are "future"
                    allow = False
                else:
                    # dx == 0 (same column): only below pixels are "past"
                    if dy > 0:
                        allow = True
                    elif dy < 0:
                        allow = False
                    else:
                        # dy == 0 and dx == 0 => current pixel itself
                        if mask_type == 'A':
                            allow = False
                        else:
                            allow = True

                if not allow:
                    mask[:, :, ky, kx] = 0.0

        self.register_buffer("mask_buffer", mask)

    def forward(self, x):
        w = self.weight * self.mask_buffer
        return F.conv2d(x, w, self.bias, self.stride, self.padding, self.dilation, self.groups)


class GatedMaskedConv2d(nn.Module):
    def __init__(self, in_c, out_c, ks=5, mask_type='B'):
        super().__init__()
        pad = ks // 2
        self.conv = MaskedConv2d(in_c, out_c * 2, ks, padding=pad, mask_type=mask_type)

    def forward(self, x):
        h = self.conv(x)
        c = h.size(1) // 2
        return torch.tanh(h[:, :c]) * torch.sigmoid(h[:, c:])


class PixelPPBlock(nn.Module):
    def __init__(self, ch, ks=5):
        super().__init__()
        # In PixelCNN-style stacks, blocks are typically type 'B'
        self.c1 = GatedMaskedConv2d(ch, ch, ks=ks, mask_type='B')
        self.c2 = GatedMaskedConv2d(ch, ch, ks=ks, mask_type='B')
        self.alpha = nn.Parameter(torch.tensor(0.3))

    def forward(self, x):
        return x + self.alpha * self.c2(self.c1(x))


class PixelCNNDecoder(nn.Module):
    def __init__(self, z_dim=150, base=256, H=178, W=218, pp_kernel=5):
        super().__init__()
        self.H, self.W = H, W
        self.H0, self.W0 = H // 2, W // 2

        self.fc = nn.Linear(z_dim, base * self.H0 * self.W0)
        self.ups = nn.Upsample(scale_factor=2, mode="nearest")

        # First masked conv should be type 'A'
        self.init_conv = MaskedConv2d(base, base, 3, padding=1, mask_type='A')
        self.init_act = nn.LeakyReLU(0.2, inplace=True)

        self.pixel_blocks = nn.ModuleList([PixelPPBlock(base, ks=pp_kernel) for _ in range(8)])
        self.to_rgb = nn.Conv2d(base, 3, 1)

    def forward(self, z):
        B = z.size(0)
        x = self.fc(z).view(B, -1, self.H0, self.W0)
        x = self.ups(x)

        # ideally should already be (80, 50), but keep safety
        if x.shape[2:] != (self.H, self.W):
            x = F.interpolate(x, size=(self.H, self.W), mode='bilinear', align_corners=False)

        x = self.init_act(self.init_conv(x))
        for block in self.pixel_blocks:
            x = block(x)

        return self.to_rgb(x)


#Autoencoder

class PixelGANAutoencoder(nn.Module):
    def __init__(self, z_dim=150):
        super().__init__()
        self.encoder = Encoder(z_dim)
        self.decoder = PixelCNNDecoder(z_dim, pp_kernel=5)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        z = self.encode(x)
        logits = self.decode(z)
        return z, logits
    


class ResLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.l1 = spectral_norm(nn.Linear(in_features, out_features))
        self.l2 = spectral_norm(nn.Linear(out_features, out_features))
        self.shortcut = spectral_norm(nn.Linear(in_features, out_features)) if in_features != out_features else nn.Identity()
        self.act = nn.LeakyReLU(0.2)

    def forward(self, x):
        h = self.act(self.l1(x))
        h = self.l2(h)
        return self.act(h + self.shortcut(x))

class LatentDiscriminator(nn.Module):
    def __init__(self, z_dim=150):
        super().__init__()
        self.fc_init = spectral_norm(nn.Linear(z_dim, 600))
        self.act_init = nn.LeakyReLU(0.2)
        self.layer1 = ResLinear(600, 1024)
        self.layer2 = ResLinear(1024, 1024)
        self.layer3 = ResLinear(1024, 512)
        self.layer4 = ResLinear(512, 256)
        self.fc_final1 = spectral_norm(nn.Linear(256, 128))
        self.act_final = nn.LeakyReLU(0.2, inplace=True)
        self.dropout = nn.Dropout(0.2)
        self.fc_final2 = spectral_norm(nn.Linear(128, 1))

    def forward(self, z):
        if z.dim() > 2:
            z = z.view(z.size(0), -1)
        x = self.fc_init(z)
        x = self.act_init(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.fc_final1(x)
        x = self.act_final(x)
        x = self.dropout(x)
        x = self.fc_final2(x)
        return x