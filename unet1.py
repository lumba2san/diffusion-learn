import torch 
from torch import nn
import math

class PositionalEmbedding(nn.Module):
    def __init__(self, total_step, embedding_dim):
        super().__init__()
        self.positional_embedding = nn.Embedding(total_step, embedding_dim)

    def forward(self, x):
        x = self.positional_embedding(x)
        return x[:, :, None, None]

class SinusoidalPositionEmbedding(nn.Module):
    def __init__(self, total_step, embedding_dim):
        super().__init__()
        self.dim = embedding_dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10_000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings[:, :, None, None]

class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch, step_embedding, dropout=0.0):
        super().__init__()

        self.step_emb_transform = nn.Sequential(
            nn.Conv2d(step_embedding, out_ch, kernel_size=1),
        )

        self.block1 = nn.Sequential(
            nn.BatchNorm2d(num_features=out_ch * 2),
            nn.Conv2d(out_ch * 2, out_ch, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.block2 = nn.Sequential(
            nn.BatchNorm2d(num_features=out_ch),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.scale = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1)

    def forward(self, x, prev_x, t):

        t = self.step_emb_transform(t)

        x = self.scale(x)
        x = torch.concat([x, prev_x], dim=1)
        x = self.block1(x) + t
        x = self.block2(x)

        return x

class MidBlock(nn.Module):
    def __init__(self, in_ch, out_ch, step_embedding, dropout=0.0):
        super().__init__()

        self.step_emb_transform = nn.Sequential(
            nn.Conv2d(step_embedding, out_ch, kernel_size=1),
        )

        self.block1 = nn.Sequential(
            nn.BatchNorm2d(num_features=in_ch),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.block2 = nn.Sequential(
            nn.BatchNorm2d(num_features=out_ch),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x, t):

        x = self.block1(x) + self.step_emb_transform(t)
        x = self.block2(x)

        return x

class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch, step_embedding, dropout=0.0):
        super().__init__()

        self.step_emb_transform = nn.Sequential(
            nn.Conv2d(step_embedding, out_ch, kernel_size=1),
        )

        self.block1 = nn.Sequential(
            nn.BatchNorm2d(num_features=in_ch),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.block2 = nn.Sequential(
            nn.BatchNorm2d(num_features=out_ch),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.scale = nn.Conv2d(out_ch, out_ch, kernel_size=4, stride=2, padding=1)

    def forward(self, x, t):

        x = self.block1(x) + self.step_emb_transform(t)
        x = self.block2(x)
        transform = self.scale(x)

        return x, transform

class UnetClassic(nn.Module):
    def __init__(self, in_out_ch, step_embedding, total_diffusion_step, channel_dim=[8, 16, 32, 64], dropout=0.0, num_class=0):
        super().__init__()

        chd = [in_out_ch] + channel_dim
        total_dim = len(chd)

        self.step_embedding = SinusoidalPositionEmbedding(total_diffusion_step, embedding_dim=step_embedding)
        if num_class > 0 :
            self.conditioning = nn.Embedding(int(num_class), step_embedding)

        self.down = nn.ModuleList([DownBlock(chd[i], chd[i+1], step_embedding=step_embedding) for i in range(total_dim - 2)])
        self.middle = MidBlock(chd[-2], chd[-1], step_embedding=step_embedding)
        self.up = nn.ModuleList([UpBlock(chd[i+1], chd[i], step_embedding=step_embedding) for i in reversed(range(1, total_dim - 1))])

        self.final = nn.Sequential(
            nn.BatchNorm2d(channel_dim[0]), 
            nn.Conv2d(channel_dim[0], in_out_ch, kernel_size=1),
        )

    def forward(self, x, t, c=None):

        t = self.step_embedding(t)

        if c is not None : 
            c = self.conditioning(c)[:, :, None, None]
            t += c

        residual = []
        for down in self.down:
            feature_map, x = down(x, t)
            residual.append(feature_map)

        x = self.middle(x, t)

        for up in self.up:
            x = up(x, residual.pop(), t)

        return self.final(x)
