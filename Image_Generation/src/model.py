import torch
import torch.nn as nn

class SiLU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)

class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        device = t.device
        half = self.dim // 2
        freqs = torch.exp(
            -torch.log(torch.tensor(10000.0, device=device))
            * torch.arange(half, device=device)
            / (half - 1)
        )
        args = t[:, None].float() * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return emb


class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_emb_dim=None, groups=8):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_ch)
        self.act1 = SiLU()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)

        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.act2 = SiLU()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)

        self.use_time = time_emb_dim is not None
        if self.use_time:
            self.time_mlp = nn.Sequential(
                nn.Linear(time_emb_dim, out_ch),
                SiLU()
            )

        if in_ch != out_ch:
            self.res_conv = nn.Conv2d(in_ch, out_ch, kernel_size=1)
        else:
            self.res_conv = nn.Identity()

    def forward(self, x, t_emb=None):
        h = self.norm1(x)
        h = self.act1(h)
        h = self.conv1(h)

        if self.use_time and t_emb is not None:
            time_offset = self.time_mlp(t_emb).view(x.size(0), -1, 1, 1)
            h = h + time_offset

        h = self.norm2(h)
        h = self.act2(h)
        h = self.conv2(h)

        return h + self.res_conv(x)


class Downsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.op = nn.Conv2d(
            channels, channels, kernel_size=3, stride=2, padding=1
        )

    def forward(self, x):
        return self.op(x)


class Upsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.op = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        )

    def forward(self, x):
        return self.op(x)


class UNet(nn.Module):
    def __init__(
        self,
        in_channels=3,
        base_channels=32,
        channel_mult=(1, 2),
        time_emb_dim=256,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.base = base_channels
        self.time_emb_dim = time_emb_dim

        # time embedding MLP
        self.time_embed = nn.Sequential(
            TimeEmbedding(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim * 4),
            SiLU(),
            nn.Linear(time_emb_dim * 4, time_emb_dim)
        )

        # input conv
        self.conv_in = nn.Conv2d(
            in_channels, base_channels, kernel_size=3, padding=1
        )

        # build down blocks
        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        self.down_channels = []
        in_ch = base_channels
        for mult in channel_mult:
            out_ch = base_channels * mult
            blocks = nn.ModuleList([
                ResidualBlock(in_ch, out_ch, time_emb_dim=time_emb_dim),
                ResidualBlock(out_ch, out_ch, time_emb_dim=time_emb_dim),
            ])
            self.down_blocks.append(blocks)
            self.down_channels.append(out_ch)
            in_ch = out_ch
            self.downsamples.append(Downsample(in_ch))

        # middle
        self.mid_block1 = ResidualBlock(in_ch, in_ch, time_emb_dim=time_emb_dim)
        self.mid_block2 = ResidualBlock(in_ch, in_ch, time_emb_dim=time_emb_dim)

        # build up blocks
        self.up_blocks = nn.ModuleList()
        self.upsamples = nn.ModuleList()

        ups_in_ch = in_ch
        for skip_ch in reversed(self.down_channels):
            concat_ch = ups_in_ch + skip_ch
            out_ch = skip_ch
            blocks = nn.ModuleList([
                ResidualBlock(concat_ch, out_ch, time_emb_dim=time_emb_dim),
                ResidualBlock(out_ch, out_ch, time_emb_dim=time_emb_dim),
            ])
            self.up_blocks.append(blocks)
            self.upsamples.append(Upsample(ups_in_ch))
            ups_in_ch = out_ch

        # output
        self.norm_out = nn.GroupNorm(8, ups_in_ch)
        self.act_out = SiLU()
        self.conv_out = nn.Conv2d(
            ups_in_ch, in_channels, kernel_size=3, padding=1
        )

    def forward(self, x, t):
        t = t.long()
        t_emb = self.time_embed(t)

        # input conv
        h = self.conv_in(x)
        hs = [h]

        # down path
        for blocks, down in zip(self.down_blocks, self.downsamples):
            h = blocks[0](h, t_emb)
            h = blocks[1](h, t_emb)
            hs.append(h)
            h = down(h)

        # middle
        h = self.mid_block1(h, t_emb)
        h = self.mid_block2(h, t_emb)

        # up path
        for blocks, up in zip(self.up_blocks, self.upsamples):
            h = up(h)
            skip = hs.pop()
            h = torch.cat([h, skip], dim=1)
            h = blocks[0](h, t_emb)
            h = blocks[1](h, t_emb)

        h = self.norm_out(h)
        h = self.act_out(h)
        out = self.conv_out(h)
        return out


if __name__ == '__main__':
    # test model
    model = UNet(in_channels=3)
    x = torch.randn(16, 3, 28, 28)
    t = torch.randint(0, 1000, (16,))
    y = model(x, t)
    print('input :', x.shape)
    print('output:', y.shape)
