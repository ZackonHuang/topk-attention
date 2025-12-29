import torch
import torch.nn as nn
from torch.nn.common_types import _size_2_t
import torch.utils.checkpoint as checkpoint
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from einops import rearrange
import math
import torch
import torch.nn.functional as F
import torch.nn as nn
from timm.models.layers import DropPath, trunc_normal_
from timm.models.vision_transformer import VisionTransformer
from timm.models.registry import register_model
from timm.models.vision_transformer import _cfg
from fvcore.nn import FlopCountAnalysis, flop_count_table
import time
from typing import Tuple, Union
from functools import partial
import numpy as np
import pkg_resources
from mmcv.runner import auto_fp16
from mmcv.runner import _load_checkpoint


# from attn import AggregatedAttention
def is_installed(package_name):
    try:
        pkg_resources.get_distribution(package_name)
        return True
    except pkg_resources.DistributionNotFound:
        return False

if is_installed('da1'):
    print('da package found, loading CUDA version of Aggregated Attention')
    from attn_cuda import AggregatedAttention

else:
    print('da package not found, loading PyTorch native version of Aggregated Attention')
    from attn_native import AggregatedAttention

def rotate_every_two(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def theta_shift(x, sin, cos):
    return (x * cos) + (rotate_every_two(x) * sin)

class RotaryEmbedding(torch.nn.Module):
    def __init__(self, num_heads, dim, base=10000, device=None):
        super().__init__()
        self.num_heads = num_heads
        self.dim = dim
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float().to(device) / dim))
        self.register_buffer("inv_freq", inv_freq)
        decay = -1 / (torch.arange(1, num_heads + 1, dtype=torch.float).to(device))
        self.register_buffer('decay', decay)
    
    @torch.no_grad()
    def generate_rotary_embedding(self, H: int, W: int, device=None):
        t = torch.arange(H * W, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)  # n d/2
        emb = torch.cat((freqs, freqs), dim=-1)  # n d
        sin = torch.sin(emb).to(device)
        cos = torch.cos(emb).to(device)
        return sin, cos
    
    @torch.no_grad()
    def generate_2d_decay(self, H: int, W: int):
        '''
        generate 2d decay mask, the result is (HW)*(HW)
        '''
        index_h = torch.arange(H).to(self.decay)
        index_w = torch.arange(W).to(self.decay)
        grid = torch.meshgrid([index_h, index_w])
        grid = torch.stack(grid, dim=-1).reshape(H * W, 2)  # (H*W 2)
        mask = grid[:, None, :] - grid[None, :, :]  # (H*W H*W 2)
        mask = (mask.abs()).sum(dim=-1) / (H + W - 2 + 1e-6)
        mask = mask * self.decay[:, None, None]  # (n H*W H*W)
        mask = torch.exp(mask)
        return mask

    def forward(self, x, y, H, W):
        # B, C, H, W = x.shape  # 从输入x中获取实际的高宽
        sin, cos = self.generate_rotary_embedding(H, W, x.device)  # 根据实际的H,W生成embedding
        mask = self.generate_2d_decay(H, W)  # 动态生成衰减掩码
        
        x = theta_shift(x, sin, cos)
        y = theta_shift(y, sin, cos)
        return x, y, mask


def fft(image_tensor):
    # 对输入图像张量进行傅里叶变换
    dft = torch.fft.fft2(image_tensor, dim=(1, 2), norm='ortho')
    # 将频率域中心移到张量的中心
    dft_shift = torch.fft.fftshift(dft, dim=(1, 2))
    return dft_shift

def ifft(dft_shift):
    # 将频率域中心移回原来的位置
    dft = torch.fft.ifftshift(dft_shift, dim=(1, 2))
    # 进行逆傅里叶变换
    img_back = torch.fft.ifft2(dft, dim=(1, 2), norm='ortho')
    # 取绝对值获取图像的实部（逆傅里叶变换的结果可能是复数）
    img_back = torch.abs(img_back)
    return img_back


def crop_freq(dft_shift, windows):
    """
    裁剪频谱图像中的低频和高频部分。

    参数：
    - dft_shift: 频谱图像张量，形状为 (batch, height, width, channels)
    - windows: 裁剪窗口尺寸，元组 (wh, ww)，分别为高度和宽度方向的裁剪尺寸

    返回：
    - cropped_dft_low: 裁剪后的低频部分
    - cropped_dft_high: 高频部分置零的频谱
    """
    # 获取频谱图像的尺寸
    B, H, W, C = dft_shift.shape
    wh, ww = windows  # 分别获取高度和宽度的窗口大小

    # 计算裁剪的起始和结束位置
    start_row = H // 2 - wh // 2
    start_col = W // 2 - ww // 2
    end_row = start_row + wh
    end_col = start_col + ww

    # 创建一个副本用于高频部分置零
    cropped_dft_high = dft_shift

    # 裁剪低频部分
    cropped_dft_low = dft_shift[:, start_row:end_row, start_col:end_col].contiguous()

    # 将低频部分置零（保留高频部分）
    # cropped_dft_high[:, start_row:end_row, start_col:end_col] = 0
    cropped_dft_high = cropped_dft_high.contiguous()

    return cropped_dft_low, cropped_dft_high

def zero_pad_low_freq_patch(low_freq_patch, H, W):
    """
    将低频小图片进行频谱域的零填充，使其尺寸与原始图像的频谱尺寸相匹配。

    参数：
    - low_freq_patch: 低频小图片张量，形状为 (batch, wh, ww, channels)
    - H: 原始图像的高度
    - W: 原始图像的宽度

    返回：
    - padded_low_freq_patch: 零填充后的低频小图片张量，形状与原始图像频谱尺寸相同
    """
    # 获取低频小图片的形状
    B, wh, ww, C = low_freq_patch.shape

    # 创建与原始图像频谱尺寸相同的全零张量
    padded_low_freq_patch = torch.zeros((B, H, W, C), dtype=low_freq_patch.dtype, device=low_freq_patch.device)

    # 计算填充位置
    start_row = (H - wh) // 2
    start_col = (W - ww) // 2
    start_row = int(start_row)
    start_col = int(start_col)

    # 将低频小图片填充到原始图像频谱的对应位置
    padded_low_freq_patch[:, start_row:start_row + wh, start_col:start_col + ww, :] = low_freq_patch
    padded_low_freq_patch.contiguous()

    return padded_low_freq_patch



class DWConv2d(nn.Module):

    def __init__(self, dim, kernel_size, stride, padding):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim, kernel_size, stride, padding, groups=dim)

    def forward(self, x: torch.Tensor):
        '''
        x: (b h w c)
        '''
        x = x.permute(0, 3, 1, 2)  # (b c h w)
        x = self.conv(x)  # (b c h w)
        x = x.permute(0, 2, 3, 1)  # (b h w c)
        return x

class AFNO(nn.Module):
    def __init__(self, dim, num_blocks=8, sparsity_threshold=0.01, hidden_size_factor=1):
        super().__init__()
        self.hidden_size = dim
        self.sparsity_threshold = sparsity_threshold
        self.num_blocks = num_blocks
        self.block_size = self.hidden_size // self.num_blocks
        self.hidden_size_factor = hidden_size_factor
        self.scale = 0.02

        self.w1 = nn.Parameter(
            self.scale * torch.randn(2, self.num_blocks, self.block_size, self.block_size * self.hidden_size_factor))
        self.b1 = nn.Parameter(self.scale * torch.randn(2, self.num_blocks, self.block_size * self.hidden_size_factor))
        self.w2 = nn.Parameter(
            self.scale * torch.randn(2, self.num_blocks, self.block_size * self.hidden_size_factor, self.block_size))
        self.b2 = nn.Parameter(self.scale * torch.randn(2, self.num_blocks, self.block_size))

    def forward(self, x):
        B, H, W, C = x.shape

        x = x.reshape(B, H, W, self.num_blocks, self.block_size)

        # "channel mixer"
        o1_real = F.relu(
            torch.einsum('bhwki,kio->bhwko', x.real, self.w1[0]) - \
            torch.einsum('bhwki,kio->bhwko', x.imag, self.w1[1]) + \
            self.b1[0, None, None, :, :, ]
        )
        o1_imag = F.relu(
            torch.einsum('bhwki,kio->bhwko', x.imag, self.w1[0]) + \
            torch.einsum('bhwki,kio->bhwko', x.real, self.w1[1]) + \
            self.b1[1, None, None, :, :, ]
        )
        o2_real = (
                torch.einsum('bhwki,kio->bhwko', o1_real, self.w2[0]) -
                torch.einsum('bhwki,kio->bhwko', o1_imag, self.w2[1]) +
                self.b2[0, None, None, :, :, ]
        )
        o2_imag = (
                torch.einsum('bhwki,kio->bhwko', o1_imag, self.w2[0]) +
                torch.einsum('bhwki,kio->bhwko', o1_real, self.w2[1]) +
                self.b2[1, None, None, :, :, ]
        )

        # 将实部和虚部重新堆叠，并应用 softshrink
        x = torch.stack([o2_real, o2_imag], dim=-1).to(torch.float32)
        x = F.softshrink(x, lambd=self.sparsity_threshold)
        x = torch.view_as_complex(x)
        x = x.reshape(B, H, W, C)

        return x  # B H W C


class Attention(nn.Module):
    def __init__(self, dim,  num_heads=8, qkv_bias=True, attn_drop=0., sr_ratio=1,
                 proj_drop=0., norm_layer=nn.LayerNorm):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scaling = self.head_dim ** -0.5
        self.sr_ratio = sr_ratio

        self.query_embedding = nn.Parameter(
            nn.init.trunc_normal_(torch.empty(self.num_heads, 1, self.head_dim), mean=0, std=0.02))
        self.attn_drop = nn.Dropout(attn_drop)

        # Components to generate pooled features.
        self.sr = nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0)
        self.norm = norm_layer(dim)
        self.act = nn.GELU()

        self.proj = nn.Linear(self.dim, self.dim, bias=True)

        self.rope = RotaryEmbedding(num_heads, self.head_dim)
        self.q_proj = nn.Linear(self.dim, self.dim, bias=True)
        self.k_proj = nn.Linear(self.dim, self.dim, bias=True)
        self.v_proj = nn.Linear(self.dim, self.dim, bias=True)
        self.lepe = nn.Conv2d(dim, dim, 5, 1, 2, groups=dim)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_normal_(self.q_proj.weight, gain=2 ** -2.5)
        nn.init.xavier_normal_(self.k_proj.weight, gain=2 ** -2.5)
        nn.init.xavier_normal_(self.v_proj.weight, gain=2 ** -2.5)

    def forward(self, x):
        B, H, W, C = x.shape
        N = H * W
        self.pool_H, self.pool_W = int(H // self.sr_ratio), int(W // self.sr_ratio)
        self.tokens_per_patch = self.pool_H * self.pool_W
        self.pool_len = self.pool_H * self.pool_W
        region_size = (self.pool_H, self.pool_W)

        q = self.q_proj(x).permute(0, 3, 1, 2)  # bcHW
        k = self.k_proj(x).permute(0, 3, 1, 2)
        v = self.v_proj(x).permute(0, 3, 1, 2)
        lepe = self.lepe(v.contiguous()).permute(0, 2, 3, 1).contiguous()  # bHWc
        q = rearrange(q, 'B (k d) H W  -> B k d H W ', k=self.num_heads, d=self.head_dim).flatten(-2, -1).transpose(-1,-2)  # bknd
        q = (q + self.query_embedding) * self.scaling
        k = rearrange(k, 'B (h d) H W  -> B h d H W ', h=self.num_heads, d=self.head_dim).flatten(-2, -1).transpose(-1,-2)  # bknd
        q, k, mask = self.rope(q, k, H, W)

        """ 池化注意力 """
        x_ = x.permute(0, 3, 1, 2).contiguous()  # (B C H W)
        x_ =  F.avg_pool2d(self.act(self.sr(x_)), kernel_size=region_size).reshape(B, C, -1).permute(0, 2, 1)  # (B L C)
        x_ = self.norm(x_)

        k_pool = self.k_proj(x_).reshape(B, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)  # (B k L d)
        v_pool = self.v_proj(x_).reshape(B, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        # Compute pooled similarityL
        attn_pool = (q.reshape(B, self.num_heads, -1, self.head_dim) @ k_pool.transpose(-2, -1))  # (B k N L)
        attn_pool = attn_pool.softmax(dim=-1)
        x_pool = attn_pool @ v_pool  # (B k N d)
        v = v + x_pool.transpose(-2, -1).flatten(1, 2).reshape(B, C, H, -1)  # (B c h w)

        # Calculate attention map using sequence length scaled cosine attention and query embedding
        attn = q @ k.transpose(-2, -1) * mask

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        v = rearrange(v, 'B (k d) H W  -> B k d H W ', k=self.num_heads, d=self.head_dim).flatten(-2, -1).transpose(-1,-2)  # bknd
        output = (attn @ v).permute(0, 2, 1, 3).flatten(-2, -1).contiguous()
        x = rearrange(output, 'B (h w) c -> B h w c', h=H, w=W)  # (B, h, w, C)
        x = x + lepe
        x = self.proj(x)
        x = self.norm(x)
        return x


class FFB(nn.Module):
    def __init__(self, dim, num_heads, attn_drop=0., proj_drop=0., qkv_bias=True, topk=4,
                 sr_ratio=1, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.attn_drop = attn_drop
        self.proj_drop = proj_drop
        self.sr_ratio = sr_ratio

        self.attn = AggregatedAttention(dim=dim, num_heads=num_heads, topk=topk,
                                        sr_ratio=sr_ratio, attn_drop=0., proj_drop=0., norm_layer=norm_layer)
        # self.afno = AFNO(dim=dim)

    def forward(self, x):
        B, H, W, C = x.shape
        self.windows = (int(H * 0.75), int(W * 0.75))
        # x = x.to(torch.float32)
        # x = fft(x)  # "B, H, W, C"
        # low, high = crop_freq(x, self.windows)  # "B, H, W, C"

        # low = ifft(low)  # "B, H, W, C"
        # low = self.attn(low).to(torch.float32)  # "B, N, C"---"B, H, W, C"
        # low = fft(low)
        # low = zero_pad_low_freq_patch(low, H, W)

        # high = self.afno(high)
        # x = low + high
        # x = ifft(x)
        x = self.attn(x)  # "B, N, C"---"B, H, W, C"
        return x

class Block(nn.Module):
    def __init__(self, dim, num_heads, topk_attn, ffn_dim, sr_ratio, attn_drop=0., proj_drop=0., topk=4,
                 mlp_ratio=3., drop=0., drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm,
                 qkv_bias=True, layerscales=False, layer_init_values=1e-5):
        super().__init__()
        self.layerscale = layerscales
        self.dim = dim
        self.sr_ratio = sr_ratio
        self.norm1 = norm_layer(dim, eps=1e-6)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.pos = DWConv2d(dim, 3, 1, 1)

        if topk_attn == False:
            self.ffb = Attention(dim=dim,  attn_drop= attn_drop,sr_ratio=sr_ratio,
                                 proj_drop=proj_drop, num_heads=num_heads, qkv_bias=qkv_bias, norm_layer=norm_layer)
        else:
            self.ffb = FFB(dim=dim, num_heads=num_heads, topk=topk,
                           attn_drop=attn_drop, proj_drop=proj_drop, qkv_bias=qkv_bias, sr_ratio=sr_ratio)

        self.norm2 = norm_layer(dim, eps=1e-6)
        self.ffn = FeedForwardNetwork(dim, ffn_dim)

        if layerscales:
            self.gamma_1 = nn.Parameter(layer_init_values * torch.ones(1, 1, dim), requires_grad=True)
            self.gamma_2 = nn.Parameter(layer_init_values * torch.ones(1, 1, dim), requires_grad=True)


    def forward(self, x):
        x = x + self.pos(x)  # CPE
        if self.layerscale:
            x = x + self.drop_path(self.gamma_1 * self.ffb(self.norm1(x)))
            x = x + self.drop_path(self.gamma_2 * self.ffn(self.norm2(x)))

        else:
            x = x + self.drop_path(self.ffb(self.norm1(x)))
            x = x + self.drop_path(self.ffn(self.norm2(x)))
        return x


class BasicLayer(nn.Module):
    def __init__(self, embed_dim, out_dim, ffn_dim,  depth, num_heads, topk_attn, sr_ratio, proj_drop=0.,
                 mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0., layerscales=False, layer_init_values=1e-5,
                 topk=[16, 4, 1, 1],
                 act_layer=nn.GELU, drop_path=0., norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False):

        super().__init__()
        self.embed_dim = embed_dim
        self.depth = depth
        self.use_checkpoint = use_checkpoint
        # build blocks
        self.blocks = nn.ModuleList([
            Block(dim=embed_dim, 
                  num_heads=num_heads, topk_attn=topk_attn, ffn_dim=ffn_dim,
                  mlp_ratio=mlp_ratio, proj_drop=proj_drop, topk=topk,
                  qkv_bias=qkv_bias, sr_ratio=sr_ratio, act_layer=act_layer,
                  drop=drop, attn_drop=attn_drop, layerscales=layerscales,
                  drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                  norm_layer=norm_layer, layer_init_values=layer_init_values)
            for i in range(depth)])

        # patch merging layer
        if downsample is not None:
            self.downsample = downsample(dim=embed_dim, out_dim=out_dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x):
        b, h, w, d = x.size()
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x


class FeedForwardNetwork(nn.Module):
    def __init__(
            self,
            embed_dim,
            ffn_dim,
            activation_fn=F.gelu,
            dropout=0.0,
            activation_dropout=0.0,
            layernorm_eps=1e-6,
            subln=False,
            subconv=False
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.activation_fn = activation_fn
        self.activation_dropout_module = torch.nn.Dropout(activation_dropout)
        self.dropout_module = torch.nn.Dropout(dropout)
        self.fc1 = nn.Linear(self.embed_dim, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, self.embed_dim)
        self.ffn_layernorm = nn.LayerNorm(ffn_dim, eps=layernorm_eps) if subln else None
        self.dwconv = DWConv2d(ffn_dim, 3, 1, 1) if subconv else None

    def reset_parameters(self):
        self.fc1.reset_parameters()
        self.fc2.reset_parameters()
        if self.ffn_layernorm is not None:
            self.ffn_layernorm.reset_parameters()

    def forward(self, x: torch.Tensor):
        '''
        x: (b h w c)
        '''
        x = self.fc1(x)
        x = self.activation_fn(x)
        x = self.activation_dropout_module(x)
        if self.dwconv is not None:
            residual = x
            x = self.dwconv(x)
            x = x + residual
        if self.ffn_layernorm is not None:
            x = self.ffn_layernorm(x)
        x = self.fc2(x)
        x = self.dropout_module(x)
        return x


class PatchMerging(nn.Module):
    """ Patch Merging Layer.

    Args:
        input_resolution (tuple[int]): Resolution of input feature.
        dim (int): Number of input channels.
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(self, dim, out_dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.reduction = nn.Conv2d(dim, out_dim, 3, 2, 1)
        self.norm = nn.BatchNorm2d(out_dim)

    def forward(self, x):
        '''
        x: B H W C
        '''
        x = x.permute(0, 3, 1, 2).contiguous()  # (b c h w)
        x = self.reduction(x)  # (b oc oh ow)
        x = self.norm(x)
        x = x.permute(0, 2, 3, 1)  # (b oh ow oc)
        return x


class LayerNorm2d(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x: torch.Tensor):
        '''
        x: (b c h w)
        '''
        x = x.permute(0, 2, 3, 1).contiguous()  # (b h w c)
        x = self.norm(x)  # (b h w c)
        x = x.permute(0, 3, 1, 2).contiguous()
        return x


class PatchEmbed(nn.Module):
    """ Image to Patch Embedding

    Args:
        img_size (int): Image size.  Default: 224.
        patch_size (int): Patch token size. Default: 4.
        in_chans (int): Number of input image channels. Default: 3.
        embed_dim (int): Number of linear projection output channels. Default: 96.
        norm_layer (nn.Module, optional): Normalization layer. Default: None
    """

    def __init__(self, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.proj = nn.Sequential(
            nn.Conv2d(in_chans, embed_dim // 2, 3, 2, 1),
            nn.BatchNorm2d(embed_dim // 2),
            nn.GELU(),
            nn.Conv2d(embed_dim // 2, embed_dim // 2, 3, 1, 1),
            nn.BatchNorm2d(embed_dim // 2),
            nn.GELU(),
            nn.Conv2d(embed_dim // 2, embed_dim, 3, 2, 1),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
            nn.Conv2d(embed_dim, embed_dim, 3, 1, 1),
            nn.BatchNorm2d(embed_dim)
        )

    def forward(self, x):
        B, C, H, W = x.shape
        # 计算需要填充的高度和宽度
        pad_h = (32 - H % 32) % 32
        pad_w = (32 - W % 32) % 32

        # 执行填充操作
        if pad_h > 0 or pad_w > 0:
            x = nn.functional.pad(x, (0, pad_w, 0, pad_h), mode='constant', value=0)
            H += pad_h
            W += pad_w
        x = self.proj(x).permute(0, 2, 3, 1)  # (b h w c)
        return x

class TFnet(nn.Module):
    def __init__(self, in_chans=3, num_classes=1000, drop_rate=0., attn_drop_rate=0.,
                 sr_ratios=[6, 3, 2, 1], topk_attn=[True, True, False, False],out_indices=(0, 1, 2, 3),
                 embed_dims=[96, 192, 384, 768], depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
                 mlp_ratios=[3, 3, 3, 3], drop_path_rate=0.1, norm_layer=nn.LayerNorm, topk=[16, 4, 1, 1],
                 patch_norm=True, use_checkpoints=[False, False, False, False],norm_eval=True,
                 layerscales=[False, False, False, False], layer_init_values=1e-6, token_label=True, init_cfg=None, **kwargs):
        super().__init__()
        self.init_cfg = init_cfg
        self.out_indices = out_indices
        self.num_classes = num_classes
        self.num_layers = len(depths)
        self.embed_dim = embed_dims[0]
        self.patch_norm = patch_norm
        self.num_features = embed_dims[-1]
        self.mlp_ratios = mlp_ratios
        self.norm_eval = norm_eval

        # split image into non-overlapping patches
        self.patch_embed = PatchEmbed(in_chans=in_chans, embed_dim=embed_dims[0],
                                      norm_layer=norm_layer if self.patch_norm else None)

        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth decay rule

        # build layers
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = BasicLayer(
                embed_dim=embed_dims[i_layer],
                out_dim=embed_dims[i_layer + 1] if (i_layer < self.num_layers - 1) else None,
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                ffn_dim=int(mlp_ratios[i_layer] * embed_dims[i_layer]),
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer,
                downsample=PatchMerging if (i_layer < self.num_layers - 1) else None,
                use_checkpoint=use_checkpoints[i_layer],
                layerscales=layerscales[i_layer],
                layer_init_values=layer_init_values,
                sr_ratio=sr_ratios[i_layer],
                topk_attn=topk_attn[i_layer],
                topk=topk[i_layer],
                drop=drop_rate,
                attn_drop=attn_drop_rate,
            )
            self.layers.append(layer)

        self.norm = nn.BatchNorm2d(self.num_features)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(self.num_features, num_classes) if num_classes > 0 else nn.Identity()

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            try:
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
            except:
                pass

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'absolute_pos_embed'}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    def forward_features(self, x):
        x = self.patch_embed(x)
        for i, layer in enumerate(self.layers):
            x = layer(x)

        x = self.norm(x.permute(0, 3, 1, 2)).flatten(2, 3) #(b c h*w)
        x = self.avgpool(x)  # B C 1
        x = torch.flatten(x, 1)
        return x

    def forward(self, x):
        x = self.forward_features(x)
        x = self.head(x)
        return x

@register_model
def TFnet_T(pretrained=False, **kwargs):
    model = TFnet(
        embed_dims=[64, 128, 256, 512],
        depths=[2, 2, 8, 2],
        num_heads=[4, 4, 8, 16],
        mlp_ratios=[3, 3, 3, 3],
        topk=[8, 4, 1, 1],
        sr_ratios=[8, 4, 2, 1],
        drop_path_rate=0.1,
        layerscales=[False, False, False, False],
        **kwargs
    )
    model.default_cfg = _cfg()
    return model

@register_model
def TFnet_S(pretrained=False, **kwargs):
    model = TFnet(
        embed_dims=[64, 128, 256, 512],
        depths=[3, 4, 16, 4],
        num_heads=[4, 4, 8, 16],
        mlp_ratios=[3, 3, 3, 3],
        topk=[16, 4, 1, 1],
        sr_ratios=[6, 3, 2, 1],
        drop_path_rate=0.15,
        layerscales=[False, False, False, False],
        **kwargs
    )
    model.default_cfg = _cfg()
    return model

@register_model
def TFnet_B(pretrained=False, **kwargs):
    model = TFnet(
        embed_dims=[80, 160, 320, 512],
        depths=[4, 8, 25, 8],
        num_heads=[4, 4, 8, 16],
        mlp_ratios=[4, 4, 3, 3],
        topk=[16, 4, 1, 1],
        sr_ratios=[6, 3, 2, 1],
        drop_path_rate=0.4,
        layerscales=[False, False, True, True],
        **kwargs
    )
    model.default_cfg = _cfg()
    return model


@torch.no_grad()
def throughput(model):
    model.eval()
    model.cuda()

    images = torch.randn(1, 3, 480, 1333).cuda()

    batch_size = images.shape[0]
    tic1 = time.time()
    for i in range(1):
        model(images)
    torch.cuda.synchronize()
    tic2 = time.time()
    print(f"batch_size {batch_size} throughput {1 * batch_size / (tic2 - tic1)}")
    print(f"PyTorch function time: {tic2 - tic1:.6f} seconds")
    return

def test():

    # 获取初始显存使用情况
    initial_allocated = torch.cuda.memory_allocated()
    initial_reserved = torch.cuda.memory_reserved()


    model = TFnet_S().cuda()

    print(model)

    total = sum([param.nelement() for param in model.parameters() if param.requires_grad])

    model.eval()

    flops = FlopCountAnalysis(model, torch.rand(1, 3, 224, 224).cuda())
    print(flop_count_table(flops))
    print("FLOPs: %.4fG" % (flops.total() / 1e9))
    print("Number of parameter: %.4fM" % (total / 1e6))
    # throughput(model)

    # 获取运行后的显存使用情况
    final_allocated = torch.cuda.memory_allocated()
    final_reserved = torch.cuda.memory_reserved()

    # 计算显存减少量
    allocated_reduction = final_allocated - initial_allocated 
    reserved_reduction = final_reserved - initial_reserved

    print(f"显存减少量 (已分配): {allocated_reduction / 1e6:.2f} MB")
    print(f"显存减少量 (已保留): {reserved_reduction / 1e6:.2f} MB")

    exit()


if __name__ == '__main__':
    test()