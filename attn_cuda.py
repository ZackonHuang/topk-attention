import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from einops import rearrange
from torch import Tensor, LongTensor
from typing import Optional, Tuple
import da1

CUDA_NUM_THREADS = 256

class topk_qk_cuda(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, topk_patch_index, r_weight):
        ctx.save_for_backward(query, key, topk_patch_index, r_weight)
        attn_topk = da1.qk_forward(query.contiguous(), key, topk_patch_index, r_weight, CUDA_NUM_THREADS)
        return attn_topk
    @staticmethod
    def backward(ctx, d_attn_topk):
        query, key, topk_patch_index, r_weight = ctx.saved_tensors
        d_query, d_key = da1.qk_backward(d_attn_topk.contiguous(), query, key, topk_patch_index, r_weight, CUDA_NUM_THREADS)
        return d_query, d_key, None, None

class topk_attnv_cuda(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_topk, v, topk_patch_index, r_weight):
        ctx.save_for_backward(attn_topk, v, topk_patch_index, r_weight)
        output = da1.attnv_forward(attn_topk, v, topk_patch_index, r_weight, CUDA_NUM_THREADS)
        return output
    @staticmethod
    def backward(ctx, d_output):
        attn_topk, v, topk_patch_index, r_weight= ctx.saved_tensors
        d_attn_weight, d_value = da1.attnv_backward(d_output.contiguous(), attn_topk, v, topk_patch_index, r_weight, CUDA_NUM_THREADS)
        return d_attn_weight, d_value, None, None

class mask_cuda(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mask, topk_patch_index):
        ctx.save_for_backward(mask, topk_patch_index)
        output = da1.mask_forward(mask.contiguous(), topk_patch_index, CUDA_NUM_THREADS)
        return output
    @staticmethod
    def backward(ctx, d_output):
        mask, topk_patch_index = ctx.saved_tensors
        d_mask = da1.mask_backward(d_output.contiguous(), mask, topk_patch_index, CUDA_NUM_THREADS)
        return d_mask, None

def rotate_every_two(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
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
        # 根据实际输入的高宽动态生成 rotary embedding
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

def _grid2seq(x:Tensor, region_size:Tuple[int], num_heads:int):
    """
    Args:
        x: BCHW tensor
        region size: int
        num_heads: number of attention heads
    Return:
        out: rearranged x, has a shape of (bs, nhead, nregion, reg_size, head_dim)
        region_h, region_w: number of regions per col/row
    """
    B, C, H, W = x.size()
    region_h, region_w =  H//region_size[0],  W//region_size[1]
    x = x.view(B, num_heads, C//num_heads, region_h, region_size[0], region_w, region_size[1])
    x = torch.einsum('bmdhpwq->bmhwpqd', x).flatten(2, 3).flatten(-3, -2) # (bs, nhead, nregion, reg_size, head_dim)
    return x, region_h, region_w

def _seq2grid(x:Tensor, region_h:int, region_w:int, region_size:Tuple[int]):
    """
    Args: 
        x: (bs, nhead, nregion, reg_size^2, head_dim)
    Return:
        x: (bs, C, H, W)
    """
    bs, nhead, nregion, reg_size_square, head_dim = x.size()
    x = x.view(bs, nhead, region_h, region_w, region_size[0], region_size[1], head_dim)
    x = torch.einsum('bmhwpqd->bmdhpwq', x).reshape(bs, nhead*head_dim,
        region_h*region_size[0], region_w*region_size[1])
    return x

class AggregatedAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=True,topk=4,
                 attn_drop=0., proj_drop=0., sr_ratio=1, fixed_pool_size=None, norm_layer=nn.LayerNorm):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.sr_ratio = sr_ratio
        self.scaling = self.head_dim ** -0.5
        self.topk = topk

        self.query_embedding = nn.Parameter(
            nn.init.trunc_normal_(torch.empty(self.num_heads, 1, self.head_dim), mean=0, std=0.02))

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(self.dim, self.dim, bias=True)
        self.proj_drop = nn.Dropout(proj_drop)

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
        B, H, W, C = x.size()
        N = H * W
        assert H % self.sr_ratio == 0, "H must be divisible by sr_ratio"
        assert W % self.sr_ratio == 0, "W must be divisible by sr_ratio"
        self.pool_H, self.pool_W = int(H // self.sr_ratio), int(W // self.sr_ratio)
        self.tokens_per_patch = self.pool_H * self.pool_W
        self.pool_len = self.pool_H * self.pool_W
        region_size = (self.pool_H, self.pool_W)

        q = self.q_proj(x).permute(0,3,1,2) # bcHW
        k = self.k_proj(x).permute(0,3,1,2)
        v = self.v_proj(x).permute(0,3,1,2)
        lepe = self.lepe(v.contiguous()).permute(0, 2, 3, 1).contiguous() # bHWc

        q = rearrange(q, 'B (k d) H W  -> B k d H W ',k=self.num_heads, d=self.head_dim).flatten(-2, -1).transpose(-1,-2) # bknd
        q = (q + self.query_embedding) * self.scaling
        k = rearrange(k, 'B (h d) H W  -> B h d H W ',h=self.num_heads, d=self.head_dim).flatten(-2, -1).transpose(-1,-2) # bknd
        q, k, mask = self.rope(q, k, H, W)

        k = k.permute(0,1,3,2).flatten(1,2).reshape(B,C,H,-1)
        mask = mask.view(-1, N, H, W).reshape(-1,N,H//region_size[0],self.pool_H,W//region_size[1],self.pool_W)
        mask = torch.einsum('knhpwq->knhwpq', mask).flatten(2, 3).flatten(-2, -1) # (n_head, N, nregion, reg_size)


        """ 稀疏注意力topk """
        # 计算每个token与每个patch的相似度
        k_pool = F.avg_pool2d(k.detach(), kernel_size=region_size, ceil_mode=True, count_include_pad=False) # bchw
        q_detach, k_detach = q.detach(), k_pool.detach() # 不参与梯度运算
        k_detach = rearrange(k_detach, 'B (k d) h w  -> B k d h w ',k=self.num_heads, d=self.head_dim).flatten(-2, -1)  # bkdl
        attn_logit = torch.einsum('bknd,bkdl->bknl', q_detach, k_detach)  # (B, k, N, L)

        # 选取topk相关的patch
        topk_attn_logit, topk_patch_index = torch.topk(attn_logit, k=self.topk, dim=-1)  # (B, num_heads, N, topk)
        r_weight = F.softmax(topk_attn_logit, dim=-1)  # (B, num_heads, N, topk)

        # to sequence format, i.e. (bs, nhead, nregion, reg_size, head_dim)
        k_patches, _, _ = _grid2seq(k, region_size, self.num_heads)
        v_patches, _, _ = _grid2seq(v, region_size, self.num_heads)

        mask_selected = mask_cuda.apply(mask, topk_patch_index)
        print('q',q.dtype)
        print(k_patches.dtype)
        print(v_patches.dtype)
        attn_topk = topk_qk_cuda.apply(q.type_as(k_patches), k_patches, topk_patch_index, r_weight.type_as(k_patches)) # (B, num_heads, N, topk * p²)
        attn_topk = attn_topk * mask_selected
        print(attn_topk.dtype)
        attn_topk = F.softmax(attn_topk, dim=-1)
        output =  topk_attnv_cuda.apply(attn_topk.type_as(v_patches), v_patches, topk_patch_index, r_weight.type_as(v_patches)) # (B, num_heads, N, head_dim)

        output = output.permute(0, 2, 1, 3).reshape(B, N, -1)
        x = rearrange(output, 'B (h w) c -> B h w c', h=H, w=W)  # (B, h, w, C)
        x = x + lepe
        x = self.proj(x)
        x = self.norm(x)
        return x