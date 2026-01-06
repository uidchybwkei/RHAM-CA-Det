# import math
# import numpy as np
# from einops import rearrange
# from basicsr.archs.arch_util import flow_warp

# import torch
# import torch.nn.functional as F
# import torch.nn as nn


# class LayerNorm(nn.Module):
#     def __init__(self, normalized_shape, eps=1e-6, data_format="channels_first"):
#         super().__init__()
#         self.weight = nn.Parameter(torch.ones(normalized_shape))
#         self.bias = nn.Parameter(torch.zeros(normalized_shape))
#         self.eps = eps
#         self.data_format = data_format
#         if self.data_format not in ["channels_last", "channels_first"]:
#             raise NotImplementedError
#         self.normalized_shape = (normalized_shape,)

#     def forward(self, x):
#         if self.data_format == "channels_last":
#             return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
#         elif self.data_format == "channels_first":
#             u = x.mean(1, keepdim=True)
#             s = (x - u).pow(2).mean(1, keepdim=True)
#             x = (x - u) / torch.sqrt(s + self.eps)
#             x = self.weight[:, None, None] * x + self.bias[:, None, None]
#             return x


# class PredictorLG(nn.Module):
#     def __init__(self, dim, window_size=8, k=4, ratio=0.5):
#         super().__init__()

#         self.ratio = ratio
#         self.window_size = window_size
#         cdim = dim + k
#         embed_dim = window_size ** 2

#         self.in_conv = nn.Sequential(
#             nn.Conv2d(cdim, cdim // 4, 1),
#             LayerNorm(cdim // 4),
#             nn.LeakyReLU(negative_slope=0.1, inplace=True),
#         )

#         self.out_offsets = nn.Sequential(
#             nn.Conv2d(cdim // 4, cdim // 8, 1),
#             nn.LeakyReLU(negative_slope=0.1, inplace=True),
#             nn.Conv2d(cdim // 8, 2, 1),
#         )

#         self.out_mask = nn.Sequential(
#             nn.Linear(embed_dim, window_size),
#             nn.LeakyReLU(negative_slope=0.1, inplace=True),
#             nn.Linear(window_size, 2),
#             nn.Softmax(dim=-1)
#         )

#         self.out_CA = nn.Sequential(
#             nn.AdaptiveAvgPool2d(1),
#             nn.Conv2d(cdim // 4, dim, 1),
#             nn.Sigmoid(),
#         )

#         self.out_SA = nn.Sequential(
#             nn.Conv2d(cdim // 4, 1, 3, 1, 1),
#             nn.Sigmoid(),
#         )

#     def forward(self, input_x, mask=None, ratio=0.5, train_mode=False):

#         x = self.in_conv(input_x)

#         offsets = self.out_offsets(x)
#         offsets = offsets.tanh().mul(8.0)

#         ca = self.out_CA(x)
#         sa = self.out_SA(x)

#         x = torch.mean(x, keepdim=True, dim=1)

#         x = rearrange(x, 'b c (h dh) (w dw) -> b (h w) (dh dw c)', dh=self.window_size, dw=self.window_size)
#         B, N, C = x.size()

#         pred_score = self.out_mask(x)
#         mask = F.gumbel_softmax(pred_score, hard=True, dim=2)[:, :, 0:1]

#         if self.training or train_mode:
#             return mask, offsets, ca, sa
#         else:
#             score = pred_score[:, :, 0]
#             B, N = score.shape
#             r = torch.mean(mask, dim=(0, 1)) * 1.0
#             if self.ratio == 1:
#                 num_keep_node = N  # int(N * r) #int(N * r)
#             else:
#                 num_keep_node = min(int(N * r * 2 * self.ratio), N)
#             idx = torch.argsort(score, dim=1, descending=True)
#             idx1 = idx[:, :num_keep_node]
#             idx2 = idx[:, num_keep_node:]
#             return [idx1, idx2], offsets, ca, sa


# def batch_index_select(x, idx):
#     if len(x.size()) == 3:
#         B, N, C = x.size()
#         N_new = idx.size(1)
#         offset = torch.arange(B, dtype=torch.long, device=x.device).view(B, 1) * N
#         idx = idx + offset
#         out = x.reshape(B * N, C)[idx.reshape(-1)].reshape(B, N_new, C)
#         return out
#     elif len(x.size()) == 2:
#         B, N = x.size()
#         N_new = idx.size(1)
#         offset = torch.arange(B, dtype=torch.long, device=x.device).view(B, 1) * N
#         idx = idx + offset
#         out = x.reshape(B * N)[idx.reshape(-1)].reshape(B, N_new)
#         return out
#     else:
#         raise NotImplementedError


# def batch_index_fill(x, x1, x2, idx1, idx2):
#     B, N, C = x.size()
#     B, N1, C = x1.size()
#     B, N2, C = x2.size()

#     offset = torch.arange(B, dtype=torch.long, device=x.device).view(B, 1)
#     idx1 = idx1 + offset * N
#     idx2 = idx2 + offset * N

#     x = x.reshape(B * N, C)

#     x[idx1.reshape(-1)] = x1.reshape(B * N1, C)
#     x[idx2.reshape(-1)] = x2.reshape(B * N2, C)

#     x = x.reshape(B, N, C)
#     return x


# class RHAM(nn.Module):
#     def __init__(self, dim, window_size=8, bias=True, is_deformable=True, ratio=0.5, img_ori=None):
#         super().__init__()

#         self.dim = dim
#         self.window_size = window_size
#         self.is_deformable = is_deformable
#         self.ratio = ratio

#         k = 3
#         d = 2

#         self.project_v = nn.Conv2d(dim, dim, 1, 1, 0, bias=bias)
#         self.project_q = nn.Linear(dim, dim, bias=bias)
#         self.project_k = nn.Linear(dim, dim, bias=bias)

#         # Conv
#         self.conv_sptial = nn.Sequential(
#             nn.Conv2d(dim, dim, k, padding=k // 2, groups=dim),
#             nn.Conv2d(dim, dim, k, stride=1, padding=((k // 2) * d), groups=dim, dilation=d))
#         self.conv_scale = nn.Sequential(
#             nn.AdaptiveAvgPool2d(1),
#             nn.Conv2d(dim, dim, 1, bias=False),
#             nn.GELU(),
#             nn.Sigmoid()
#         )
#         self.project_out = nn.Conv2d(dim, dim, 1, 1, 0, bias=bias)

#         self.act = nn.GELU()
#         # Predictor
#         self.route = PredictorLG(dim, window_size, ratio=ratio)

#         self.global_predictor = nn.Sequential(nn.Conv2d(3, 8, 1, 1, 0, bias=True),
#                                               nn.LeakyReLU(negative_slope=0.1, inplace=True),
#                                               nn.Conv2d(8, 2, 3, 1, 1, bias=True),
#                                               nn.LeakyReLU(negative_slope=0.1, inplace=True))

#     def forward(self, x, condition_global=None, mask=None, train_mode=False, img_ori=None):
#         res_x = x
#         N, C, H, W = x.shape
#         v = self.project_v(x)
#         condition_global = self.global_predictor(img_ori)
#         condition_global = F.interpolate(condition_global, size=x.shape[2:], mode='bilinear', align_corners=False)

#         if self.is_deformable:
#             condition_wind = torch.stack(
#                 torch.meshgrid(torch.linspace(-1, 1, self.window_size), torch.linspace(-1, 1, self.window_size))) \
#                 .type_as(x).unsqueeze(0).repeat(N, 1, H // self.window_size, W // self.window_size)

#             if condition_global.shape != condition_wind.shape and C==256:
#                 x = F.interpolate(x, size=(condition_wind.shape[2], condition_wind.shape[3]), mode='bilinear', align_corners=False)
#                 v = F.interpolate(x, size=(condition_wind.shape[2], condition_wind.shape[3]), mode='bilinear', align_corners=False)
#                 condition_global = F.interpolate(condition_global, size=(condition_wind.shape[2], condition_wind.shape[3]), mode='bilinear', align_corners=False)

#             if condition_global.shape != condition_wind.shape and C==512:
#                 x = F.interpolate(x, size=(condition_wind.shape[2], condition_wind.shape[3]), mode='bilinear', align_corners=False)
#                 v = F.interpolate(x, size=(condition_wind.shape[2], condition_wind.shape[3]), mode='bilinear', align_corners=False)
#                 condition_global = F.interpolate(condition_global, size=(condition_wind.shape[2], condition_wind.shape[3]), mode='bilinear', align_corners=False)

#             if condition_global.shape != condition_wind.shape and C==1024:
#                 x = F.interpolate(x, size=(condition_wind.shape[2], condition_wind.shape[3]), mode='bilinear', align_corners=False)
#                 v = F.interpolate(x, size=(condition_wind.shape[2], condition_wind.shape[3]), mode='bilinear', align_corners=False)
#                 condition_global = F.interpolate(condition_global, size=(condition_wind.shape[2], condition_wind.shape[3]), mode='bilinear', align_corners=False)

#             if condition_global is None:
#                 _condition = torch.cat([v, condition_wind], dim=1)
#             else:
#                 _condition = torch.cat([v, condition_global, condition_wind], dim=1)

#         mask, offsets, ca, sa = self.route(_condition, ratio=self.ratio, train_mode=train_mode)

#         q = x
#         k = x + flow_warp(x, offsets.permute(0, 2, 3, 1), interp_mode='bilinear', padding_mode='border')
#         qk = torch.cat([q, k], dim=1)

#         vs = v * sa

#         v = rearrange(v, 'b c (h dh) (w dw) -> b (h w) (dh dw c)', dh=self.window_size, dw=self.window_size)
#         vs = rearrange(vs, 'b c (h dh) (w dw) -> b (h w) (dh dw c)', dh=self.window_size, dw=self.window_size)
#         qk = rearrange(qk, 'b c (h dh) (w dw) -> b (h w) (dh dw c)', dh=self.window_size, dw=self.window_size)

#         if self.training or train_mode:
#             N_ = v.shape[1]
#             v1, v2 = v * mask, vs * (1 - mask)
#             qk1 = qk * mask
#         else:
#             idx1, idx2 = mask
#             _, N_ = idx1.shape
#             v1, v2 = batch_index_select(v, idx1), batch_index_select(vs, idx2)
#             qk1 = batch_index_select(qk, idx1)

#         v1 = rearrange(v1, 'b n (dh dw c) -> (b n) (dh dw) c', n=N_, dh=self.window_size, dw=self.window_size)
#         qk1 = rearrange(qk1, 'b n (dh dw c) -> b (n dh dw) c', n=N_, dh=self.window_size, dw=self.window_size)

#         q1, k1 = torch.chunk(qk1, 2, dim=2)
#         q1 = self.project_q(q1)
#         k1 = self.project_k(k1)
#         q1 = rearrange(q1, 'b (n dh dw) c -> (b n) (dh dw) c', n=N_, dh=self.window_size, dw=self.window_size)
#         k1 = rearrange(k1, 'b (n dh dw) c -> (b n) (dh dw) c', n=N_, dh=self.window_size, dw=self.window_size)

#         attn = q1 @ k1.transpose(-2, -1)
#         attn = attn.softmax(dim=-1)
#         f_attn = attn @ v1

#         f_attn = rearrange(f_attn, '(b n) (dh dw) c -> b n (dh dw c)',
#                            b=N, n=N_, dh=self.window_size, dw=self.window_size)

#         if not (self.training or train_mode):
#             attn_out = batch_index_fill(v.clone(), f_attn, v2.clone(), idx1, idx2)
#         else:
#             attn_out = f_attn + v2

#         attn_out = rearrange(
#             attn_out, 'b (h w) (dh dw c) -> b (c) (h dh) (w dw)',
#             h=H // self.window_size, w=W // self.window_size, dh=self.window_size, dw=self.window_size
#         )

#         out = attn_out
#         out = self.conv_sptial(out)
#         out = self.act(self.conv_scale(out)*out) * ca + out
#         out = self.project_out(out)

#         out = F.interpolate(out, size=(H, W), mode='bilinear', align_corners=False)

#         out = 0.9 * res_x + 0.5 * out
#         return out


# Copyright (c) OpenMMLab. All rights reserved.
from typing import List, Tuple, Union
from einops import rearrange
from basicsr.archs.arch_util import flow_warp
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule
from mmengine.model import BaseModule
from torch import Tensor

from mmdet.registry import MODELS
from mmdet.utils import ConfigType, MultiConfig, OptConfigType

import torch
import torch.nn as nn
from mmengine.model import BaseModule
from ..layers import DyReLU

import torch
import torch.nn as nn
import torch.nn.functional as F
import time


def position(H, W, is_cuda=True):
    if is_cuda:
        loc_w = torch.linspace(-1.0, 1.0, W).cuda().unsqueeze(0).repeat(H, 1)
        loc_h = torch.linspace(-1.0, 1.0, H).cuda().unsqueeze(1).repeat(1, W)
    else:
        loc_w = torch.linspace(-1.0, 1.0, W).unsqueeze(0).repeat(H, 1)
        loc_h = torch.linspace(-1.0, 1.0, H).unsqueeze(1).repeat(1, W)
    loc = torch.cat([loc_w.unsqueeze(0), loc_h.unsqueeze(0)], 0).unsqueeze(0)
    return loc


def stride(x, stride):
    b, c, h, w = x.shape
    return x[:, :, ::stride, ::stride]


def init_rate_half(tensor):
    if tensor is not None:
        tensor.data.fill_(0.5)


def init_rate_0(tensor):
    if tensor is not None:
        tensor.data.fill_(0.)


class ACmix(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_att=7, head=4, kernel_conv=3, stride=1, dilation=1):
        super(ACmix, self).__init__()
        self.in_planes = in_planes
        self.out_planes = out_planes
        self.head = head
        self.kernel_att = kernel_att
        self.kernel_conv = kernel_conv
        self.stride = stride
        self.dilation = dilation
        self.rate1 = torch.nn.Parameter(torch.Tensor(1))
        self.rate2 = torch.nn.Parameter(torch.Tensor(1))
        self.head_dim = self.out_planes // self.head

        self.conv1 = nn.Conv2d(in_planes, out_planes, kernel_size=1)
        self.conv2 = nn.Conv2d(in_planes, out_planes, kernel_size=1)
        self.conv3 = nn.Conv2d(in_planes, out_planes, kernel_size=1)
        self.conv_p = nn.Conv2d(2, self.head_dim, kernel_size=1)

        self.padding_att = (self.dilation * (self.kernel_att - 1) + 1) // 2
        self.pad_att = torch.nn.ReflectionPad2d(self.padding_att)
        self.unfold = nn.Unfold(kernel_size=self.kernel_att, padding=0, stride=self.stride)
        self.softmax = torch.nn.Softmax(dim=1)

        self.fc = nn.Conv2d(3 * self.head, self.kernel_conv * self.kernel_conv, kernel_size=1, bias=False)
        self.dep_conv = nn.Conv2d(self.kernel_conv * self.kernel_conv * self.head_dim, out_planes,
                                  kernel_size=self.kernel_conv, bias=True, groups=self.head_dim, padding=1,
                                  stride=stride)

        self.reset_parameters()

    def reset_parameters(self):
        init_rate_half(self.rate1)
        init_rate_half(self.rate2)
        kernel = torch.zeros(self.kernel_conv * self.kernel_conv, self.kernel_conv, self.kernel_conv)
        for i in range(self.kernel_conv * self.kernel_conv):
            kernel[i, i // self.kernel_conv, i % self.kernel_conv] = 1.
        kernel = kernel.squeeze(0).repeat(self.out_planes, 1, 1, 1)
        self.dep_conv.weight = nn.Parameter(data=kernel, requires_grad=True)
        self.dep_conv.bias = init_rate_0(self.dep_conv.bias)

    def forward(self, x):
        q, k, v = self.conv1(x), self.conv2(x), self.conv3(x)
        scaling = float(self.head_dim) ** -0.5
        b, c, h, w = q.shape
        h_out, w_out = h // self.stride, w // self.stride

        # ### att
        # ## positional encoding
        pe = self.conv_p(position(h, w, x.is_cuda))

        q_att = q.view(b * self.head, self.head_dim, h, w) * scaling
        k_att = k.view(b * self.head, self.head_dim, h, w)
        v_att = v.view(b * self.head, self.head_dim, h, w)

        if self.stride > 1:
            q_att = stride(q_att, self.stride)
            q_pe = stride(pe, self.stride)
        else:
            q_pe = pe

        unfold_k = self.unfold(self.pad_att(k_att)).view(b * self.head, self.head_dim,
                                                         self.kernel_att * self.kernel_att, h_out,
                                                         w_out)  # b*head, head_dim, k_att^2, h_out, w_out
        unfold_rpe = self.unfold(self.pad_att(pe)).view(1, self.head_dim, self.kernel_att * self.kernel_att, h_out,
                                                        w_out)  # 1, head_dim, k_att^2, h_out, w_out

        att = (q_att.unsqueeze(2) * (unfold_k + q_pe.unsqueeze(2) - unfold_rpe)).sum(
            1)  # (b*head, head_dim, 1, h_out, w_out) * (b*head, head_dim, k_att^2, h_out, w_out) -> (b*head, k_att^2, h_out, w_out)
        att = self.softmax(att)

        out_att = self.unfold(self.pad_att(v_att)).view(b * self.head, self.head_dim, self.kernel_att * self.kernel_att,
                                                        h_out, w_out)
        out_att = (att.unsqueeze(1) * out_att).sum(2).view(b, self.out_planes, h_out, w_out)

        ## conv
        f_all = self.fc(torch.cat(
            [q.view(b, self.head, self.head_dim, h * w), k.view(b, self.head, self.head_dim, h * w),
             v.view(b, self.head, self.head_dim, h * w)], 1))
        f_conv = f_all.permute(0, 2, 1, 3).reshape(x.shape[0], -1, x.shape[-2], x.shape[-1])

        out_conv = self.dep_conv(f_conv)

        return self.rate1 * out_att + self.rate2 * out_conv



class LayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_first"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x

def batch_index_select(x, idx):
    if len(x.size()) == 3:
        B, N, C = x.size()
        N_new = idx.size(1)
        offset = torch.arange(B, dtype=torch.long, device=x.device).view(B, 1) * N
        idx = idx + offset
        out = x.reshape(B * N, C)[idx.reshape(-1)].reshape(B, N_new, C)
        return out
    elif len(x.size()) == 2:
        B, N = x.size()
        N_new = idx.size(1)
        offset = torch.arange(B, dtype=torch.long, device=x.device).view(B, 1) * N
        idx = idx + offset
        out = x.reshape(B * N)[idx.reshape(-1)].reshape(B, N_new)
        return out
    else:
        raise NotImplementedError


def batch_index_fill(x, x1, x2, idx1, idx2):
    B, N, C = x.size()
    B, N1, C = x1.size()
    B, N2, C = x2.size()

    offset = torch.arange(B, dtype=torch.long, device=x.device).view(B, 1)
    idx1 = idx1 + offset * N
    idx2 = idx2 + offset * N

    x = x.reshape(B * N, C)

    x[idx1.reshape(-1)] = x1.reshape(B * N1, C)
    x[idx2.reshape(-1)] = x2.reshape(B * N2, C)

    x = x.reshape(B, N, C)
    return x

# for ours and other methods
# ************************************************************************************************************************
class PredictorLG(nn.Module):
    def __init__(self, dim, window_size=8, k=4, ratio=0.5):
        super().__init__()

        self.ratio = ratio
        self.window_size = window_size
        cdim = dim + k
        embed_dim = window_size ** 2

        self.in_conv = nn.Sequential(
            nn.Conv2d(cdim, cdim // 4, 1),
            LayerNorm(cdim // 4),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
        )

        self.out_offsets = nn.Sequential(
            nn.Conv2d(cdim // 4, cdim // 8, 1),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv2d(cdim // 8, 2, 1),
        )

        self.out_mask = nn.Sequential(
            nn.Linear(embed_dim, window_size),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Linear(window_size, 2),
            nn.Softmax(dim=-1)
        )

        self.out_CA = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(cdim // 4, dim, 1),
            nn.Sigmoid(),
        )

        self.out_SA = nn.Sequential(
            nn.Conv2d(cdim // 4, 1, 3, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, input_x, mask=None, ratio=0.5, train_mode=False):

        # 把 concat 之后的内容降维成 // 4, 因为这个中间值的作用是预测 offset, mask. 信息尽可能的少一些, 更加稳定一些. 因为 Predictor 的任务是 routing 而非 representation
        x = self.in_conv(input_x)  # [B, cdim, H, W] -> [B, cdim // 4, H, W]

        # 先给 offset 做一个降维操作
        offsets = self.out_offsets(x)  # [B, cdim//4, H, W] -> [B, 2, H, W]
        # 把 offsets 限制到 [-8,8], 这和 window_size=8 同量级：让采样偏移能覆盖“一个窗口尺度的对齐需求”, 但又不会 offset 太远
        offsets = offsets.tanh().mul(8.0) 

        # channel attention and spatial attention
        ca = self.out_CA(x)
        sa = self.out_SA(x)

        # 这里要正式的看哪里用 attention 哪里用 Conv 了, 所以这是一个 二值决策问题, 用 1 dim
        x = torch.mean(x, keepdim=True, dim=1)

        x = rearrange(x, 'b c (h dh) (w dw) -> b (h w) (dh dw c)', dh=self.window_size, dw=self.window_size)
        # [B,1,H,W] -> [B, Nw, ws*ws*1] Nw 是窗口数
        B, N, C = x.size()

        # 给 mask 窗口打分, 输出[B, Nw, 2], 0 走 attention, 1 走 conv
        pred_score = self.out_mask(x)
        # Hard Gumbel-Softmax, 前向 one-hot 硬选择, 反向使用 softmax 梯度
        mask = F.gumbel_softmax(pred_score, hard=True, dim=2)[:, :, 0:1]

        if self.training or train_mode:
            return mask, offsets, ca, sa
        else: # 推理时候省算力
            score = pred_score[:, :, 0]
            B, N = score.shape
            r = torch.mean(mask, dim=(0, 1)) * 1.0
            if self.ratio == 1:
                num_keep_node = N  # int(N * r) #int(N * r)
            else:
                num_keep_node = min(int(N * r * 2 * self.ratio), N)
            idx = torch.argsort(score, dim=1, descending=True)
            idx1 = idx[:, :num_keep_node]
            idx2 = idx[:, num_keep_node:]
            return [idx1, idx2], offsets, ca, sa


class CAMixer(nn.Module):
    def __init__(self, dim, window_size=8, bias=True, is_deformable=True, ratio=0.5, img_ori=None):
        super().__init__()

        self.dim = dim
        self.window_size = window_size
        self.is_deformable = is_deformable
        self.ratio = ratio

        k = 3
        d = 2

        self.project_v = nn.Conv2d(dim, dim, 1, 1, 0, bias=bias)
        self.project_q = nn.Linear(dim, dim, bias=bias)
        self.project_k = nn.Linear(dim, dim, bias=bias)

        # Conv
        self.conv_sptial = nn.Sequential(
            nn.Conv2d(dim, dim, k, padding=k // 2, groups=dim),
            nn.Conv2d(dim, dim, k, stride=1, padding=((k // 2) * d), groups=dim, dilation=d))
        self.conv_scale = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.GELU(),
            nn.Sigmoid()
        )
        self.project_out = nn.Conv2d(dim, dim, 1, 1, 0, bias=bias)

        self.act = nn.GELU()
        # Predictor
        self.route = PredictorLG(dim, window_size, ratio=ratio)

        self.global_predictor = nn.Sequential(nn.Conv2d(3, 8, 1, 1, 0, bias=True),
                                              nn.LeakyReLU(negative_slope=0.1, inplace=True),
                                              nn.Conv2d(8, 2, 3, 1, 1, bias=True),
                                              nn.LeakyReLU(negative_slope=0.1, inplace=True))

    def forward(self, x, condition_global=None, mask=None, train_mode=False, img_ori=None):
        res_x = x
        N, C, H0, W0 = x.shape

        # 1) pad 到 8 的倍数
        H, W = H0, W0
        pad_h = (self.window_size - H % self.window_size) % self.window_size
        pad_w = (self.window_size - W % self.window_size) % self.window_size
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))  # (left, right, top, bottom)
        H, W = x.shape[-2:]

        # 得到 value vector
        v = self.project_v(x)

        # 拿到 Global feature guide
        condition_global = self.global_predictor(img_ori) # (B, 3, H, W) -> (B, 2, H, W)
        # 单通道只能表述一种强度, 但后续的 mask 需要 2 种信息 (哪里 attention 哪里 Conv)
        # 通道太多则信息太多, Predictor 可能过拟合. 因为 Predictor 的任务是 routing 而非 representation. 一旦输入通道太多，它就会从“学规则”退化成“记模式”
        condition_global = F.interpolate(condition_global, size=(H, W), mode='bilinear', align_corners=False)
        # 因为这个用的是原图, HW 和原图一样, 但是这个 RHAM 在 FPN 之后, 所以 HW 是 neck 输出的大小, 之后的 concat 操作需要 HW 完全一样, 所以这里双线性插值即可

        # 如果想要启用 offset 的话, 走这个分支
        # offset 作用: 没有 offset, attention 是局部窗口内的, 卡死在横平竖直的框内, 但是目标边缘是斜的, 因此 attention 会被“窗口切分 + 固定坐标”限制
        # 
        if self.is_deformable:
            # 4) 生成一个窗口内部的标准坐标系
            # gy: 2维的, 每一行的值相同，从上到下递增, 值域 (-1, 1)
            # gx: 2维的, 每一列的值相同，从左到右递增, 值域 (-1, 1)
            gy, gx = torch.meshgrid(
                torch.linspace(-1, 1, self.window_size, device=x.device, dtype=x.dtype),
                torch.linspace(-1, 1, self.window_size, device=x.device, dtype=x.dtype),
                indexing='ij'
            )  # (ws, ws)
            # torch.stack([gy, gx], dim=0) → (2, ws, ws)
            # [None] 在最前面加 batch 维 → (1, 2, ws, ws)
            grid = torch.stack([gy, gx], dim=0)[None]   # (1,2,ws,ws)
            # 把 grid 铺满整张 feature map
            grid = grid.repeat(N, 1, H // self.window_size, W // self.window_size)                # (N,2,H,W)
            # 这一步是用来兜底用的, 如果前面的 padding 操作导致一些问题, 这个能直接插值到 (N,2,H,W). 并且 nearest 不会插值平滑, 保持窗口边界清晰
            condition_wind = F.interpolate(grid, size=(H, W), mode='nearest')  # (N,2,H,W)

            if condition_global is None:
                _condition = torch.cat([v, condition_wind], dim=1)
            else:
                _condition = torch.cat([v, condition_global, condition_wind], dim=1) # 一般走这个, dim = dim + 4

        mask, offsets, ca, sa = self.route(_condition, ratio=self.ratio, train_mode=train_mode)

        # 用 offset 构造 key
        # Query 固定
        q = x
        # offsets.permute：把 [B,2,H,W] 变成 [B,H,W,2]（warp 的常见输入格式）
        # 每个位置按 offset 采样新的特征（双线性可微）
        # k = x + warped：残差式 key
        k = x + flow_warp(x, offsets.permute(0, 2, 3, 1), interp_mode='bilinear', padding_mode='border')
        qk = torch.cat([q, k], dim=1) # 这里为了下面的代码实现简单一些, 先合起来, 之后 chunk 开

        # new here =====================================================
        # 用现成模块构造一个 scale-aware gate（最少改动版）
        scale_gate = self.conv_scale(x)   # [B,C,1,1]  （通道/尺度门控）
        
        # SSA：空间 × 尺度（广播到 [B,C,H,W]）
        ssa = sa * scale_gate                               # sa:[B,1,H,W], scale_gate:[B,C,1,1]
        # ======================================================================

        # sa 是空间注意力图 [B,1,H,W] 
        # vs 是被空间权重调制过的 value：通常强调结构区域、抑制背景区域
        vs = v * ssa

        # 把 v、vs、qk 切成窗口序列
        # v, vs: [B, Nw, ws*ws*C]
        # qk: [B, Nw, ws*ws*2C]
        v = rearrange(v, 'b c (h dh) (w dw) -> b (h w) (dh dw c)', dh=self.window_size, dw=self.window_size)
        vs = rearrange(vs, 'b c (h dh) (w dw) -> b (h w) (dh dw c)', dh=self.window_size, dw=self.window_size)
        qk = rearrange(qk, 'b c (h dh) (w dw) -> b (h w) (dh dw c)', dh=self.window_size, dw=self.window_size)

        if self.training or train_mode:
            N_ = v.shape[1]
            # v1 是重要窗口的 value, v2 是不重要窗口的
            v1, v2 = v * mask, vs * (1 - mask)
            # qk1 只保留重要窗口的 qk, 其他的丢掉
            qk1 = qk * mask
        else:
            idx1, idx2 = mask
            _, N_ = idx1.shape
            v1, v2 = batch_index_select(v, idx1), batch_index_select(vs, idx2)
            qk1 = batch_index_select(qk, idx1)


        # 原来是 1 个 batch 中有 n 个窗口, 然后现在是以所有 batch 的窗口为单位, 然后一个窗口里面有 ws^2 的 token, 每个 token 的 embedding 维度 = C
        v1 = rearrange(v1, 'b n (dh dw c) -> (b n) (dh dw) c', n=N_, dh=self.window_size, dw=self.window_size)
        # 之后分开 qk 之后再以所有 batch 的窗口为单位
        qk1 = rearrange(qk1, 'b n (dh dw c) -> b (n dh dw) c', n=N_, dh=self.window_size, dw=self.window_size)

        # 沿 embedding 维一分为二 
        q1, k1 = torch.chunk(qk1, 2, dim=2) # qk1: [B, N_*ws², 2C] -> q1: [B, N_*ws², C] and k1: [B, N_*ws², C]
        # project_q/k 的作用就是让网络学出一个更适合点积的空间
        q1 = self.project_q(q1)
        k1 = self.project_k(k1)
        # 以所有 batch 的窗口为单位
        q1 = rearrange(q1, 'b (n dh dw) c -> (b n) (dh dw) c', n=N_, dh=self.window_size, dw=self.window_size)
        k1 = rearrange(k1, 'b (n dh dw) c -> (b n) (dh dw) c', n=N_, dh=self.window_size, dw=self.window_size)

        # attention 操作
        # q1: [(B*N_), T, C]
	    # k1: [(B*N_), T, C]
	    # v1: [(B*N_), T, C]

        # 每个窗口内部 token 两两相似度矩阵
        attn = q1 @ k1.transpose(-2, -1) # attn: [(B*N_), T, T]
        # 对每个 query token 的 “所有 key token 权重” 做归一化
        attn = attn.softmax(dim=-1)
        # 窗口内 attention 输出 token 序列
        f_attn = attn @ v1 # f_attn: [(B*N_), T, C]

        # 重排回复窗口表示
        f_attn = rearrange(f_attn, '(b n) (dh dw) c -> b n (dh dw c)',
                           b=N, n=N_, dh=self.window_size, dw=self.window_size)

        if not (self.training or train_mode):
            attn_out = batch_index_fill(v.clone(), f_attn, v2.clone(), idx1, idx2)
        else:
            attn_out = f_attn + v2

        attn_out = rearrange(
            attn_out, 'b (h w) (dh dw c) -> b (c) (h dh) (w dw)',
            h=H // self.window_size, w=W // self.window_size, dh=self.window_size, dw=self.window_size
        )

        out = attn_out
        # out = self.conv_sptial(out)
        # out = self.act(self.conv_scale(out)*out) * ca + out
        dw = self.conv_sptial(out)     # DWConv(Vout)
        out = dw * ca + out            # ⊙CA + residual
        out = self.project_out(out)

        # if self.training:
        #     return out, torch.mean(mask,dim=1)

        # out = F.interpolate(out, size=(H, W), mode='bilinear', align_corners=False)
        out = out[..., :H0, :W0]
        out = 0.5 * out
        # print(out.shape)
        return out

# ************************************************************************************************************************


# for retinanet
# class CAMixer(nn.Module):
#     def __init__(self, dim, window_size=8, bias=True, is_deformable=True, ratio=0.5, img_ori=None):
#         super().__init__()
#
#         self.dim = dim
#         self.window_size = window_size
#         self.is_deformable = is_deformable
#         self.ratio = ratio
#
#         k = 3
#         d = 2
#
#         self.project_v = nn.Conv2d(dim, dim, 1, 1, 0, bias=bias)
#         self.project_q = nn.Linear(dim, dim, bias=bias)
#         self.project_k = nn.Linear(dim, dim, bias=bias)
#
#         # Conv
#         self.conv_sptial = nn.Sequential(
#             nn.Conv2d(dim, dim, k, padding=k // 2, groups=dim),
#             nn.Conv2d(dim, dim, k, stride=1, padding=((k // 2) * d), groups=dim, dilation=d))
#         self.conv_scale = nn.Sequential(
#             nn.AdaptiveAvgPool2d(1),
#             nn.Conv2d(dim, dim, 1, bias=False),
#             nn.GELU(),
#             nn.Sigmoid()
#         )
#         self.project_out = nn.Conv2d(dim, dim, 1, 1, 0, bias=bias)
#
#         self.act = nn.GELU()
#         # Predictor
#         self.route = PredictorLG(dim, window_size, ratio=ratio)
#
#         self.global_predictor = nn.Sequential(nn.Conv2d(3, 8, 1, 1, 0, bias=True),
#                                               nn.LeakyReLU(negative_slope=0.1, inplace=True),
#                                               nn.Conv2d(8, 2, 3, 1, 1, bias=True),
#                                               nn.LeakyReLU(negative_slope=0.1, inplace=True))
#
#     def ceil_div(self, a, b):
#         return -(-a // b)
#
#     def forward(self, x, condition_global=None, mask=None, train_mode=False, img_ori=None):
#         res_x = x
#         N, C, H, W = x.shape
#
#         H_blocks = self.ceil_div(H, self.window_size)
#         W_blocks = self.ceil_div(W, self.window_size)
#         pad_h = H_blocks * self.window_size - H
#         pad_w = W_blocks * self.window_size - W
#
#         # Pad x
#         x = F.pad(x, (0, pad_w, 0, pad_h))
#         v = self.project_v(x)
#
#         # Generate condition_wind over full spatial dimensions
#         H_padded = H + pad_h
#         W_padded = W + pad_w
#         coords = torch.stack(
#             torch.meshgrid(
#                 torch.linspace(-1, 1, H_padded),
#                 torch.linspace(-1, 1, W_padded),
#                 indexing='ij'
#             )
#         ).type_as(x)
#         condition_wind = coords.unsqueeze(0).repeat(N, 1, 1, 1)  # Shape (N, 2, H_padded, W_padded)
#
#         # Process condition_global
#         condition_global = self.global_predictor(img_ori)
#         condition_global = F.interpolate(condition_global, size=(H_padded, W_padded), mode='bilinear', align_corners=False)
#         # No need to pad condition_global again
#
#         # Prepare _condition
#         _condition = torch.cat([v, condition_global, condition_wind], dim=1)
#
#         # Continue with the rest of the code
#         if self.is_deformable:
#             pass  # Already processed condition_wind and condition_global
#
#         mask, offsets, ca, sa = self.route(_condition, ratio=self.ratio, train_mode=train_mode)
#
#         q = x
#         k = x + flow_warp(x, offsets.permute(0, 2, 3, 1), interp_mode='bilinear', padding_mode='border')
#         qk = torch.cat([q, k], dim=1)
#
#         vs = v * sa
#
#         # Rearrange x
#         x = rearrange(x, 'b c (h dh) (w dw) -> b (h w) (dh dw c)', h=H_blocks, w=W_blocks, dh=self.window_size, dw=self.window_size)
#         v = rearrange(v, 'b c (h dh) (w dw) -> b (h w) (dh dw c)', h=H_blocks, w=W_blocks, dh=self.window_size, dw=self.window_size)
#         vs = rearrange(vs, 'b c (h dh) (w dw) -> b (h w) (dh dw c)', h=H_blocks, w=W_blocks, dh=self.window_size, dw=self.window_size)
#         qk = rearrange(qk, 'b c (h dh) (w dw) -> b (h w) (dh dw c)', h=H_blocks, w=W_blocks, dh=self.window_size, dw=self.window_size)
#
#         if self.training or train_mode:
#             N_ = v.shape[1]
#             v1, v2 = v * mask, vs * (1 - mask)
#             qk1 = qk * mask
#         else:
#             idx1, idx2 = mask
#             _, N_ = idx1.shape
#             v1, v2 = batch_index_select(v, idx1), batch_index_select(vs, idx2)
#             qk1 = batch_index_select(qk, idx1)
#
#         v1 = rearrange(v1, 'b n (dh dw c) -> (b n) (dh dw) c', n=N_, dh=self.window_size, dw=self.window_size)
#         qk1 = rearrange(qk1, 'b n (dh dw c) -> b (n dh dw) c', n=N_, dh=self.window_size, dw=self.window_size)
#
#         q1, k1 = torch.chunk(qk1, 2, dim=2)
#         q1 = self.project_q(q1)
#         k1 = self.project_k(k1)
#         q1 = rearrange(q1, 'b (n dh dw) c -> (b n) (dh dw) c', n=N_, dh=self.window_size, dw=self.window_size)
#         k1 = rearrange(k1, 'b (n dh dw) c -> (b n) (dh dw) c', n=N_, dh=self.window_size, dw=self.window_size)
#
#         attn = q1 @ k1.transpose(-2, -1)
#         attn = attn.softmax(dim=-1)
#         f_attn = attn @ v1
#
#         f_attn = rearrange(f_attn, '(b n) (dh dw) c -> b n (dh dw c)',
#                            b=N, n=N_, dh=self.window_size, dw=self.window_size)
#
#         if not (self.training or train_mode):
#             attn_out = batch_index_fill(v.clone(), f_attn, v2.clone(), idx1, idx2)
#         else:
#             attn_out = f_attn + v2
#
#         attn_out = rearrange(
#             attn_out, 'b (h w) (dh dw c) -> b c (h dh) (w dw)',
#             h=H_blocks, w=W_blocks, dh=self.window_size, dw=self.window_size
#         )
#
#         # Remove padding to restore original dimensions
#         attn_out = attn_out[:, :, :H, :W]
#
#         out = attn_out
#         out = self.conv_sptial(out)
#         out = self.act(self.conv_scale(out) * out) * ca + out
#         out = self.project_out(out)
#
#         out = F.interpolate(out, size=(H, W), mode='bilinear', align_corners=False)
#
#         return out


# 这里是 CALI 的使用(核心模块!!!!!)
# ************************************************************************************************************************
class EnhancedChannelAttention(nn.Module):
    def __init__(self, channels, reduction_ratio=16):
        super(EnhancedChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction_ratio, bias=False),
            nn.ReLU(inplace=True),
            #nn.GELU(),
            nn.Linear(channels // reduction_ratio, channels, bias=False),
            nn.Sigmoid()
        )
        self.dynamic_gate = nn.Sequential(
            nn.Linear(channels, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x).view(x.size(0), -1))
        max_out = self.fc(self.max_pool(x).view(x.size(0), -1))
        out = avg_out + max_out
        gate = self.dynamic_gate(out)
        gate = gate.unsqueeze(-1).unsqueeze(-1)  # 这将改变形状为 [2, 256, 1, 1]

        # 现在使用 .expand_as() 方法将 gate 扩展为与 x 相同的尺寸
        gate_expanded = gate.expand_as(x)

        # 执行元素级乘法
        return x * gate_expanded

class CALI(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16, kernel_size=7):
        super(CALI, self).__init__()
        self.eca = EnhancedChannelAttention(in_channels, reduction_ratio)

    def forward(self, x):
        omega = 0.45
        x_1 = self.eca(x)
        x_2 = self.eca(x_1)
        return (1 - omega) * x + omega * x_2

# ************************************************************************************************************************



@MODELS.register_module()
class FPN(BaseModule):
    r"""Feature Pyramid Network.

    This is an implementation of paper `Feature Pyramid Networks for Object
    Detection <https://arxiv.org/abs/1612.03144>`_.

    Args:
        in_channels (list[int]): Number of input channels per scale.
        out_channels (int): Number of output channels (used at each scale).
        num_outs (int): Number of output scales.
        start_level (int): Index of the start input backbone level used to
            build the feature pyramid. Defaults to 0.
        end_level (int): Index of the end input backbone level (exclusive) to
            build the feature pyramid. Defaults to -1, which means the
            last level.
        add_extra_convs (bool | str): If bool, it decides whether to add conv
            layers on top of the original feature maps. Defaults to False.
            If True, it is equivalent to `add_extra_convs='on_input'`.
            If str, it specifies the source feature map of the extra convs.
            Only the following options are allowed

            - 'on_input': Last feat map of neck inputs (i.e. backbone feature).
            - 'on_lateral': Last feature map after lateral convs.
            - 'on_output': The last output feature map after fpn convs.
        relu_before_extra_convs (bool): Whether to apply relu before the extra
            conv. Defaults to False.
        no_norm_on_lateral (bool): Whether to apply norm on lateral.
            Defaults to False.
        conv_cfg (:obj:`ConfigDict` or dict, optional): Config dict for
            convolution layer. Defaults to None.
        norm_cfg (:obj:`ConfigDict` or dict, optional): Config dict for
            normalization layer. Defaults to None.
        act_cfg (:obj:`ConfigDict` or dict, optional): Config dict for
            activation layer in ConvModule. Defaults to None.
        upsample_cfg (:obj:`ConfigDict` or dict, optional): Config dict
            for interpolate layer. Defaults to dict(mode='nearest').
        init_cfg (:obj:`ConfigDict` or dict or list[:obj:`ConfigDict` or \
            dict]): Initialization config dict.

    Example:
        >>> import torch
        >>> in_channels = [2, 3, 5, 7]
        >>> scales = [340, 170, 84, 43]
        >>> inputs = [torch.rand(1, c, s, s)
        ...           for c, s in zip(in_channels, scales)]
        >>> self = FPN(in_channels, 11, len(in_channels)).eval()
        >>> outputs = self.forward(inputs)
        >>> for i in range(len(outputs)):
        ...     print(f'outputs[{i}].shape = {outputs[i].shape}')
        outputs[0].shape = torch.Size([1, 11, 340, 340])
        outputs[1].shape = torch.Size([1, 11, 170, 170])
        outputs[2].shape = torch.Size([1, 11, 84, 84])
        outputs[3].shape = torch.Size([1, 11, 43, 43])
    """

    def __init__(
        self,
        in_channels: List[int],
        out_channels: int,
        num_outs: int,
        start_level: int = 0,
        end_level: int = -1,
        add_extra_convs: Union[bool, str] = False,
        relu_before_extra_convs: bool = False,
        no_norm_on_lateral: bool = False,
        conv_cfg: OptConfigType = None,
        norm_cfg: OptConfigType = None,
        act_cfg: OptConfigType = None,
        upsample_cfg: ConfigType = dict(mode='nearest'),
        init_cfg: MultiConfig = dict(
            type='Xavier', layer='Conv2d', distribution='uniform')
    ) -> None:
        super().__init__(init_cfg=init_cfg)
        assert isinstance(in_channels, list)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_ins = len(in_channels)
        self.num_outs = num_outs
        self.relu_before_extra_convs = relu_before_extra_convs
        self.no_norm_on_lateral = no_norm_on_lateral
        self.fp16_enabled = False
        self.upsample_cfg = upsample_cfg.copy()



        self.camixer = CAMixer(256).cuda()
        self.ln = LayerNorm(256).cuda()

        # self.acmix_modules = nn.ModuleList([
        #     ACmix(in_planes=out_channels, out_planes=out_channels)
        #     for _ in range(self.num_outs)
        # ])

        # self.acmix = ACmix(256, 256)


        if end_level == -1 or end_level == self.num_ins - 1:
            self.backbone_end_level = self.num_ins
            assert num_outs >= self.num_ins - start_level
        else:
            # if end_level is not the last level, no extra level is allowed
            self.backbone_end_level = end_level + 1
            assert end_level < self.num_ins
            assert num_outs == end_level - start_level + 1
        self.start_level = start_level
        self.end_level = end_level
        self.add_extra_convs = add_extra_convs
        assert isinstance(add_extra_convs, (str, bool))
        if isinstance(add_extra_convs, str):
            # Extra_convs_source choices: 'on_input', 'on_lateral', 'on_output'
            assert add_extra_convs in ('on_input', 'on_lateral', 'on_output')
        elif add_extra_convs:  # True
            self.add_extra_convs = 'on_input'

        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()

        for i in range(self.start_level, self.backbone_end_level):
            l_conv = ConvModule(
                in_channels[i],
                out_channels,
                1,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg if not self.no_norm_on_lateral else None,
                act_cfg=act_cfg,
                inplace=False)
            fpn_conv = ConvModule(
                out_channels,
                out_channels,
                3,
                padding=1,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg,
                inplace=False)

            self.lateral_convs.append(l_conv)
            self.fpn_convs.append(fpn_conv)


        # add extra conv layers (e.g., RetinaNet)
        extra_levels = num_outs - self.backbone_end_level + self.start_level
        if self.add_extra_convs and extra_levels >= 1:
            for i in range(extra_levels):
                if i == 0 and self.add_extra_convs == 'on_input':
                    in_channels = self.in_channels[self.backbone_end_level - 1]
                else:
                    in_channels = out_channels
                extra_fpn_conv = ConvModule(
                    in_channels,
                    out_channels,
                    3,
                    stride=2,
                    padding=1,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg,
                    inplace=False)
                self.fpn_convs.append(extra_fpn_conv)

    def forward(self, inputs: Tuple[Tensor]) -> tuple:
        """Forward function.

        Args:
            inputs (tuple[Tensor]): Features from the upstream network, each
                is a 4D-tensor.

        Returns:
            tuple: Feature maps, each is a 4D-tensor.
        """
        inputs, img_ori = inputs[:-1], inputs[-1]

        assert len(inputs) == len(self.in_channels)


        inputs = list(inputs)
        cali0 = CALI(80).cuda()
        cali1 = CALI(160).cuda()
        cali2 = CALI(320).cuda()
        cali3 = CALI(640).cuda()
        # #
        inputs[0] = cali0(inputs[0])
        inputs[1] = cali1(inputs[1])
        inputs[2] = cali2(inputs[2])
        inputs[3] = cali3(inputs[3])

        # inputs = list(inputs)
        # cali0 = CALI(256).cuda()
        # # cali1 = CALI(512).cuda()
        # # cali2 = CALI(1024).cuda()
        # # cali3 = CALI(2048).cuda()
        # #
        # inputs[0] = cali0(inputs[0])
        # inputs[1] = cali1(inputs[1])
        # inputs[2] = cali2(inputs[2])
        # inputs[3] = cali3(inputs[3])


        # build laterals
        laterals = [
            lateral_conv(inputs[i + self.start_level])
            for i, lateral_conv in enumerate(self.lateral_convs)
        ]

        # build top-down path
        used_backbone_levels = len(laterals)
        for i in range(used_backbone_levels - 1, 0, -1):
            # In some cases, fixing `scale factor` (e.g. 2) is preferred, but
            #  it cannot co-exist with `size` in `F.interpolate`.
            if 'scale_factor' in self.upsample_cfg:
                # fix runtime error of "+=" inplace operation in PyTorch 1.10
                laterals[i - 1] = laterals[i - 1] + F.interpolate(
                    laterals[i], **self.upsample_cfg)
            else:
                prev_shape = laterals[i - 1].shape[2:]
                laterals[i - 1] = laterals[i - 1] + F.interpolate(
                    laterals[i], size=prev_shape, **self.upsample_cfg)

        # build outputs
        # part 1: from original levels
        outs = [
            self.fpn_convs[i](laterals[i]) for i in range(used_backbone_levels)
        ]
        # part 2: add extra levels
        if self.num_outs > len(outs):
            # use max pool to get more levels on top of outputs
            # (e.g., Faster R-CNN, Mask R-CNN)
            if not self.add_extra_convs:
                for i in range(self.num_outs - used_backbone_levels):
                    outs.append(F.max_pool2d(outs[-1], 1, stride=2))
            # add conv layers on top of original feature maps (RetinaNet)
            else:
                if self.add_extra_convs == 'on_input':
                    extra_source = inputs[self.backbone_end_level - 1]
                elif self.add_extra_convs == 'on_lateral':
                    extra_source = laterals[-1]
                elif self.add_extra_convs == 'on_output':
                    extra_source = outs[-1]
                else:
                    raise NotImplementedError
                outs.append(self.fpn_convs[used_backbone_levels](extra_source))
                for i in range(used_backbone_levels + 1, self.num_outs):
                    if self.relu_before_extra_convs:
                        outs.append(self.fpn_convs[i](F.relu(outs[-1])))
                    else:
                        outs.append(self.fpn_convs[i](outs[-1]))

        # for idx in range(len(outs)):
        #     # print(f'outs[{idx}].shape = {outs[idx].shape}')
        #     if idx == 2 or idx == 3 or idx == 4:
        #         continue
        #     mid = self.camixer(outs[idx], img_ori=img_ori)
        #     outs[idx] = self.ln(outs[idx] + mid)
        #
        # for idx in range(len(outs)):
        #     # print(f'outs[{idx}].shape = {outs[idx].shape}')
        #     if idx == 2 or idx == 3 or idx == 4:
        #         continue
        #     mid = self.camixer(outs[idx], img_ori=img_ori)
        #     outs[idx] = self.ln(outs[idx] + mid)


        for idx in range(len(outs)):
            # print(f'outs[{idx}].shape = {outs[idx].shape}')
            mid = self.camixer(outs[idx], img_ori=img_ori)
            outs[idx] = self.ln(outs[idx] * 0.7 + mid)

        
        # outs = [self.acmix_modules[i](out) for i, out in enumerate(outs)]
        # for idx in range(len(outs)):
        #     outs[idx] = self.acmix(outs[idx])

        return tuple(outs)
