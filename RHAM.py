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


class RHAM(nn.Module):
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

