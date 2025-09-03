"""
FlashAttention2 实现模块
提供高效的注意力机制实现，支持自注意力和交叉注意力
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math

# 尝试导入FlashAttention2，如果不可用则回退到标准注意力
try:
    from flash_attn import flash_attn_func, flash_attn_varlen_qkvpacked_func
    from flash_attn.bert_padding import unpad_input, pad_input
    FLASH_ATTN_AVAILABLE = True
except ImportError:
    FLASH_ATTN_AVAILABLE = False
    print("警告: FlashAttention2不可用，将回退到标准注意力机制。")


class FlashCrossAttention(nn.Module):
    """
    FlashAttention2 交叉注意力实现
    用于处理查询序列与键值序列之间的注意力计算
    """
    def __init__(
        self,
        query_dim: int,                    # 查询维度
        cross_attention_dim: Optional[int] = None,  # 交叉注意力维度
        heads: int = 8,                    # 注意力头数
        dim_head: int = 64,                # 每个头的维度
        dropout: float = 0.0,              # Dropout率
        bias: bool = False,                # 是否使用偏置
        upcast_attention: bool = False,    # 是否上采样注意力
    ):
        super().__init__()
        inner_dim = dim_head * heads
        cross_attention_dim = cross_attention_dim if cross_attention_dim is not None else query_dim

        self.heads = heads
        self.scale = dim_head ** -0.5      # 缩放因子
        self.upcast_attention = upcast_attention

        # 线性变换层：查询、键、值、输出
        self.to_q = nn.Linear(query_dim, inner_dim, bias=bias)
        self.to_k = nn.Linear(cross_attention_dim, inner_dim, bias=bias)
        self.to_v = nn.Linear(cross_attention_dim, inner_dim, bias=bias)
        self.to_out = nn.Linear(inner_dim, query_dim)

        self.dropout = dropout

    def forward(
        self,
        hidden_states: torch.FloatTensor,                    # 输入隐藏状态
        encoder_hidden_states: Optional[torch.FloatTensor] = None,  # 编码器隐藏状态
        attention_mask: Optional[torch.FloatTensor] = None,  # 注意力掩码
        **kwargs
    ) -> torch.FloatTensor:
        # 如果FlashAttention2不可用，回退到标准注意力
        if not FLASH_ATTN_AVAILABLE:
            return self._fallback_attention(hidden_states, encoder_hidden_states, attention_mask)

        batch_size, sequence_length, _ = hidden_states.shape
        
        # 投影到Q, K, V
        q = self.to_q(hidden_states)
        k = self.to_k(encoder_hidden_states) if encoder_hidden_states is not None else self.to_k(hidden_states)
        v = self.to_v(encoder_hidden_states) if encoder_hidden_states is not None else self.to_v(hidden_states)

        # 重塑为FlashAttention格式
        q = q.view(batch_size, sequence_length, self.heads, -1).transpose(1, 2)
        k = k.view(batch_size, -1, self.heads, -1).transpose(1, 2)
        v = v.view(batch_size, -1, self.heads, -1).transpose(1, 2)

        # 处理注意力掩码（用于FlashAttention）
        if attention_mask is not None:
            # 将注意力掩码转换为FlashAttention期望的格式
            attention_mask = attention_mask.view(batch_size, -1)
            q_unpad, indices_q, cu_seqlens_q, max_seqlen_q = unpad_input(q, attention_mask)
            k_unpad, _, cu_seqlens_k, max_seqlen_k = unpad_input(k, attention_mask)
            v_unpad, _, _, _ = unpad_input(v, attention_mask)
            
            # 使用FlashAttention计算
            output_unpad = flash_attn_func(
                q_unpad, k_unpad, v_unpad,
                cu_seqlens=cu_seqlens_q,
                max_seqlen=max_seqlen_q,
                dropout_p=self.dropout if self.training else 0.0,
                softmax_scale=self.scale,
            )
            
            # 重新填充输出
            output = pad_input(output_unpad, indices_q, batch_size, max_seqlen_q)
        else:
            # 无掩码的FlashAttention计算
            output = flash_attn_func(
                q, k, v,
                dropout_p=self.dropout if self.training else 0.0,
                softmax_scale=self.scale,
            )

        # 重塑回原始格式
        output = output.transpose(1, 2).contiguous().view(batch_size, sequence_length, -1)
        output = self.to_out(output)
        
        return output

    def _fallback_attention(
        self,
        hidden_states: torch.FloatTensor,
        encoder_hidden_states: Optional[torch.FloatTensor] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
    ) -> torch.FloatTensor:
        """
        当FlashAttention2不可用时的回退注意力实现
        使用标准注意力机制
        """
        batch_size, sequence_length, _ = hidden_states.shape
        
        # 投影到Q, K, V
        q = self.to_q(hidden_states)
        k = self.to_k(encoder_hidden_states) if encoder_hidden_states is not None else self.to_k(hidden_states)
        v = self.to_v(encoder_hidden_states) if encoder_hidden_states is not None else self.to_v(hidden_states)

        # 重塑为标准注意力格式
        q = q.view(batch_size, sequence_length, self.heads, -1).transpose(1, 2)
        k = k.view(batch_size, -1, self.heads, -1).transpose(1, 2)
        v = v.view(batch_size, -1, self.heads, -1).transpose(1, 2)

        # 标准注意力计算
        attention_scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        
        if attention_mask is not None:
            attention_scores = attention_scores + attention_mask

        attention_probs = F.softmax(attention_scores, dim=-1)
        attention_probs = F.dropout(attention_probs, p=self.dropout, training=self.training)
        
        output = torch.matmul(attention_probs, v)
        output = output.transpose(1, 2).contiguous().view(batch_size, sequence_length, -1)
        output = self.to_out(output)
        
        return output


class FlashSelfAttention(nn.Module):
    """
    FlashAttention2 自注意力实现
    用于处理序列内部的注意力计算
    """
    def __init__(
        self,
        query_dim: int,                    # 查询维度
        heads: int = 8,                    # 注意力头数
        dim_head: int = 64,                # 每个头的维度
        dropout: float = 0.0,              # Dropout率
        bias: bool = False,                # 是否使用偏置
        upcast_attention: bool = False,    # 是否上采样注意力
    ):
        super().__init__()
        inner_dim = dim_head * heads

        self.heads = heads
        self.scale = dim_head ** -0.5      # 缩放因子
        self.upcast_attention = upcast_attention

        # 线性变换层：QKV合并投影和输出投影
        self.to_qkv = nn.Linear(query_dim, inner_dim * 3, bias=bias)
        self.to_out = nn.Linear(inner_dim, query_dim)

        self.dropout = dropout

    def forward(
        self,
        hidden_states: torch.FloatTensor,                    # 输入隐藏状态
        attention_mask: Optional[torch.FloatTensor] = None,  # 注意力掩码
        **kwargs
    ) -> torch.FloatTensor:
        # 如果FlashAttention2不可用，回退到标准注意力
        if not FLASH_ATTN_AVAILABLE:
            return self._fallback_attention(hidden_states, attention_mask)

        batch_size, sequence_length, _ = hidden_states.shape
        
        # 投影到QKV
        qkv = self.to_qkv(hidden_states)
        qkv = qkv.view(batch_size, sequence_length, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # 处理注意力掩码（用于FlashAttention）
        if attention_mask is not None:
            # 将注意力掩码转换为FlashAttention期望的格式
            attention_mask = attention_mask.view(batch_size, -1)
            q_unpad, indices_q, cu_seqlens_q, max_seqlen_q = unpad_input(q, attention_mask)
            k_unpad, _, cu_seqlens_k, max_seqlen_k = unpad_input(k, attention_mask)
            v_unpad, _, _, _ = unpad_input(v, attention_mask)
            
            # 使用FlashAttention计算
            output_unpad = flash_attn_func(
                q_unpad, k_unpad, v_unpad,
                cu_seqlens=cu_seqlens_q,
                max_seqlen=max_seqlen_q,
                dropout_p=self.dropout if self.training else 0.0,
                softmax_scale=self.scale,
            )
            
            # 重新填充输出
            output = pad_input(output_unpad, indices_q, batch_size, max_seqlen_q)
        else:
            # 无掩码的FlashAttention计算
            output = flash_attn_func(
                q, k, v,
                dropout_p=self.dropout if self.training else 0.0,
                softmax_scale=self.scale,
            )

        # 重塑回原始格式
        output = output.transpose(1, 2).contiguous().view(batch_size, sequence_length, -1)
        output = self.to_out(output)
        
        return output

    def _fallback_attention(
        self,
        hidden_states: torch.FloatTensor,
        attention_mask: Optional[torch.FloatTensor] = None,
    ) -> torch.FloatTensor:
        """
        当FlashAttention2不可用时的回退注意力实现
        使用标准注意力机制
        """
        batch_size, sequence_length, _ = hidden_states.shape
        
        # 投影到QKV
        qkv = self.to_qkv(hidden_states)
        qkv = qkv.view(batch_size, sequence_length, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # 标准注意力计算
        attention_scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        
        if attention_mask is not None:
            attention_scores = attention_scores + attention_mask

        attention_probs = F.softmax(attention_scores, dim=-1)
        attention_probs = F.dropout(attention_probs, p=self.dropout, training=self.training)
        
        output = torch.matmul(attention_probs, v)
        output = output.transpose(1, 2).contiguous().view(batch_size, sequence_length, -1)
        output = self.to_out(output)
        
        return output
