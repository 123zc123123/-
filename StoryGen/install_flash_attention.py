#!/usr/bin/env python3
"""
FlashAttention2 安装脚本
用于StoryGen项目
此脚本帮助安装FlashAttention2并检测正确的CUDA版本
"""

import subprocess
import sys
import platform
import torch

def get_cuda_version():
    """
    从PyTorch获取CUDA版本
    返回: CUDA版本字符串或None（如果CUDA不可用）
    """
    if torch.cuda.is_available():
        cuda_version = torch.version.cuda
        print(f"检测到CUDA版本: {cuda_version}")
        return cuda_version
    else:
        print("CUDA不可用。FlashAttention2需要CUDA支持。")
        return None

def get_python_version():
    """
    获取Python版本
    返回: Python版本字符串（如"3.8"）
    """
    version = sys.version_info
    return f"{version.major}.{version.minor}"

def install_flash_attention():
    """
    安装FlashAttention2
    尝试多种安装方法，包括预编译包和源码编译
    返回: 安装是否成功
    """
    print("正在安装FlashAttention2...")
    
    # 获取系统信息
    cuda_version = get_cuda_version()
    python_version = get_python_version()
    
    if not cuda_version:
        print("错误: FlashAttention2需要CUDA支持")
        return False
    
    try:
        # 尝试安装flash-attn
        print("尝试安装flash-attn...")
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "flash-attn==2.3.3"
        ])
        print("FlashAttention2安装成功！")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"安装flash-attn失败: {e}")
        print("\n尝试其他安装方法...")
        
        # 尝试使用特定CUDA版本
        try:
            print(f"尝试使用CUDA {cuda_version}安装flash-attn...")
            subprocess.check_call([
                sys.executable, "-m", "pip", "install", 
                f"flash-attn==2.3.3+cu{cuda_version.replace('.', '')}"
            ])
            print("FlashAttention2安装成功！")
            return True
        except subprocess.CalledProcessError as e2:
            print(f"使用特定CUDA版本安装失败: {e2}")
            
            # 尝试从源码编译
            try:
                print("尝试从源码编译...")
                subprocess.check_call([
                    sys.executable, "-m", "pip", "install", 
                    "flash-attn==2.3.3", "--no-build-isolation"
                ])
                print("FlashAttention2安装成功！")
                return True
            except subprocess.CalledProcessError as e3:
                print(f"从源码编译失败: {e3}")
                print("\n需要手动安装。")
                print("请访问: https://github.com/Dao-AILab/flash-attention")
                print("并按照您系统的安装说明进行操作。")
                return False

def test_flash_attention():
    """
    测试FlashAttention2是否正常工作
    创建测试张量并运行FlashAttention计算
    返回: 测试是否成功
    """
    try:
        import flash_attn
        print("FlashAttention2导入成功！")
        
        # 测试基本功能
        import torch
        from flash_attn import flash_attn_func
        
        # 创建测试张量
        batch_size, seqlen, nheads, d = 2, 4, 2, 8
        q = torch.randn(batch_size, seqlen, nheads, d, device='cuda', dtype=torch.float16)
        k = torch.randn(batch_size, seqlen, nheads, d, device='cuda', dtype=torch.float16)
        v = torch.randn(batch_size, seqlen, nheads, d, device='cuda', dtype=torch.float16)
        
        # 测试FlashAttention
        output = flash_attn_func(q, k, v)
        print("FlashAttention2测试成功！")
        return True
        
    except ImportError:
        print("未找到FlashAttention2！")
        return False
    except Exception as e:
        print(f"FlashAttention2测试失败: {e}")
        return False

def main():
    """
    主安装函数
    检查是否已安装，如果未安装则进行安装并测试
    """
    print("=" * 50)
    print("StoryGen的FlashAttention2安装")
    print("=" * 50)
    
    # 检查是否已经安装
    if test_flash_attention():
        print("FlashAttention2已经安装并正常工作！")
        return
    
    # 安装FlashAttention2
    if install_flash_attention():
        # 测试安装
        if test_flash_attention():
            print("\n" + "=" * 50)
            print("FlashAttention2安装完成！")
            print("您现在可以在StoryGen中使用FlashAttention2了。")
            print("=" * 50)
        else:
            print("\nFlashAttention2安装完成但测试失败。")
            print("请检查您的CUDA安装并重试。")
    else:
        print("\nFlashAttention2安装失败。")
        print("请手动安装或使用标准注意力机制。")

if __name__ == "__main__":
    main()
