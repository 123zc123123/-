"""
StoryGen 推理脚本
用于使用训练好的模型进行图像生成

这个脚本提供了完整的推理功能，支持：
1. 基于文本提示的图像生成
2. 基于参考图像的风格迁移
3. 多图像条件生成
4. 自回归故事生成
"""

import os
from typing import Optional
from torchvision import transforms
from PIL import Image
from typing import List, Optional, Union

import numpy as np
import torch
import torch.utils.data
import torch.utils.checkpoint

from accelerate import Accelerator
from accelerate.logging import get_logger
from diffusers import AutoencoderKL, DDIMScheduler
from diffusers.utils.import_utils import is_xformers_available
from transformers import AutoTokenizer, CLIPTextModel

from utils.util import get_time_string
from model.unet_2d_condition import UNet2DConditionModel
from model.pipeline import StableDiffusionPipeline
from model.flash_attention import FLASH_ATTN_AVAILABLE

logger = get_logger(__name__)

def test(
    pretrained_model_path: str,               # 预训练模型路径
    logdir: str,                              # 日志目录
    prompt: str,                              # 文本提示
    ref_prompt: Union[str, List[str]],        # 参考文本提示
    ref_image: Union[str, List[str]],         # 参考图像路径
    num_inference_steps: int = 40,            # 推理步数
    guidance_scale: float = 7.0,              # 引导尺度
    image_guidance_scale: float = 3.5,        # 图像引导尺度
    num_sample_per_prompt: int = 10,          # 每个提示生成的样本数
    stage: str = "multi-image-condition",     # 生成模式：["multi-image-condition", "auto-regressive", "no"]
    mixed_precision: Optional[str] = "fp16",  # 混合精度类型
):
    """
    测试函数
    使用训练好的模型进行图像生成
    
    Args:
        pretrained_model_path: 预训练模型路径
        logdir: 输出日志目录
        prompt: 主要文本提示
        ref_prompt: 参考文本提示列表
        ref_image: 参考图像路径列表
        num_inference_steps: 推理步数
        guidance_scale: 文本引导尺度
        image_guidance_scale: 图像引导尺度
        num_sample_per_prompt: 每个提示生成的样本数
        stage: 生成模式
        mixed_precision: 混合精度类型
    """
    # 创建带时间戳的日志目录
    time_string = get_time_string()
    logdir += f"_{time_string}"
    
    if not os.path.exists(logdir):
        os.makedirs(logdir)
    
    # 初始化加速器
    accelerator = Accelerator(mixed_precision=mixed_precision)

    # 加载预训练模型组件
    tokenizer = AutoTokenizer.from_pretrained(pretrained_model_path, subfolder="tokenizer", use_fast=False)
    text_encoder = CLIPTextModel.from_pretrained(pretrained_model_path, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(pretrained_model_path, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(pretrained_model_path, subfolder="unet")
    scheduler = DDIMScheduler.from_pretrained(pretrained_model_path, subfolder="scheduler")
    
    # 创建pipeline
    pipeline = StableDiffusionPipeline(
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        unet=unet,
        scheduler=scheduler,
    )

    # 检查并启用FlashAttention2或xformers
    if FLASH_ATTN_AVAILABLE:
        logger.info("FlashAttention2可用，将用于内存高效注意力。")
    elif is_xformers_available():
        try:
            pipeline.enable_xformers_memory_efficient_attention()
            logger.info("使用xformers进行内存高效注意力。")
        except Exception as e:
            logger.warning(
                "无法启用内存高效注意力。请确保xformers安装正确且GPU可用"
                f": {e}"
            )
    else:
        logger.warning("FlashAttention2和xformers都不可用。使用标准注意力。")
    
    # 准备模型和数据
    unet, pipeline = accelerator.prepare(unet, pipeline)

    # 设置数据类型
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    # 将模型移动到设备并设置数据类型
    vae.to(accelerator.device, dtype=weight_dtype)
    text_encoder.to(accelerator.device, dtype=weight_dtype)
    unet.to(accelerator.device, dtype=weight_dtype)
    
    # 初始化跟踪器
    if accelerator.is_main_process:
        accelerator.init_trackers("StoryGen")

    # 设置为评估模式
    vae.eval()
    text_encoder.eval()
    unet.eval()
    
    # 加载和预处理参考图像
    ref_images= []
    for id in ref_image:
        r_image = Image.open(id).convert('RGB').resize((512, 512))
        r_image = transforms.ToTensor()(r_image)
        ref_images.append(np.ascontiguousarray(r_image))
    ref_images = torch.from_numpy(np.ascontiguousarray(ref_images)).float()
    for ref_image in ref_images:
        ref_image = ref_image * 2. - 1.
    ref_images = ref_images.unsqueeze(0)

    # 生成随机种子用于可重现的生成
    sample_seeds = torch.randint(0, 100000, (num_sample_per_prompt,))
    sample_seeds = sorted(sample_seeds.numpy().tolist())
    
    # 创建随机数生成器
    generator = []
    for seed in sample_seeds:
        generator_temp = torch.Generator(device=accelerator.device)
        generator_temp.manual_seed(seed)
        generator.append(generator_temp)
    
    # 使用pipeline生成图像
    with torch.no_grad():
        output = pipeline(
            stage = stage,
            prompt = prompt,
            image_prompt = ref_images,
            prev_prompt = ref_prompt,
            height = 512,
            width = 512,
            generator = generator,
            num_inference_steps = num_inference_steps,
            guidance_scale = guidance_scale,
            image_guidance_scale = image_guidance_scale,
            num_images_per_prompt=num_sample_per_prompt,
        ).images
    
    # 保存生成的图像
    images = []
    for i, image in enumerate(output):
        images.append(image[0])
        images[i].save(os.path.join(logdir, f"{sample_seeds[i]}_output.png"))


if __name__ == "__main__":
    # 推理配置
    pretrained_model_path = '/checkpoint_StorySalon/'    # 预训练模型路径
    logdir = "./inference_StorySalon/"                   # 输出目录
    num_inference_steps = 40                             # 推理步数
    guidance_scale = 7                                   # 引导尺度
    image_guidance_scale = 3.5                          # 图像引导尺度
    num_sample_per_prompt = 10                          # 每个提示生成的样本数
    mixed_precision = "fp16"                            # 混合精度类型
    stage = 'auto-regressive'                           # 生成模式：["multi-image-condition", "auto-regressive", "no"]
    
    # 测试提示和参考数据
    prompt = "The white cat is running after the black-haired man."
    prev_p = ["The black-haired man", "The white cat."]
    ref_image = ["./data/boy.jpg", 
                 ".data/whitecat1.jpg"]

    # 执行推理
    test(pretrained_model_path, 
         logdir, 
         prompt, 
         prev_p, 
         ref_image, 
         num_inference_steps, 
         guidance_scale, 
         image_guidance_scale, 
         num_sample_per_prompt,
         stage, 
         mixed_precision)

# 使用命令：CUDA_VISIBLE_DEVICES=0 accelerate launch inference.py