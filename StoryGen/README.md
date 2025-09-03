# Intelligent Grimm - Open-ended Visual Storytelling via Latent Diffusion Models (CVPR 2024)

<!-- 项目标题：智能格林童话 - 基于潜在扩散模型的开放式视觉故事讲述 -->

This repository contains the official PyTorch implementation of StoryGen: https://arxiv.org/abs/2306.00973/

<!-- 本仓库包含StoryGen的官方PyTorch实现 -->

<div align="center">
   <img src="./teaser.png">
</div>

## Some Information
<!-- 相关信息链接 -->
[Project Page](https://haoningwu3639.github.io/StoryGen_Webpage/)  $\cdot$ [Paper](https://arxiv.org/abs/2306.00973/) $\cdot$ [Dataset](https://huggingface.co/datasets/haoningwu/StorySalon) $\cdot$ [Checkpoint](https://huggingface.co/haoningwu/StoryGen)

<!-- 项目页面、论文、数据集和预训练模型下载链接 -->

## Requirements
<!-- 环境要求 -->
- Python >= 3.8 (Recommend to use [Anaconda](https://www.anaconda.com/download/#linux) or [Miniconda](https://docs.conda.io/en/latest/miniconda.html))
- [PyTorch >= 1.12](https://pytorch.org/)
- xformers == 0.0.13
- diffusers == 0.13.1
- accelerate == 0.17.1
- transformers == 4.27.4

<!-- 推荐使用Anaconda或Miniconda创建环境 -->

A suitable [conda](https://conda.io/) environment named `storygen` can be created
and activated with:

```bash
conda env create -f environment.yaml
conda activate storygen
```

<!-- 使用提供的环境配置文件创建conda环境 -->

## Meta Data Preparation
<!-- 元数据准备 -->

#### Data from YouTube
<!-- 来自YouTube的数据 -->
We provide the metadata of our StorySalon dataset in `./data/metadata.json`. It includes the id, name, url, duration and the keyframe list after filtering the videos.

<!-- 我们在./data/metadata.json中提供了StorySalon数据集的元数据，包括视频ID、名称、URL、时长和过滤后的关键帧列表 -->

To download these videos, we recommend to use [youtube-dl](https://github.com/yt-dlp/yt-dlp) via:
```bash
youtube-dl --write-auto-sub -o 'file\%(title)s.%(ext)s' -f 135 [url]
```

<!-- 推荐使用youtube-dl下载视频，自动生成字幕 -->

The keyframes extracted with the following data processing pipeline (step 1) can be filtered according to the keyframe list provided in the metadata to avoid manual selection.

<!-- 通过数据处理管道提取的关键帧可以根据元数据中的关键帧列表进行过滤，避免手动选择 -->

The corresponding masks, story-level description and visual description can be extracted with the following data processing pipeline or downloaded from [here](https://huggingface.co/datasets/haoningwu/StorySalon).

<!-- 相应的掩码、故事级描述和视觉描述可以通过数据处理管道提取或从指定链接下载 -->

#### Data from Open-source Libraries
<!-- 来自开源库的数据 -->
For the open-source PDF data, you can directly download the frames, corresponding masks, description and narrative from [StorySalon](https://huggingface.co/datasets/haoningwu/StorySalon).

<!-- 对于开源PDF数据，可以直接从StorySalon下载帧、掩码、描述和叙述 -->

## Data Processing Pipeline
<!-- 数据处理管道 -->
The data processing pipeline includes several necessary steps: 
<!-- 数据处理管道包括以下几个必要步骤： -->
- Extract the keyframes and their corresponding subtitles;
<!-- 提取关键帧和对应的字幕 -->
- Detect and remove duplicate frames;
<!-- 检测并移除重复帧 -->
- Segment text, people, and headshots in images; and remove frames that only contain real people;
<!-- 分割图像中的文本、人物和头像；移除只包含真实人物的帧 -->
- Inpaint the text, headshots and real hands in the frames according to the segmentation mask;
<!-- 根据分割掩码修复帧中的文本、头像和真实手部 -->
- (Optional) Use Caption model combined with subtitles to generate a description of each image.
<!-- （可选）使用标题模型结合字幕生成每张图像的描述 -->

The keyframes and their corresponding subtitles can be extracted via:
```bash
python ./data_process/extract.py
```

<!-- 通过extract.py提取关键帧和对应字幕 -->

The duplicate frames can be detected and removed via:
```bash
CUDA_VISIBLE_DEVICES=0 python ./data_process/dup_remove.py
```

<!-- 通过dup_remove.py检测和移除重复帧 -->

The text, people and headshots can be segmented, and the frames that only contain real people are then removed via:
```bash
python ./data_process/yolov7/human_ocr_mask.py
```

<!-- 通过human_ocr_mask.py分割文本、人物和头像，移除只包含真实人物的帧 -->

The text, headshots and real hands in the frames can be inpainted with [SDM-Inpainting](https://github.com/CompVis/stable-diffusion), according to the segmentation mask via:
```bash
CUDA_VISIBLE_DEVICES=0 python ./data_process/SDM/inpaint.py
```

<!-- 使用SDM-Inpainting根据分割掩码修复帧中的文本、头像和真实手部 -->

Besides, we also provide the code to get story-level paired image-text samples.
<!-- 此外，我们还提供了获取故事级配对图像-文本样本的代码 -->
We can align the subtitles with visual frames by using Dynamic Time Warping(DTW) algorithm via:
```bash
CUDA_VISIBLE_DEVICES=0 python ./data_process/align.py
```

<!-- 使用动态时间规整(DTW)算法对齐字幕与视觉帧 -->

(Optional) You can use [TextBind](https://github.com/SihengLi99/TextBind) or [MiniGPT-v2](https://github.com/Vision-CAIR/MiniGPT-4) to obtain the caption of each image via:
```bash
CUDA_VISIBLE_DEVICES=0 python ./data_process/TextBind/main_caption.py
CUDA_VISIBLE_DEVICES=0 python ./data_process/MiniGPT-v2/main_caption.py
```

<!-- （可选）使用TextBind或MiniGPT-v2获取每张图像的标题 -->

(Discarded) Previous method: You can also use [ChatCaptioner](https://github.com/Vision-CAIR/ChatCaptioner/tree/main/ChatCaptioner) to obtain the caption of each image via:
```bash
CUDA_VISIBLE_DEVICES=0 python ./data_process/ChatCaptioner/main_caption.py
```

<!-- （已弃用）之前的方法：也可以使用ChatCaptioner获取每张图像的标题 -->

For a more detailed introduction to the data processing pipeline, please refer to `./data_process/README.md` and our paper.

<!-- 关于数据处理管道的更详细介绍，请参考./data_process/README.md和我们的论文 -->

## Training
<!-- 训练 -->

Before training, please download pre-trained StableDiffusion-1.5 from [SDM](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) (including vae, scheduler, tokenizer and unet). Then, all the pre-trained checkpoints should be placed into the corresponding location in the folder `./ckpt/stable-diffusion-v1-5/`

<!-- 训练前，请从SDM下载预训练的StableDiffusion-1.5（包括vae、scheduler、tokenizer和unet）。然后，将所有预训练检查点放置到./ckpt/stable-diffusion-v1-5/文件夹的相应位置 -->

For Stage 1, pre-train the self-attention layers in SDM for StyleTransfer via:
```bash
CUDA_VISIBLE_DEVICES=0 accelerate launch train_StorySalon_stage1.py
```

<!-- 第一阶段：预训练SDM中的自注意力层用于风格迁移 -->

For Stage 2, train the Visual-Language Context Module via:

```bash
CUDA_VISIBLE_DEVICES=0 accelerate launch train_StorySalon_stage2.py
```

<!-- 第二阶段：训练视觉-语言上下文模块 -->

For replicating the experiments on MS-COCO, train via:

```bash
CUDA_VISIBLE_DEVICES=0 accelerate launch train_COCO.py
```

<!-- 在MS-COCO上复现实验 -->

If you have multiple GPUs to accelerate the training process, you can use:
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch --multi_gpu train_StorySalon_stage2.py
```

<!-- 如果有多个GPU加速训练过程，可以使用多GPU训练 -->

## Inference
<!-- 推理 -->
```bash
CUDA_VISIBLE_DEVICES=0 accelerate launch inference.py
```

<!-- 使用accelerate启动推理 -->

## About the Testset
<!-- 关于测试集 -->
Regarding the test set in our StorySalon dataset, some researchers have reported that they are unable to obtain corresponding test data through our data processing pipeline due to certain YouTube videos being taken down.

<!-- 关于我们StorySalon数据集中的测试集，一些研究人员报告说，由于某些YouTube视频被下架，他们无法通过我们的数据处理管道获得相应的测试数据 -->

To address this issue, we have provided pre-processed test datasets for download via [Google Drive](https://drive.google.com/file/d/1o4ZzFyc4rTEFnud9FGhlTVftkw9QoJOp/view) or [HuggingFace](https://huggingface.co/datasets/haoningwu/StorySalon/blob/main/testset.zip), which can be used for testing and benchmarking purposes.

<!-- 为了解决这个问题，我们提供了预处理的测试数据集，可以通过Google Drive或HuggingFace下载，用于测试和基准测试 -->

In consideration of potential copyright risks associated with YouTube videos, we have not directly included the original video content.

<!-- 考虑到与YouTube视频相关的潜在版权风险，我们没有直接包含原始视频内容 -->

Please feel free to contact us if you have any questions regarding this part.

<!-- 如果您对这部分有任何问题，请随时联系我们 -->

## TODO
<!-- 待办事项 -->
- [x] Model & Training & Inference Code
<!-- 模型、训练和推理代码 -->
- [x] Dataset Processing Pipeline
<!-- 数据集处理管道 -->
- [x] Meta Data
<!-- 元数据 -->
- [x] Code Update
<!-- 代码更新 -->
- [x] Release Checkpoints
<!-- 发布检查点 -->
- [x] Data Update
<!-- 数据更新 -->
- [x] Share links for testset
<!-- 分享测试集链接 -->

## License
<!-- 许可证 -->
The code and checkpoints in this repository are under MIT license.
<!-- 本仓库中的代码和检查点采用MIT许可证 -->
The open-source books in the StorySalon dataset come from multiple online open-source libraries (please refer to the Appendix of our paper for more details), and they are all under CC-BY 4.0 license.
<!-- StorySalon数据集中的开源书籍来自多个在线开源库（详情请参考我们论文的附录），它们都采用CC-BY 4.0许可证 -->
It should be noted that, for the data extracted from the video data, we only provide YouTube URLs and data processing pipelines, if you wish to use them for commercial purposes, we recommend that you obey the relevant regulations of YouTube.
<!-- 需要注意的是，对于从视频数据中提取的数据，我们只提供YouTube URL和数据处理管道，如果您希望将其用于商业目的，我们建议您遵守YouTube的相关规定 -->

## Citation
<!-- 引用 -->
If you use this code for your research or project, please cite:

<!-- 如果您在研究中使用了此代码，请引用： -->

      @InProceedings{Liu_2024_CVPR,
            author    = {Liu, Chang and Wu, Haoning and Zhong, Yujie and Zhang, Xiaoyun and Wang, Yanfeng and Xie, Weidi},
            title     = {Intelligent Grimm - Open-ended Visual Storytelling via Latent Diffusion Models},
            booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
            month     = {June},
            year      = {2024},
            pages     = {6190-6200}
      }


## Acknowledgements
<!-- 致谢 -->
Many thanks to the code bases from [diffusers](https://github.com/huggingface/diffusers) and [SimpleSDM](https://github.com/haoningwu3639/SimpleSDM).

<!-- 非常感谢来自diffusers和SimpleSDM的代码库 -->

## Contact
<!-- 联系方式 -->
If you have any questions, please feel free to contact haoningwu3639@gmail.com or liuchang666@sjtu.edu.cn.

<!-- 如果您有任何问题，请随时联系我们的邮箱 -->
