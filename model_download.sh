conda create -n modelsc python=3.10
conda activate modelsc
pip install modelscope


cd /root/models/
mkdir internvl-U
cd internvl-U
modelscope download --model OpenGVLab/InternVL-U --local_dir .


cd /root/models/
mkdir z-image
cd z-image
modelscope download --model Tongyi-MAI/Z-Image --local_dir .


conda activate modelsc
cd /root/models/
mkdir janus
cd janus
modelscope download --model deepseek-ai/Janus-Pro-7B --local_dir .

conda activate modelsc
cd /root/models/
mkdir z-image-turbo
cd z-image-turbo
modelscope download --model Tongyi-MAI/Z-Image-Turbo --local_dir .


# diffuser运行各种文生图模型的环境
conda create -n diffu python=3.10
conda activate diffu
# 从源码安装 Diffusers
pip install git+https://github.com/huggingface/diffusers.git
# 安装 PyTorch（根据 CUDA 版本选择）
pip install torch==2.7.0 torchvision --index-url https://download.pytorch.org/whl/cu126
# 安装其他依赖
pip install transformers accelerate safetensors
pip install fastapi uvicorn
