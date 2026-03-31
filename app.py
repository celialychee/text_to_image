import torch
from diffusers import ZImagePipeline, ZImageImg2ImgPipeline
from PIL import Image

#=================
#-----文生图------
#=================
# # 加载模型
# pipe = ZImagePipeline.from_pretrained(
#     "/root/models/z-image",
#     torch_dtype=torch.bfloat16,
# ).to("cuda")


# # 生成图像
# # prompt = "一张专业摄影作品，东方女性，现代时尚服装，8K分辨率"
# # prompt = """
# # Generate a professional academic journal style figure for the paper below so as to visualize the method it proposes, below is the method section of this paper:

# # 模型加载 → 启动 FastAPI 服务 → 定义 image_generation 接口 → 接收用户输入的 prompt 与生成参数 → 调用 ZImagePipeline 执行推理生成图像 → 将生成结果保存或转为字节流 → 返回图像响应给客户端。

# # The figure should be engaging and using academic journal style with cute characters
# # """
# prompt = """
# 生成一张专业风格的流程图描述下面文字描述的流程：

# 1.模型加载
# 2.启动 FastAPI 服务，定义 image_generation 接口
# 3.接收用户输入的 prompt 与生成参数
# 4.调用 ZImagePipeline 执行推理生成图像，将生成结果保存或转为字节流，返回图像响应给客户端。

# 图片需要有卡通logo、箭头等元素，背景颜色需要为纯白色，清晰度为4K。
# """
# image = pipe(
#     prompt=prompt,
#     num_inference_steps=45,
#     guidance_scale=7,  # Turbo 版本必须为 0
#     height=512,
#     width=1024,
# ).images[0]

# # 保存
# image.save("output.png")

#=================
#-----文图生图------
#=================
# 2. 加载模型，使用 ZImageImg2ImgPipeline
pipe = ZImageImg2ImgPipeline.from_pretrained(
    "/root/models/z-image",
    torch_dtype=torch.bfloat16,
).to("cuda")

# 3. 加载参考图片
reference_image_path = "style1.png" # 请确保此路径下有图片
init_image = Image.open(reference_image_path).convert("RGB")
# 调整参考图片大小以匹配生成尺寸（可选，但推荐）
# 这里我们保持与生成尺寸一致
init_image = init_image.resize((512, 512))

# 4. 生成图像
prompt = """
生成一张专业风格的流程图描述下面文字描述的流程：

1.模型加载
2.启动 FastAPI 服务，定义 image_generation 接口
3.接收用户输入的 prompt 与生成参数
4.调用 ZImagePipeline 执行推理生成图像，将生成结果保存或转为字节流，返回图像响应给客户端。

图片需要有卡通logo、箭头等元素，背景颜色需要为纯白色，清晰度为4K。
"""

# 5. 调用图生图管道
# 注意：图生图模式下，guidance_scale 通常可以设为 0
image = pipe(
    prompt=prompt,
    image=init_image,       # 传递参考图片
    strength=0.75,          # 控制参考图片的影响程度 (0.0 - 1.0)
    num_inference_steps=15,
    guidance_scale=0.0,     # 图生图模式下，guidance_scale 通常设为 0
    height=512,
    width=512,
).images[0]

# 6. 保存生成的图像
image.save("output.png")


# from diffusers import StableDiffusionPipeline
# import torch
# pipe = StableDiffusionPipeline.from_pretrained(
#         "/root/models/janus",
#         torch_dtype=torch.float16,
#         safety_checker=None
#     )
# prompt = """
# 生成一张专业风格的流程图描述下面文字描述的流程：
# 1.模型加载
# 2.启动 FastAPI 服务，定义 image_generation 接口
# 3.接收用户输入的 prompt 与生成参数
# 4.调用 ZImagePipeline 执行推理生成图像，将生成结果保存或转为字节流，返回图像响应给客户端。
# 图片需要有logo、箭头等元素，背景颜色需要为纯白色。
# """
# image = pipe(
#     prompt=prompt,
#     height=512,
#     width=512,
# ).images[0]

# # 保存
# image.save("output.png")


# from fastapi import FastAPI
# from pydantic import BaseModel
# from diffusers import ZImagePipeline
# import torch
# from PIL import Image
# import io
# import base64
# from typing import Optional, List, Dict, Any

# # ----------------------------
# # 模型初始化（只加载一次）
# # ----------------------------
# pipe = ZImagePipeline.from_pretrained(
#     "/root/models/z-image",
#     torch_dtype=torch.bfloat16,
# ).to("cuda")

# # ----------------------------
# # FastAPI app
# # ----------------------------
# app = FastAPI(title="Local Image Generation API")

# # ----------------------------
# # 请求数据结构
# # ----------------------------
# class MessageContentImage(BaseModel):
#     type: str
#     text: Optional[str] = None
#     image_url: Optional[Dict[str, Dict[str, str]]] = None

# class Message(BaseModel):
#     role: str
#     content: Any  # 可以是 str 或 list[dict]

# class GenerateRequest(BaseModel):
#     model: str
#     messages: List[Message]

# # ----------------------------
# # POST /image_generation 接口
# # ----------------------------
# @app.post("/image_generation")
# def image_generation(request: GenerateRequest):
#     try:
#         # 取第一个消息
#         msg = request.messages[0]

#         # 判断是否包含 reference_image
#         if isinstance(msg.content, str):
#             prompt = msg.content
#         elif isinstance(msg.content, list):
#             prompt_parts = []
#             for item in msg.content:
#                 if isinstance(item, dict) and item.get("type") == "text":
#                     prompt_parts.append(item.get("text", ""))
#             prompt = " ".join(prompt_parts)
#         else:
#             prompt = " "

#         # 调用模型生成图像
#         image = pipe(
#             prompt=prompt,
#             num_inference_steps=8,
#             guidance_scale=0.0,  # Turbo 版本必须为 0
#             height=1024,
#             width=1024,
#         ).images[0]

#         # 转为 base64
#         buf = io.BytesIO()
#         image.save(buf, format="PNG")
#         img_bytes = buf.getvalue()
#         img_b64 = base64.b64encode(img_bytes).decode("utf-8")
#         data_uri = f"data:image/png;base64,{img_b64}"

#         # 返回符合 OpenAI SDK 格式的 JSON
#         return {
#             "id": "local-completion",
#             "object": "image_generation",
#             "choices": [
#                 {
#                     "index": 0,
#                     "message": {
#                         "role": "assistant",
#                         "content": data_uri,
#                     }
#                 }
#             ]
#         }

#     except Exception as e:
#         return {"error": str(e)}