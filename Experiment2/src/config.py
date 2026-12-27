"""Default configuration constants and topic hint prompts."""

from __future__ import annotations

from pathlib import Path

DEFAULT_DB_DIR = Path("chroma_db")

# Multilingual lightweight SentenceTransformers model (pure CPU, supports Chinese & English)
DEFAULT_TEXT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# CLIP ViT-B-32 image encoder paired with aligned multilingual text encoder
DEFAULT_CLIP_IMAGE_MODEL = "sentence-transformers/clip-ViT-B-32"
DEFAULT_CLIP_TEXT_MODEL = "sentence-transformers/clip-ViT-B-32-multilingual-v1"

DEFAULT_MAX_PAGES = 20
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 150

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Enrich short acronyms / domain labels with general domain concepts
# while preserving the exact user-specified folder name.
TOPIC_HINTS: dict[str, str] = {
    "cv": (
        "Computer Vision: image classification, image recognition, object detection, "
        "instance segmentation, semantic segmentation, convolutional neural networks, "
        "visual representation learning, self-supervised visual features"
    ),
    "computer vision": (
        "Computer Vision: image recognition, object detection, image segmentation, "
        "visual representation learning, convolutional networks, visual encoders"
    ),
    "计算机视觉": (
        "Computer Vision 计算机视觉: image recognition, object detection, segmentation, "
        "convolutional neural networks, visual representation learning"
    ),
    "nlp": (
        "Natural Language Processing: machine translation, sequence transduction, "
        "self-attention, language modeling, large language models, text understanding, "
        "sentence embeddings, question answering, passage retrieval, retrieval-augmented generation"
    ),
    "natural language processing": (
        "Natural Language Processing: language modeling, machine translation, "
        "text understanding, question answering, information retrieval, large language models"
    ),
    "自然语言处理": (
        "Natural Language Processing 自然语言处理: language models, machine translation, "
        "text understanding, question answering, text embeddings, retrieval"
    ),
    "multimodal": (
        "Multimodal Learning and Vision-Language Models: contrastive image-text pretraining, "
        "cross-modal alignment, visual instruction tuning, image captioning, "
        "visual question answering, unified vision-language understanding"
    ),
    "vlm": (
        "Vision-Language Model: multimodal pretraining, image-text alignment, "
        "visual question answering, visual instruction tuning, image captioning"
    ),
    "多模态": (
        "Multimodal Vision-Language Learning 多模态: image-text matching, cross-modal alignment, "
        "visual instruction tuning, vision-language models, image captioning"
    ),
    "generative": (
        "Generative Models: variational autoencoders, generative adversarial networks, "
        "denoising diffusion probabilistic models, latent diffusion, flow matching, "
        "rectified flow, image synthesis, video generation"
    ),
    "diffusion": (
        "Diffusion and Flow Generative Models: denoising diffusion, latent diffusion, "
        "score-based generative modeling, flow matching, image and video synthesis"
    ),
    "生成模型": (
        "Generative Models 生成模型: variational autoencoders, adversarial networks, "
        "diffusion models, flow matching, image synthesis, video generation"
    ),
    "rl": (
        "Reinforcement Learning: Markov decision process, Q-learning, Atari games, "
        "policy gradient, policy optimization, actor-critic, reward maximization, "
        "continuous control, world models, agent environment interaction"
    ),
    "reinforcement learning": (
        "Reinforcement Learning: policy optimization, Q-learning, actor-critic, "
        "reward signal, game playing, decision making, control agents, world models"
    ),
    "强化学习": (
        "Reinforcement Learning 强化学习: Q-learning, policy optimization, actor-critic, "
        "reward maximization, control agents, world models"
    ),
    "embodied": (
        "Embodied AI and Robotics: vision-language-action models, robotic manipulation, "
        "robot control, robot embodiments, physical world interaction, "
        "self-supervised video prediction and action planning"
    ),
    "robotics": (
        "Robotics and Embodied Intelligence: robot manipulation, vision-language-action, "
        "robotic control policies, physical interaction, planning"
    ),
    "具身智能": (
        "Embodied Intelligence 具身智能: robotic control, manipulation, vision-language-action, "
        "physical world interaction, video prediction and planning"
    ),
}
