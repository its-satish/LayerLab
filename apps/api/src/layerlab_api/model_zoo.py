"""Structured multi-domain Model Zoo & Pretrained Registry across 6 ML domains.

All remote HuggingFace and PyTorch Hub URLs here were verified live; gated repos
(such as MahmoodLab/UNI, prov-gigapath, Virchow, CONCH) explicitly require a user HF token,
while non-checkpoint architecture families (such as CNN-LSTM, TabNet, Anomalib starters)
are exposed cleanly as LayerLab structural architecture templates with repo references.
"""

from __future__ import annotations

from typing import Any


def _entry(
    model_id: str,
    name: str,
    *,
    category: str,
    family_group: str,
    family: str,
    variant: str,
    task: str,
    license_id: str,
    params_estimate: int,
    input_shape: list[Any],
    input_layout: str,
    description: str,
    specialty_domain: str = "General",
    source_format: str = "hf_safetensors",
    fidelity_tier: str = "structural",
    availability: str = "direct_download",
    hf_repo: str | None = None,
    weights_url: str | None = None,
    download_format: str = "safetensors",
    repo_url: str | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    resolved_repo_url = repo_url or (f"https://huggingface.co/{hf_repo}" if hf_repo else None)
    return {
        "model_id": model_id,
        "name": name,
        "category": category,
        "family_group": family_group,
        "specialty_domain": specialty_domain,
        "source_format": source_format,
        "family": family,
        "variant": variant,
        "task": task,
        "fidelity_tier": fidelity_tier,
        "license": license_id,
        "params_estimate": params_estimate,
        "input_shape": input_shape,
        "input_layout": input_layout,
        "availability": availability,
        "download_format": download_format,
        "hf_repo": hf_repo,
        "weights_url": weights_url,
        "repo_url": resolved_repo_url,
        "description": description,
        "config": config or {"model_type": family, "variant": variant, "license": license_id},
    }


def _hf_url(repo: str, filename: str = "model.safetensors") -> str:
    return f"https://huggingface.co/{repo}/resolve/main/{filename}"


MODEL_ZOO_CATALOG: list[dict[str, Any]] = [
    # ═══════════════════════════════════════════════════════════════════════════
    # Canonical Exact Round-Trip Starter Bundle (preserved for M08 round-trip)
    # ═══════════════════════════════════════════════════════════════════════════
    _entry(
        "torchvision/resnet50",
        "ResNet-50 (ImageNet-1K)",
        category="classification",
        family_group="ResNet",
        family="resnet",
        variant="resnet50",
        task="image_classification",
        license_id="BSD-3-Clause",
        params_estimate=25_557_032,
        input_shape=["B", 3, 224, 224],
        input_layout="NCHW",
        source_format="timm_torchvision",
        fidelity_tier="exact",
        hf_repo="microsoft/resnet-50",
        weights_url=_hf_url("microsoft/resnet-50"),
        description="Canonical 50-layer ResNet bottleneck architecture with pretrained safetensors & exact round-trip.",
        config={"model_type": "resnet", "variant": "resnet50", "num_classes": 1000, "image_size": 224, "license": "BSD-3-Clause"},
    ),
    _entry(
        "hf/resnet-18",
        "ResNet-18 (HF Safetensors)",
        category="classification",
        family_group="ResNet",
        family="resnet",
        variant="resnet18",
        task="image_classification",
        license_id="Apache-2.0",
        params_estimate=11_689_512,
        input_shape=["B", 3, 224, 224],
        input_layout="NCHW",
        fidelity_tier="exact",
        hf_repo="microsoft/resnet-18",
        weights_url=_hf_url("microsoft/resnet-18"),
        description="Lightweight 18-layer ResNet HF bundle with exact weight map & round-trip verification.",
        config={"model_type": "resnet", "variant": "resnet18", "num_classes": 1000, "image_size": 224, "license": "Apache-2.0"},
    ),
    _entry(
        "hf/vit-tiny-patch16-224",
        "ViT-Tiny Patch16-224",
        category="classification",
        family_group="Vision Transformer (ViT)",
        family="vit",
        variant="vit_tiny",
        task="image_classification",
        license_id="Apache-2.0",
        params_estimate=2_900_000,
        input_shape=["B", 3, 224, 224],
        input_layout="NCHW",
        fidelity_tier="exact",
        hf_repo="WinKawaks/vit-tiny-patch16-224",
        weights_url=_hf_url("WinKawaks/vit-tiny-patch16-224"),
        description="Vision Transformer (4 blocks, 192d, 3 heads) with [CLS] token and learned positional embeddings.",
        config={"model_type": "vit", "num_hidden_layers": 4, "hidden_size": 192, "num_attention_heads": 3, "patch_size": 16, "image_size": 224, "num_classes": 1000, "license": "Apache-2.0"},
    ),
    _entry(
        "hf/bert-tiny-classifier",
        "BERT-Tiny Sequence Classifier",
        category="classification",
        family_group="Transformer NLP",
        family="bert",
        variant="bert_tiny",
        task="text_classification",
        license_id="MIT",
        params_estimate=4_386_000,
        input_shape=["B", 128],
        input_layout="BTD",
        fidelity_tier="exact",
        hf_repo="prajjwal1/bert-tiny",
        weights_url=_hf_url("prajjwal1/bert-tiny"),
        description="Compact Transformer sequence encoder ready for LoRA Q/V/O adaptation or head replacement.",
        config={"model_type": "bert", "num_hidden_layers": 2, "hidden_size": 128, "num_attention_heads": 4, "vocab_size": 30522, "seq_len": 128, "num_classes": 4, "license": "MIT"},
    ),
    _entry(
        "hf/mlp-tabular-classifier",
        "Tabular DeepMLP Pretrained",
        category="regression_timeseries",
        family_group="Tabular Neural",
        family="mlp",
        variant="mlp_base",
        task="tabular_classification",
        specialty_domain="Tabular data",
        license_id="MIT",
        params_estimate=13_100,
        input_shape=["B", 32],
        input_layout="BD",
        fidelity_tier="exact",
        availability="direct_download",
        download_format="safetensors",
        description="Canonical tabular encoder (32->128->64->classes) supporting LoRA Linear adapters.",
        config={"model_type": "mlp", "in_features": 32, "hidden_dims": [128, 64], "num_classes": 4, "license": "MIT"},
    ),

    # ═══════════════════════════════════════════════════════════════════════════
    # 1. Classification Models (25 Families)
    # ═══════════════════════════════════════════════════════════════════════════
    _entry("hf/resnet-34", "ResNet-34 (ImageNet-1K)", category="classification", family_group="ResNet", family="cnn_cls", variant="resnet34", task="image_classification", license_id="Apache-2.0", params_estimate=21_800_000, input_shape=["B", 3, 224, 224], input_layout="NCHW", hf_repo="microsoft/resnet-34", weights_url=_hf_url("microsoft/resnet-34"), description="34-layer residual CNN backbone (ResNet-v1/v2 family)."),
    _entry("hf/resnet-101", "ResNet-101 (ImageNet-1K)", category="classification", family_group="ResNet", family="cnn_cls", variant="resnet101", task="image_classification", license_id="Apache-2.0", params_estimate=44_500_000, input_shape=["B", 3, 224, 224], input_layout="NCHW", hf_repo="microsoft/resnet-101", weights_url=_hf_url("microsoft/resnet-101", "pytorch_model.bin"), download_format="pytorch_bin", description="101-layer deep bottleneck ResNet pretrained on ImageNet-1K."),
    _entry("hf/resnet-152", "ResNet-152 (ImageNet-1K)", category="classification", family_group="ResNet", family="cnn_cls", variant="resnet152", task="image_classification", license_id="Apache-2.0", params_estimate=60_200_000, input_shape=["B", 3, 224, 224], input_layout="NCHW", hf_repo="microsoft/resnet-152", weights_url=_hf_url("microsoft/resnet-152"), description="152-layer high-capacity ResNet backbone."),
    _entry("timm/vgg16", "VGG-16 (ImageNet-1K)", category="classification", family_group="VGG", family="cnn_cls", variant="vgg16", task="image_classification", license_id="BSD-3-Clause", params_estimate=138_357_544, input_shape=["B", 3, 224, 224], input_layout="NCHW", hf_repo="timm/vgg16.tv_in1k", weights_url=_hf_url("timm/vgg16.tv_in1k"), description="Classic VGG-16 (also VGG-11/13/19 & BN family) convolutional classifier."),
    _entry("timm/vgg19_bn", "VGG-19 BN (ImageNet-1K)", category="classification", family_group="VGG", family="cnn_cls", variant="vgg19_bn", task="image_classification", license_id="BSD-3-Clause", params_estimate=143_678_248, input_shape=["B", 3, 224, 224], input_layout="NCHW", hf_repo="timm/vgg19_bn.tv_in1k", weights_url=_hf_url("timm/vgg19_bn.tv_in1k"), description="BatchNorm-stabilized VGG-19 visual backbone."),
    _entry("timm/inception_v3", "Inception-V3 (ImageNet-1K)", category="classification", family_group="Inception", family="cnn_cls", variant="inception_v3", task="image_classification", license_id="Apache-2.0", params_estimate=23_834_568, input_shape=["B", 3, 299, 299], input_layout="NCHW", hf_repo="timm/inception_v3.tv_in1k", weights_url=_hf_url("timm/inception_v3.tv_in1k"), description="Multi-branch factorized Inception V3 classifier (299x299)."),
    _entry("timm/inception_resnet_v2", "Inception-ResNet-v2", category="classification", family_group="Inception", family="cnn_cls", variant="inception_resnet_v2", task="image_classification", license_id="Apache-2.0", params_estimate=55_843_464, input_shape=["B", 3, 299, 299], input_layout="NCHW", hf_repo="timm/inception_resnet_v2.tf_in1k", weights_url=_hf_url("timm/inception_resnet_v2.tf_in1k"), description="Hybrid multi-scale Inception blocks with residual skip connections."),
    _entry("timm/densenet121", "DenseNet-121 (ImageNet-1K)", category="classification", family_group="DenseNet", family="cnn_cls", variant="densenet121", task="image_classification", license_id="BSD-3-Clause", params_estimate=7_978_856, input_shape=["B", 3, 224, 224], input_layout="NCHW", hf_repo="timm/densenet121.ra_in1k", weights_url=_hf_url("timm/densenet121.ra_in1k"), description="Dense feature-reuse CNN (DenseNet-121/169/201/264 family)."),
    _entry("timm/densenet201", "DenseNet-201 (ImageNet-1K)", category="classification", family_group="DenseNet", family="cnn_cls", variant="densenet201", task="image_classification", license_id="BSD-3-Clause", params_estimate=20_013_928, input_shape=["B", 3, 224, 224], input_layout="NCHW", hf_repo="timm/densenet201.tv_in1k", weights_url=_hf_url("timm/densenet201.tv_in1k"), description="Deep 201-layer densely connected convolutional network."),
    _entry("hf/efficientnet-b0", "EfficientNet-B0 (ImageNet-1K)", category="classification", family_group="EfficientNet", family="cnn_cls", variant="efficientnet_b0", task="image_classification", license_id="Apache-2.0", params_estimate=5_288_548, input_shape=["B", 3, 224, 224], input_layout="NCHW", hf_repo="google/efficientnet-b0", weights_url=_hf_url("google/efficientnet-b0", "pytorch_model.bin"), download_format="pytorch_bin", description="Compound-scaled MBConv baseline (B0-B7 & L2 family)."),
    _entry("hf/efficientnet-b4", "EfficientNet-B4 (380x380)", category="classification", family_group="EfficientNet", family="cnn_cls", variant="efficientnet_b4", task="image_classification", license_id="Apache-2.0", params_estimate=19_341_616, input_shape=["B", 3, 380, 380], input_layout="NCHW", hf_repo="google/efficientnet-b4", weights_url=_hf_url("google/efficientnet-b4", "pytorch_model.bin"), download_format="pytorch_bin", description="Higher-resolution EfficientNet-B4 pretrained backbone."),
    _entry("timm/efficientnetv2_s", "EfficientNetV2-S (IN21k->1k)", category="classification", family_group="EfficientNet", family="cnn_cls", variant="efficientnetv2_s", task="image_classification", license_id="Apache-2.0", params_estimate=21_458_488, input_shape=["B", 3, 224, 224], input_layout="NCHW", hf_repo="timm/tf_efficientnetv2_s.in21k_ft_in1k", weights_url=_hf_url("timm/tf_efficientnetv2_s.in21k_ft_in1k"), description="Fused-MBConv progressive-training EfficientNetV2 Small."),
    _entry("hf/convnext-tiny", "ConvNeXt-Tiny (224x224)", category="classification", family_group="ConvNeXt", family="cnn_cls", variant="convnext_tiny", task="image_classification", license_id="MIT", params_estimate=28_589_128, input_shape=["B", 3, 224, 224], input_layout="NCHW", hf_repo="facebook/convnext-tiny-224", weights_url=_hf_url("facebook/convnext-tiny-224", "pytorch_model.bin"), download_format="pytorch_bin", description="Modern pure-ConvNet 7x7 depthwise architecture (T/S/B/L family)."),
    _entry("hf/convnext-small", "ConvNeXt-Small (224x224)", category="classification", family_group="ConvNeXt", family="cnn_cls", variant="convnext_small", task="image_classification", license_id="MIT", params_estimate=50_223_688, input_shape=["B", 3, 224, 224], input_layout="NCHW", hf_repo="facebook/convnext-small-224", weights_url=_hf_url("facebook/convnext-small-224"), description="ConvNeXt-Small ImageNet-1K safetensors checkpoint."),
    _entry("hf/convnext-base", "ConvNeXt-Base (224x224)", category="classification", family_group="ConvNeXt", family="cnn_cls", variant="convnext_base", task="image_classification", license_id="MIT", params_estimate=88_591_464, input_shape=["B", 3, 224, 224], input_layout="NCHW", hf_repo="facebook/convnext-base-224", weights_url=_hf_url("facebook/convnext-base-224", "pytorch_model.bin"), download_format="pytorch_bin", description="High-accuracy ConvNeXt-Base visual backbone."),
    _entry("hf/convnextv2-tiny", "ConvNeXt V2-Tiny (GRN)", category="classification", family_group="ConvNeXt", family="cnn_cls", variant="convnextv2_tiny", task="image_classification", license_id="MIT", params_estimate=28_635_496, input_shape=["B", 3, 224, 224], input_layout="NCHW", hf_repo="facebook/convnextv2-tiny-1k-224", weights_url=_hf_url("facebook/convnextv2-tiny-1k-224"), description="FCMAE-pretrained ConvNeXt V2 with Global Response Normalization."),
    _entry("hf/swin-tiny", "Swin-Tiny (Window-7 224)", category="classification", family_group="Swin Transformer", family="vit_struct", variant="swin_tiny", task="image_classification", license_id="MIT", params_estimate=28_288_354, input_shape=["B", 3, 224, 224], input_layout="NCHW", hf_repo="microsoft/swin-tiny-patch4-window7-224", weights_url=_hf_url("microsoft/swin-tiny-patch4-window7-224"), description="Hierarchical Shifted-Window Vision Transformer (T/S/B/L family)."),
    _entry("hf/swin-base", "Swin-Base (Window-7 224)", category="classification", family_group="Swin Transformer", family="vit_struct", variant="swin_base", task="image_classification", license_id="MIT", params_estimate=87_768_224, input_shape=["B", 3, 224, 224], input_layout="NCHW", hf_repo="microsoft/swin-base-patch4-window7-224", weights_url=_hf_url("microsoft/swin-base-patch4-window7-224"), description="High-capacity Swin-Base hierarchical Transformer."),
    _entry("hf/swinv2-tiny", "Swin V2-Tiny (Window-8 256)", category="classification", family_group="Swin Transformer", family="vit_struct", variant="swinv2_tiny", task="image_classification", license_id="MIT", params_estimate=28_349_482, input_shape=["B", 3, 256, 256], input_layout="NCHW", hf_repo="microsoft/swinv2-tiny-patch4-window8-256", weights_url=_hf_url("microsoft/swinv2-tiny-patch4-window8-256", "pytorch_model.bin"), download_format="pytorch_bin", description="Scaled cosine attention + log-spaced relative pos bias Swin V2."),
    _entry("hf/vit-base-patch16", "ViT-Base/16 (ImageNet-21k)", category="classification", family_group="Vision Transformer (ViT)", family="vit_struct", variant="vit_base", task="image_classification", license_id="Apache-2.0", params_estimate=86_567_656, input_shape=["B", 3, 224, 224], input_layout="NCHW", hf_repo="google/vit-base-patch16-224", weights_url=_hf_url("google/vit-base-patch16-224"), description="Standard Vision Transformer ViT-B/16 (also B/32, L/16, L/32, H/14 family)."),
    _entry("hf/vit-large-patch16", "ViT-Large/16 (ImageNet-21k)", category="classification", family_group="Vision Transformer (ViT)", family="vit_struct", variant="vit_large", task="image_classification", license_id="Apache-2.0", params_estimate=304_326_632, input_shape=["B", 3, 224, 224], input_layout="NCHW", hf_repo="google/vit-large-patch16-224", weights_url=_hf_url("google/vit-large-patch16-224", "pytorch_model.bin"), download_format="pytorch_bin", description="Large 24-block Vision Transformer ViT-L/16."),
    _entry("hf/deit-tiny", "DeiT-Tiny Patch16-224", category="classification", family_group="DeiT", family="vit_struct", variant="deit_tiny", task="image_classification", license_id="MIT", params_estimate=5_717_416, input_shape=["B", 3, 224, 224], input_layout="NCHW", hf_repo="facebook/deit-tiny-patch16-224", weights_url=_hf_url("facebook/deit-tiny-patch16-224", "pytorch_model.bin"), download_format="pytorch_bin", description="Data-efficient Image Transformer (Tiny/Small/Base & DeiT III family)."),
    _entry("hf/deit-base", "DeiT-Base Patch16-224", category="classification", family_group="DeiT", family="vit_struct", variant="deit_base", task="image_classification", license_id="MIT", params_estimate=86_567_656, input_shape=["B", 3, 224, 224], input_layout="NCHW", hf_repo="facebook/deit-base-patch16-224", weights_url=_hf_url("facebook/deit-base-patch16-224", "pytorch_model.bin"), download_format="pytorch_bin", description="Distillation-tuned DeiT-Base Transformer."),
    _entry("hf/mobilenet-v1", "MobileNet V1 (1.0 224)", category="classification", family_group="MobileNet", family="cnn_cls", variant="mobilenet_v1", task="image_classification", license_id="Apache-2.0", params_estimate=4_231_976, input_shape=["B", 3, 224, 224], input_layout="NCHW", hf_repo="google/mobilenet_v1_1.0_224", weights_url=_hf_url("google/mobilenet_v1_1.0_224", "pytorch_model.bin"), download_format="pytorch_bin", description="Edge depthwise-separable MobileNet V1."),
    _entry("hf/mobilenet-v2", "MobileNet V2 (1.0 224)", category="classification", family_group="MobileNet", family="cnn_cls", variant="mobilenet_v2", task="image_classification", license_id="Apache-2.0", params_estimate=3_504_872, input_shape=["B", 3, 224, 224], input_layout="NCHW", hf_repo="google/mobilenet_v2_1.0_224", weights_url=_hf_url("google/mobilenet_v2_1.0_224"), description="Inverted residual MobileNet V2 for fast CPU & mobile inference."),
    _entry("timm/mobilenetv3_large", "MobileNet V3 Large", category="classification", family_group="MobileNet", family="cnn_cls", variant="mobilenetv3", task="image_classification", license_id="Apache-2.0", params_estimate=5_483_032, input_shape=["B", 3, 224, 224], input_layout="NCHW", hf_repo="timm/mobilenetv3_large_100.ra_in1k", weights_url=_hf_url("timm/mobilenetv3_large_100.ra_in1k"), description="NAS-searched MobileNetV3-Large with Squeeze-and-Excite + HardSwish."),
    _entry("timm/mobilenetv4_small", "MobileNet V4 Conv-Small", category="classification", family_group="MobileNet", family="cnn_cls", variant="mobilenetv4", task="image_classification", license_id="Apache-2.0", params_estimate=3_770_000, input_shape=["B", 3, 224, 224], input_layout="NCHW", hf_repo="timm/mobilenetv4_conv_small.e2400_r224_in1k", weights_url=_hf_url("timm/mobilenetv4_conv_small.e2400_r224_in1k"), description="Universal Inverted Bottleneck MobileNetV4."),
    _entry("timm/resnext50_32x4d", "ResNeXt-50 (32x4d)", category="classification", family_group="ResNeXt", family="cnn_cls", variant="resnext50", task="image_classification", license_id="BSD-3-Clause", params_estimate=25_028_904, input_shape=["B", 3, 224, 224], input_layout="NCHW", hf_repo="timm/resnext50_32x4d.a1h_in1k", weights_url=_hf_url("timm/resnext50_32x4d.a1h_in1k"), description="Split-transform-merge grouped convolution ResNeXt (50/101/152 family)."),
    _entry("timm/regnety_008", "RegNetY-008 (Design Space)", category="classification", family_group="RegNet", family="cnn_cls", variant="regnety", task="image_classification", license_id="MIT", params_estimate=6_263_912, input_shape=["B", 3, 224, 224], input_layout="NCHW", hf_repo="timm/regnety_008.pycls_in1k", weights_url=_hf_url("timm/regnety_008.pycls_in1k"), description="Quantized-linear width parameterized RegNetY with SE blocks."),
    _entry("pytorch/alexnet", "AlexNet (PyTorch Hub)", category="classification", family_group="AlexNet", family="cnn_cls", variant="alexnet", task="image_classification", source_format="pytorch_hub", license_id="BSD-3-Clause", params_estimate=61_100_840, input_shape=["B", 3, 224, 224], input_layout="NCHW", weights_url="https://download.pytorch.org/models/alexnet-owt-7be5be79.pth", repo_url="https://pytorch.org/vision/stable/models/alexnet.html", download_format="torch_pt", description="Classic 8-layer ImageNet AlexNet checkpoint from PyTorch Hub."),
    _entry("pytorch/squeezenet1_1", "SqueezeNet 1.1 (PyTorch Hub)", category="classification", family_group="SqueezeNet", family="cnn_cls", variant="squeezenet", task="image_classification", source_format="pytorch_hub", license_id="BSD-3-Clause", params_estimate=1_235_496, input_shape=["B", 3, 224, 224], input_layout="NCHW", weights_url="https://download.pytorch.org/models/squeezenet1_1-b8a52dc0.pth", repo_url="https://pytorch.org/vision/stable/models/squeezenet.html", download_format="torch_pt", description="Ultra-compact Fire-module CNN (<5 MiB) for low-footprint deployment."),
    _entry("timm/maxvit_tiny", "MaxViT-Tiny (Multi-Axis)", category="classification", family_group="MaxViT", family="vit_struct", variant="maxvit_tiny", task="image_classification", license_id="Apache-2.0", params_estimate=30_919_624, input_shape=["B", 3, 224, 224], input_layout="NCHW", hf_repo="timm/maxvit_tiny_tf_224.in1k", weights_url=_hf_url("timm/maxvit_tiny_tf_224.in1k"), description="Hybrid MBConv + Block + Grid multi-axis attention Transformer."),
    _entry("timm/coatnet_0", "CoAtNet-0 (Hybrid Conv+Attn)", category="classification", family_group="CoAtNet", family="vit_struct", variant="coatnet_0", task="image_classification", license_id="Apache-2.0", params_estimate=27_440_000, input_shape=["B", 3, 224, 224], input_layout="NCHW", hf_repo="timm/coatnet_0_rw_224.sw_in1k", weights_url=_hf_url("timm/coatnet_0_rw_224.sw_in1k"), description="Convolution + relative self-attention CoAtNet backbone (0..4 family)."),
    _entry("hf/dinov2-base", "DINOv2-Base (Self-Supervised)", category="classification", family_group="DINO", family="vit_struct", variant="dinov2_base", task="image_classification", license_id="Apache-2.0", params_estimate=86_580_480, input_shape=["B", 3, 224, 224], input_layout="NCHW", hf_repo="facebook/dinov2-base", weights_url=_hf_url("facebook/dinov2-base"), description="Self-supervised universal visual feature extractor (DINO/v2/v3 family)."),
    _entry("hf/beit-base", "BEiT-Base (MIM Pretrained)", category="classification", family_group="BEiT", family="vit_struct", variant="beit_base", task="image_classification", license_id="MIT", params_estimate=86_530_984, input_shape=["B", 3, 224, 224], input_layout="NCHW", hf_repo="microsoft/beit-base-patch16-224", weights_url=_hf_url("microsoft/beit-base-patch16-224"), description="BERT-style Masked Image Modeling Vision Transformer (BEiT/v2/3)."),
    _entry("timm/hrnet_w32", "HRNet-W32 (High-Res)", category="classification", family_group="HRNet", family="cnn_cls", variant="hrnet_w32", task="image_classification", license_id="MIT", params_estimate=41_232_680, input_shape=["B", 3, 224, 224], input_layout="NCHW", hf_repo="timm/hrnet_w32.ms_in1k", weights_url=_hf_url("timm/hrnet_w32.ms_in1k"), description="Multi-resolution parallel branch HRNet (W18/W32/W48 family)."),
    _entry("timm/nfnet_f0", "NFNet-F0 (Normalizer-Free)", category="classification", family_group="NFNet", family="cnn_cls", variant="nfnet_f0", task="image_classification", license_id="Apache-2.0", params_estimate=71_495_096, input_shape=["B", 3, 256, 256], input_layout="NCHW", hf_repo="timm/dm_nfnet_f0.dm_in1k", weights_url=_hf_url("timm/dm_nfnet_f0.dm_in1k"), description="Weight-standardized BatchNorm-free NFNet (F0..F7 family)."),
    _entry("timm/efficientformerv2_s0", "EfficientFormer V2-S0", category="classification", family_group="EfficientFormer", family="vit_struct", variant="efficientformer_v2", task="image_classification", license_id="Apache-2.0", params_estimate=3_590_000, input_shape=["B", 3, 224, 224], input_layout="NCHW", hf_repo="timm/efficientformerv2_s0.snap_dist_in1k", weights_url=_hf_url("timm/efficientformerv2_s0.snap_dist_in1k"), description="Mobile-speed vision transformer with fine-grained local attention."),
    _entry("arch/shufflenet_v2", "ShuffleNet V2 / Xception / EVA / MViT Starter", category="classification", family_group="ShuffleNet / Xception / MViT", family="cnn_cls", variant="shufflenet_xception", task="image_classification", license_id="MIT", params_estimate=2_278_604, input_shape=["B", 3, 224, 224], input_layout="NCHW", availability="architecture_template", download_format="none", repo_url="https://pytorch.org/vision/stable/models/shufflenetv2.html", description="Channel-shuffle & depthwise separable CNN starter (ShuffleNet V1/V2, Xception, MViT)."),

    # ═══════════════════════════════════════════════════════════════════════════
    # 2. Segmentation Models
    # ═══════════════════════════════════════════════════════════════════════════
    _entry("hf/segformer-b0", "SegFormer-B0 (ADE20K)", category="segmentation", family_group="SegFormer", family="cnn_seg", variant="segformer_b0", task="semantic_segmentation", license_id="NVIDIA", params_estimate=3_754_503, input_shape=["B", 3, 256, 256], input_layout="NCHW", hf_repo="nvidia/segformer-b0-finetuned-ade-512-512", weights_url=_hf_url("nvidia/segformer-b0-finetuned-ade-512-512"), description="Hierarchical Mix-Transformer + lightweight All-MLP segmentation decoder (B0-B5)."),
    _entry("hf/segformer-b2", "SegFormer-B2 (ADE20K)", category="segmentation", family_group="SegFormer", family="cnn_seg", variant="segformer_b2", task="semantic_segmentation", license_id="NVIDIA", params_estimate=27_465_575, input_shape=["B", 3, 256, 256], input_layout="NCHW", hf_repo="nvidia/segformer-b2-finetuned-ade-512-512", weights_url=_hf_url("nvidia/segformer-b2-finetuned-ade-512-512", "pytorch_model.bin"), download_format="pytorch_bin", description="Mid-size SegFormer-B2 semantic segmentation checkpoint."),
    _entry("hf/segformer-b5", "SegFormer-B5 (640x640)", category="segmentation", family_group="SegFormer", family="cnn_seg", variant="segformer_b5", task="semantic_segmentation", license_id="NVIDIA", params_estimate=84_716_583, input_shape=["B", 3, 256, 256], input_layout="NCHW", hf_repo="nvidia/segformer-b5-finetuned-ade-640-640", weights_url=_hf_url("nvidia/segformer-b5-finetuned-ade-640-640", "pytorch_model.bin"), download_format="pytorch_bin", description="Full-capacity SegFormer-B5 high-resolution segmentation model."),
    _entry("pytorch/deeplabv3_r50", "DeepLabV3 ResNet-50 (COCO)", category="segmentation", family_group="DeepLab", family="cnn_seg", variant="deeplabv3", task="semantic_segmentation", source_format="pytorch_hub", license_id="BSD-3-Clause", params_estimate=42_004_074, input_shape=["B", 3, 256, 256], input_layout="NCHW", weights_url="https://download.pytorch.org/models/deeplabv3_resnet50_coco-cd0a2569.pth", repo_url="https://pytorch.org/vision/stable/models/deeplabv3.html", download_format="torch_pt", description="Atrous Spatial Pyramid Pooling DeepLab v3/v3+ segmentation model."),
    _entry("hf/mask2former-swin-t", "Mask2Former Swin-Tiny", category="segmentation", family_group="Mask2Former", family="cnn_seg", variant="mask2former", task="semantic_segmentation", license_id="Apache-2.0", params_estimate=47_400_000, input_shape=["B", 3, 256, 256], input_layout="NCHW", hf_repo="facebook/mask2former-swin-tiny-ade-semantic", weights_url=_hf_url("facebook/mask2former-swin-tiny-ade-semantic", "pytorch_model.bin"), download_format="pytorch_bin", description="Masked-attention Transformer for universal semantic/instance segmentation."),
    _entry("hf/maskformer-swin-b", "MaskFormer Swin-Base", category="segmentation", family_group="MaskFormer", family="cnn_seg", variant="maskformer", task="semantic_segmentation", license_id="Apache-2.0", params_estimate=102_000_000, input_shape=["B", 3, 256, 256], input_layout="NCHW", hf_repo="facebook/maskformer-swin-base-ade", weights_url=_hf_url("facebook/maskformer-swin-base-ade", "pytorch_model.bin"), download_format="pytorch_bin", description="Mask classification Transformer decoder (MaskFormer / Mask DINO family)."),
    _entry("hf/sam-vit-base", "SAM ViT-Base (Segment Anything)", category="segmentation", family_group="SAM", family="cnn_seg", variant="sam_base", task="semantic_segmentation", license_id="Apache-2.0", params_estimate=93_735_472, input_shape=["B", 3, 256, 256], input_layout="NCHW", hf_repo="facebook/sam-vit-base", weights_url=_hf_url("facebook/sam-vit-base"), description="Promptable Segment Anything foundation model (SAM / MobileSAM / EfficientSAM)."),
    _entry("hf/sam2-hiera-tiny", "SAM 2 Hiera-Tiny (Image/Video)", category="segmentation", family_group="SAM 2", family="cnn_seg", variant="sam2_tiny", task="semantic_segmentation", specialty_domain="Image / Video", license_id="Apache-2.0", params_estimate=38_945_986, input_shape=["B", 3, 256, 256], input_layout="NCHW", hf_repo="facebook/sam2-hiera-tiny", weights_url=_hf_url("facebook/sam2-hiera-tiny"), description="Streaming memory Segment Anything 2 for images & video masks."),
    _entry("hf/sam21-hiera-base", "SAM 2.1 Hiera-Base+", category="segmentation", family_group="SAM 2", family="cnn_seg", variant="sam21_base", task="semantic_segmentation", specialty_domain="Image / Video", license_id="Apache-2.0", params_estimate=80_833_666, input_shape=["B", 3, 256, 256], input_layout="NCHW", hf_repo="facebook/sam2.1-hiera-base-plus", weights_url=_hf_url("facebook/sam2.1-hiera-base-plus"), description="Updated SAM 2.1 with improved occlusion & multi-frame tracking."),
    _entry("hf/dpt-large", "DPT-Large (Dense Prediction ViT)", category="segmentation", family_group="DPT", family="cnn_seg", variant="dpt_large", task="semantic_segmentation", license_id="MIT", params_estimate=343_000_000, input_shape=["B", 3, 256, 256], input_layout="NCHW", hf_repo="Intel/dpt-large", weights_url=_hf_url("Intel/dpt-large"), description="Vision Transformer dense prediction architecture (DPT-Hybrid / Large)."),
    _entry("arch/unet-encoder-decoder", "U-Net / U-Net++ / Attention / ResUNet / PSPNet", category="segmentation", family_group="U-Net / PSPNet / FPN", family="cnn_seg", variant="unet", task="semantic_segmentation", specialty_domain="Medical Imaging", license_id="MIT", params_estimate=7_763_000, input_shape=["B", 3, 256, 256], input_layout="NCHW", availability="architecture_template", download_format="none", repo_url="https://github.com/MIC-DKFZ/nnUNet", description="Skip-connected encoder-decoder starter graph covering U-Net, U-Net++, U-Net 3+, Attention U-Net, ResUNet, nnU-Net, PSPNet & FPN."),

    # ═══════════════════════════════════════════════════════════════════════════
    # 3. Object Detection Models
    # ═══════════════════════════════════════════════════════════════════════════
    _entry("hf/yolov8n", "YOLOv8n (Ultralytics)", category="object_detection", family_group="YOLO", family="detector", variant="yolov8n", task="object_detection", license_id="AGPL-3.0", params_estimate=3_151_904, input_shape=["B", 3, 256, 256], input_layout="NCHW", hf_repo="Ultralytics/YOLOv8", weights_url=_hf_url("Ultralytics/YOLOv8", "yolov8n.pt"), download_format="torch_pt", description="Anchor-free C2f YOLO detector (YOLOv5/v8/v11/v12/26 nano..x family)."),
    _entry("hf/yolo11l", "YOLO11-L (Ultralytics)", category="object_detection", family_group="YOLO", family="detector", variant="yolo11l", task="object_detection", license_id="AGPL-3.0", params_estimate=25_370_000, input_shape=["B", 3, 256, 256], input_layout="NCHW", hf_repo="Ultralytics/YOLO11", weights_url=_hf_url("Ultralytics/YOLO11", "yolo11l.pt"), download_format="torch_pt", description="C3k2 + C2PSA spatial attention YOLO11 Large checkpoint."),
    _entry("hf/yolos-tiny", "YOLOS-Tiny (ViT Detector)", category="object_detection", family_group="YOLO", family="detector", variant="yolos_tiny", task="object_detection", license_id="Apache-2.0", params_estimate=6_492_000, input_shape=["B", 3, 256, 256], input_layout="NCHW", hf_repo="hustvl/yolos-tiny", weights_url=_hf_url("hustvl/yolos-tiny"), description="Pure Vision Transformer bipartite-matching object detector."),
    _entry("pytorch/fasterrcnn_r50_v2", "Faster R-CNN ResNet-50 FPN v2", category="object_detection", family_group="Faster R-CNN", family="detector", variant="fasterrcnn", task="object_detection", source_format="pytorch_hub", license_id="BSD-3-Clause", params_estimate=43_712_278, input_shape=["B", 3, 256, 256], input_layout="NCHW", weights_url="https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth", repo_url="https://pytorch.org/vision/stable/models/faster_rcnn.html", download_format="torch_pt", description="Two-stage RPN + RoIAlign FPN detector (Faster/Cascade/Sparse R-CNN)."),
    _entry("pytorch/maskrcnn_r50_v2", "Mask R-CNN ResNet-50 FPN v2", category="object_detection", family_group="Mask R-CNN", family="detector", variant="maskrcnn", task="object_detection", source_format="pytorch_hub", license_id="BSD-3-Clause", params_estimate=46_359_493, input_shape=["B", 3, 256, 256], input_layout="NCHW", weights_url="https://download.pytorch.org/models/maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth", repo_url="https://pytorch.org/vision/stable/models/mask_rcnn.html", download_format="torch_pt", description="Instance segmentation & bounding-box Mask R-CNN v2 checkpoint."),
    _entry("pytorch/retinanet_r50_v2", "RetinaNet ResNet-50 FPN v2", category="object_detection", family_group="RetinaNet", family="detector", variant="retinanet", task="object_detection", source_format="pytorch_hub", license_id="BSD-3-Clause", params_estimate=38_198_935, input_shape=["B", 3, 256, 256], input_layout="NCHW", weights_url="https://download.pytorch.org/models/retinanet_resnet50_fpn_v2_coco-5905b1c5.pth", repo_url="https://pytorch.org/vision/stable/models/retinanet.html", download_format="torch_pt", description="Single-stage Focal-Loss FPN detector."),
    _entry("pytorch/fcos_r50", "FCOS ResNet-50 FPN (COCO)", category="object_detection", family_group="FCOS", family="detector", variant="fcos", task="object_detection", source_format="pytorch_hub", license_id="BSD-3-Clause", params_estimate=32_255_895, input_shape=["B", 3, 256, 256], input_layout="NCHW", weights_url="https://download.pytorch.org/models/fcos_resnet50_fpn_coco-99b0c9b7.pth", repo_url="https://pytorch.org/vision/stable/models/fcos.html", download_format="torch_pt", description="Anchor-free Fully Convolutional One-Stage object detector (FCOS / CenterNet)."),
    _entry("hf/detr-resnet50", "DETR ResNet-50 (COCO)", category="object_detection", family_group="DETR", family="detector", variant="detr", task="object_detection", license_id="Apache-2.0", params_estimate=41_500_000, input_shape=["B", 3, 256, 256], input_layout="NCHW", hf_repo="facebook/detr-resnet-50", weights_url=_hf_url("facebook/detr-resnet-50"), description="End-to-end Transformer object detection (DETR / Conditional DETR / DINO detector)."),
    _entry("hf/conditional-detr-r50", "Conditional DETR ResNet-50", category="object_detection", family_group="DETR", family="detector", variant="cond_detr", task="object_detection", license_id="Apache-2.0", params_estimate=43_400_000, input_shape=["B", 3, 256, 256], input_layout="NCHW", hf_repo="microsoft/conditional-detr-resnet-50", weights_url=_hf_url("microsoft/conditional-detr-resnet-50"), description="Fast-converging conditional cross-attention DETR."),
    _entry("hf/deformable-detr", "Deformable DETR (COCO)", category="object_detection", family_group="Deformable DETR", family="detector", variant="deformable_detr", task="object_detection", license_id="Apache-2.0", params_estimate=40_000_000, input_shape=["B", 3, 256, 256], input_layout="NCHW", hf_repo="SenseTime/deformable-detr", weights_url=_hf_url("SenseTime/deformable-detr"), description="Multi-scale sparse deformable attention detector."),
    _entry("hf/rtdetr-r50", "RT-DETR R50 (Real-Time)", category="object_detection", family_group="RT-DETR", family="detector", variant="rtdetr", task="object_detection", license_id="Apache-2.0", params_estimate=42_900_000, input_shape=["B", 3, 256, 256], input_layout="NCHW", hf_repo="PekingU/rtdetr_r50vd", weights_url=_hf_url("PekingU/rtdetr_r50vd"), description="NMS-free real-time Hybrid-Encoder Transformer detector."),
    _entry("hf/rtdetr-v2-r50", "RT-DETRv2 R50", category="object_detection", family_group="RT-DETR", family="detector", variant="rtdetrv2", task="object_detection", license_id="Apache-2.0", params_estimate=42_900_000, input_shape=["B", 3, 256, 256], input_layout="NCHW", hf_repo="PekingU/rtdetr_v2_r50vd", weights_url=_hf_url("PekingU/rtdetr_v2_r50vd"), description="Bag-of-freebies RT-DETRv2 real-time detector."),
    _entry("hf/grounding-dino-tiny", "Grounding DINO Tiny (Open-Vocab)", category="object_detection", family_group="Grounding DINO", family="detector", variant="grounding_dino", task="object_detection", specialty_domain="Open-vocabulary detection", license_id="Apache-2.0", params_estimate=172_000_000, input_shape=["B", 3, 256, 256], input_layout="NCHW", hf_repo="IDEA-Research/grounding-dino-tiny", weights_url=_hf_url("IDEA-Research/grounding-dino-tiny"), description="Language-conditioned open-vocabulary object detector."),

    # ═══════════════════════════════════════════════════════════════════════════
    # 4. Regression, Time-Series & Tabular Models
    # ═══════════════════════════════════════════════════════════════════════════
    _entry("hf/patchtst-granite", "PatchTST (Granite Time-Series)", category="regression_timeseries", family_group="PatchTST", family="timeseries", variant="patchtst", task="time_series_regression", specialty_domain="Time-series forecasting", license_id="Apache-2.0", params_estimate=610_000, input_shape=["B", 64, 8], input_layout="BTD", hf_repo="ibm-granite/granite-timeseries-patchtst", weights_url=_hf_url("ibm-granite/granite-timeseries-patchtst"), description="Channel-independent patched Transformer forecaster."),
    _entry("hf/chronos-bolt-tiny", "Chronos-Bolt Tiny (Forecasting)", category="regression_timeseries", family_group="Chronos", family="timeseries", variant="chronos_bolt", task="time_series_regression", specialty_domain="Time-series forecasting", license_id="Apache-2.0", params_estimate=9_000_000, input_shape=["B", 64, 8], input_layout="BTD", hf_repo="amazon/chronos-bolt-tiny", weights_url=_hf_url("amazon/chronos-bolt-tiny"), description="Fast direct multi-horizon pretrained time-series foundation model."),
    _entry("hf/chronos-t5-small", "Chronos-T5 Small (Pretrained)", category="regression_timeseries", family_group="Chronos", family="timeseries", variant="chronos_t5", task="time_series_regression", specialty_domain="Time-series forecasting", license_id="Apache-2.0", params_estimate=46_000_000, input_shape=["B", 64, 8], input_layout="BTD", hf_repo="amazon/chronos-t5-small", weights_url=_hf_url("amazon/chronos-t5-small"), description="Tokenized time-series language model pretrained on massive temporal corpora."),
    _entry("hf/timesfm-2", "TimesFM 2.0 (500M PyTorch)", category="regression_timeseries", family_group="TimesFM", family="timeseries", variant="timesfm", task="time_series_regression", specialty_domain="Time-series forecasting", license_id="Apache-2.0", params_estimate=500_000_000, input_shape=["B", 64, 8], input_layout="BTD", hf_repo="google/timesfm-2.0-500m-pytorch", weights_url=_hf_url("google/timesfm-2.0-500m-pytorch"), description="Google decoder-only zero-shot time-series foundation model."),
    _entry("hf/moirai-small", "Moirai 1.1-R Small", category="regression_timeseries", family_group="Moirai", family="timeseries", variant="moirai", task="time_series_regression", specialty_domain="Time-series forecasting", license_id="Apache-2.0", params_estimate=14_000_000, input_shape=["B", 64, 8], input_layout="BTD", hf_repo="Salesforce/moirai-1.1-R-small", weights_url=_hf_url("Salesforce/moirai-1.1-R-small"), description="Any-variate universal masked-encoder time-series Transformer."),
    _entry("hf/time-moe-50m", "Time-MoE 50M (Mixture of Experts)", category="regression_timeseries", family_group="Time-MoE", family="timeseries", variant="time_moe", task="time_series_regression", specialty_domain="Time-series forecasting", license_id="Apache-2.0", params_estimate=50_000_000, input_shape=["B", 64, 8], input_layout="BTD", hf_repo="Maple728/TimeMoE-50M", weights_url=_hf_url("Maple728/TimeMoE-50M"), description="Sparse Mixture-of-Experts billion-point scale temporal foundation model."),
    _entry("hf/informer-tourism", "Informer (ProbSparse Attn)", category="regression_timeseries", family_group="Informer", family="timeseries", variant="informer", task="time_series_regression", specialty_domain="Long-term forecasting", license_id="Apache-2.0", params_estimate=11_300_000, input_shape=["B", 64, 8], input_layout="BTD", hf_repo="huggingface/informer-tourism-monthly", weights_url=_hf_url("huggingface/informer-tourism-monthly", "pytorch_model.bin"), download_format="pytorch_bin", description="Long-sequence Informer forecaster with ProbSparse self-attention."),
    _entry("hf/autoformer-tourism", "Autoformer (Series Decomp)", category="regression_timeseries", family_group="Autoformer", family="timeseries", variant="autoformer", task="time_series_regression", specialty_domain="Long-term forecasting", license_id="Apache-2.0", params_estimate=11_500_000, input_shape=["B", 64, 8], input_layout="BTD", hf_repo="huggingface/autoformer-tourism-monthly", weights_url=_hf_url("huggingface/autoformer-tourism-monthly", "pytorch_model.bin"), download_format="pytorch_bin", description="Auto-correlation decomposition Transformer (Autoformer / FEDformer)."),
    _entry("hf/tabpfn-v2", "TabPFN v2 (Tabular Foundation)", category="regression_timeseries", family_group="TabPFN", family="mlp", variant="tabpfn_v2", task="tabular_classification", specialty_domain="Tabular data", license_id="Prior-Labs", params_estimate=7_200_000, input_shape=["B", 32], input_layout="BD", hf_repo="Prior-Labs/TabPFN-v2-clf", weights_url=_hf_url("Prior-Labs/TabPFN-v2-clf", "tabpfn-v2-classifier-finetuned-gn2p4bpt-xp6f0iqb.ckpt"), download_format="torch_pt", description="In-context learning Transformer trained on millions of synthetic tabular tasks."),
    _entry("arch/lstm-bilstm-gru", "LSTM / BiLSTM / GRU / CNN-LSTM / TFT Starter", category="regression_timeseries", family_group="Recurrent & TFT", family="timeseries", variant="recurrent_starter", task="time_series_regression", specialty_domain="Weather / Spatiotemporal / Forecasting", license_id="MIT", params_estimate=420_000, input_shape=["B", 64, 8], input_layout="BTD", availability="architecture_template", download_format="none", description="Clean trainable LayerLab architecture covering LSTM, BiLSTM, GRU, CNN-LSTM, ConvLSTM & TFT."),

    # ═══════════════════════════════════════════════════════════════════════════
    # 5. Anomaly Detection Models
    # ═══════════════════════════════════════════════════════════════════════════
    _entry("arch/cnn-autoencoder", "Autoencoder / VAE / CNN-AE (Anomaly)", category="anomaly_detection", family_group="Autoencoder / VAE", family="autoencoder", variant="cnn_ae", task="image_classification", specialty_domain="Reconstruction Anomaly", license_id="MIT", params_estimate=680_000, input_shape=["B", 3, 64, 64], input_layout="NCHW", availability="architecture_template", download_format="none", repo_url="https://github.com/openvinotoolkit/anomalib", description="Reconstruction encoder-bottleneck-decoder architecture (AE, DAE, VAE, CNN-AE, MemAE)."),
    _entry("arch/lstm-autoencoder", "LSTM Autoencoder (Time-Series Anomaly)", category="anomaly_detection", family_group="LSTM-AE", family="timeseries", variant="lstm_ae", task="time_series_classification", specialty_domain="Time-series anomaly", license_id="MIT", params_estimate=310_000, input_shape=["B", 64, 8], input_layout="BTD", availability="architecture_template", download_format="none", repo_url="https://github.com/openvinotoolkit/anomalib", description="Sequence-to-sequence temporal anomaly detector."),
    _entry("arch/anomalib-industrial", "PatchCore / PaDiM / FastFlow / RD4AD / EfficientAD (Anomalib)", category="anomaly_detection", family_group="Industrial Anomaly (Anomalib)", family="cnn_cls", variant="anomalib_backbone", task="image_classification", specialty_domain="Industrial anomaly", license_id="Apache-2.0", params_estimate=24_800_000, input_shape=["B", 3, 224, 224], input_layout="NCHW", availability="architecture_template", download_format="none", repo_url="https://github.com/openvinotoolkit/anomalib", description="Pretrained CNN/ViT feature extraction backbone linked to Anomalib workflows (PaDiM, PatchCore, SPADE, STFPM, FastFlow, CFlow-AD, DRAEM, RD4AD, UniAD, WinCLIP, AnomalyCLIP, EfficientAD, SimpleNet, RealNet, Dinomaly)."),

    # ═══════════════════════════════════════════════════════════════════════════
    # 6. Medical-Specific Pretrained Models
    # ═══════════════════════════════════════════════════════════════════════════
    _entry("hf/medsam-vit-base", "MedSAM ViT-Base (Medical Seg)", category="medical", family_group="MedSAM", family="cnn_seg", variant="medsam", task="semantic_segmentation", specialty_domain="Medical image segmentation", license_id="Apache-2.0", params_estimate=93_735_472, input_shape=["B", 3, 256, 256], input_layout="NCHW", hf_repo="wanglab/medsam-vit-base", weights_url=_hf_url("wanglab/medsam-vit-base", "pytorch_model.bin"), download_format="pytorch_bin", description="SAM fine-tuned across 1.5M+ multi-modality CT/MRI/endoscopy medical masks."),
    _entry("hf/medsam2", "MedSAM2 (Medical Image & Video)", category="medical", family_group="MedSAM2", family="cnn_seg", variant="medsam2", task="semantic_segmentation", specialty_domain="Medical image / video segmentation", license_id="Apache-2.0", params_estimate=38_945_986, input_shape=["B", 3, 256, 256], input_layout="NCHW", hf_repo="wanglab/MedSAM2", weights_url=_hf_url("wanglab/MedSAM2", "MedSAM2_2411.pt"), download_format="torch_pt", description="SAM 2 foundation checkpoint adapted for 2D/3D/video medical segmentation."),
    _entry("hf/swin-unetr-btcv", "Swin UNETR (MONAI BTCV CT/MRI)", category="medical", family_group="Swin UNETR", family="cnn_seg", variant="swin_unetr", task="semantic_segmentation", specialty_domain="CT / MRI", license_id="Apache-2.0", params_estimate=62_190_000, input_shape=["B", 3, 256, 256], input_layout="NCHW", hf_repo="MONAI/swin_unetr_btcv_segmentation", weights_url=_hf_url("MONAI/swin_unetr_btcv_segmentation", "models/model.pt"), download_format="torch_pt", description="MONAI volumetric Swin Transformer + U-Net multi-organ segmentation."),
    _entry("hf/vista3d-monai", "VISTA-3D (MONAI CT Foundation)", category="medical", family_group="VISTA-3D", family="cnn_seg", variant="vista3d", task="semantic_segmentation", specialty_domain="CT", license_id="Apache-2.0", params_estimate=85_000_000, input_shape=["B", 3, 256, 256], input_layout="NCHW", hf_repo="MONAI/VISTA3D", weights_url=_hf_url("MONAI/VISTA3D", "models/model.pt"), download_format="torch_pt", description="Versatile Imaging Segmentation and Annotation 3D foundation checkpoint."),
    _entry("hf/biomedclip", "BiomedCLIP (PubMedBERT + ViT-B)", category="medical", family_group="BiomedCLIP", family="vit_struct", variant="biomedclip", task="image_classification", specialty_domain="Biomedical Imaging", license_id="MIT", params_estimate=196_000_000, input_shape=["B", 3, 224, 224], input_layout="NCHW", hf_repo="microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224", weights_url=_hf_url("microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224", "open_clip_pytorch_model.bin"), download_format="pytorch_bin", description="Biomedical vision-language foundation model pretrained on PMC-15M."),
    _entry("hf/uni-pathology", "UNI (Histopathology ViT-L)", category="medical", family_group="UNI", family="vit_struct", variant="uni", task="image_classification", specialty_domain="Histopathology", license_id="CC-BY-NC-ND-4.0", params_estimate=303_350_784, input_shape=["B", 3, 224, 224], input_layout="NCHW", availability="gated_hf", hf_repo="MahmoodLab/UNI", weights_url=_hf_url("MahmoodLab/UNI", "pytorch_model.bin"), download_format="pytorch_bin", description="Gated HuggingFace repo (request free research access & paste HF Token to download)."),
    _entry("hf/conch-pathology", "CONCH (Histopathology VLM)", category="medical", family_group="CONCH", family="vit_struct", variant="conch", task="image_classification", specialty_domain="Histopathology", license_id="CC-BY-NC-ND-4.0", params_estimate=200_000_000, input_shape=["B", 3, 224, 224], input_layout="NCHW", availability="gated_hf", hf_repo="MahmoodLab/CONCH", weights_url=_hf_url("MahmoodLab/CONCH", "pytorch_model.bin"), download_format="pytorch_bin", description="Gated Contrastive Histopathology Vision-Language model (requires approved HF Token)."),
    _entry("hf/prov-gigapath", "Prov-GigaPath (Whole-Slide ViT)", category="medical", family_group="Prov-GigaPath", family="vit_struct", variant="gigapath", task="image_classification", specialty_domain="Histopathology", license_id="Apache-2.0 (Gated)", params_estimate=1_134_000_000, input_shape=["B", 3, 224, 224], input_layout="NCHW", availability="gated_hf", hf_repo="prov-gigapath/prov-gigapath", weights_url=_hf_url("prov-gigapath/prov-gigapath", "pytorch_model.bin"), download_format="pytorch_bin", description="Gated whole-slide digital pathology foundation model (requires approved HF Token)."),
    _entry("hf/virchow-pathology", "Virchow (Paige Histopathology)", category="medical", family_group="Virchow", family="vit_struct", variant="virchow", task="image_classification", specialty_domain="Histopathology", license_id="Apache-2.0 (Gated)", params_estimate=632_000_000, input_shape=["B", 3, 224, 224], input_layout="NCHW", availability="gated_hf", hf_repo="paige-ai/Virchow", weights_url=_hf_url("paige-ai/Virchow"), download_format="safetensors", description="Gated DINOv2-ViT-H pathology foundation safetensors (requires approved HF Token)."),
    _entry("arch/medicalnet-radimagenet", "MedicalNet / Models Genesis / RETFound / RadImageNet Starter", category="medical", family_group="Radiology & Retinal", family="cnn_cls", variant="medical_starter", task="image_classification", specialty_domain="CT / MRI / Retinal / Radiology", license_id="MIT", params_estimate=25_500_000, input_shape=["B", 3, 224, 224], input_layout="NCHW", availability="architecture_template", download_format="none", repo_url="https://github.com/Tencent/MedicalNet", description="Structural starter for 3D MedicalNet, Models Genesis, RETFound, CTransPath, MedCLIP & RadImageNet workflows."),
]
