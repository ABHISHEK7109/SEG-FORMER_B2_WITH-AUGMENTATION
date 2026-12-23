import torch


DEPTHS = [3, 4, 6, 3]


def map_huggingface_mit_b2(pretrained, nvidia_state):
    """
    Convert Hugging Face SegFormer MiT-B2 encoder weights
    into the NVIDIA-style MiT-B2 backbone state dictionary.
    """

    mapped_weights = {}

    # 1. Patch embeddings
    for stage in range(4):
        hf = f"segformer.encoder.patch_embeddings.{stage}"
        nv = f"patch_embed{stage + 1}"

        mapped_weights[f"{nv}.proj.weight"] = pretrained[f"{hf}.proj.weight"]
        mapped_weights[f"{nv}.proj.bias"] = pretrained[f"{hf}.proj.bias"]
        mapped_weights[f"{nv}.norm.weight"] = pretrained[f"{hf}.layer_norm.weight"]
        mapped_weights[f"{nv}.norm.bias"] = pretrained[f"{hf}.layer_norm.bias"]

    # 2. Transformer blocks
    for stage, depth in enumerate(DEPTHS):
        for block in range(depth):

            hf = f"segformer.encoder.block.{stage}.{block}"
            nv = f"block{stage + 1}.{block}"

            mapped_weights[f"{nv}.norm1.weight"] = pretrained[f"{hf}.layer_norm_1.weight"]
            mapped_weights[f"{nv}.norm1.bias"] = pretrained[f"{hf}.layer_norm_1.bias"]

            mapped_weights[f"{nv}.norm2.weight"] = pretrained[f"{hf}.layer_norm_2.weight"]
            mapped_weights[f"{nv}.norm2.bias"] = pretrained[f"{hf}.layer_norm_2.bias"]

            mapped_weights[f"{nv}.attn.q.weight"] = pretrained[
                f"{hf}.attention.self.query.weight"
            ]
            mapped_weights[f"{nv}.attn.q.bias"] = pretrained[
                f"{hf}.attention.self.query.bias"
            ]

            mapped_weights[f"{nv}.attn.kv.weight"] = torch.cat([
                pretrained[f"{hf}.attention.self.key.weight"],
                pretrained[f"{hf}.attention.self.value.weight"]
            ], dim=0)

            mapped_weights[f"{nv}.attn.kv.bias"] = torch.cat([
                pretrained[f"{hf}.attention.self.key.bias"],
                pretrained[f"{hf}.attention.self.value.bias"]
            ], dim=0)

            mapped_weights[f"{nv}.attn.proj.weight"] = pretrained[
                f"{hf}.attention.output.dense.weight"
            ]
            mapped_weights[f"{nv}.attn.proj.bias"] = pretrained[
                f"{hf}.attention.output.dense.bias"
            ]

            if stage < 3:
                mapped_weights[f"{nv}.attn.sr.weight"] = pretrained[
                    f"{hf}.attention.self.sr.weight"
                ]
                mapped_weights[f"{nv}.attn.sr.bias"] = pretrained[
                    f"{hf}.attention.self.sr.bias"
                ]
                mapped_weights[f"{nv}.attn.norm.weight"] = pretrained[
                    f"{hf}.attention.self.layer_norm.weight"
                ]
                mapped_weights[f"{nv}.attn.norm.bias"] = pretrained[
                    f"{hf}.attention.self.layer_norm.bias"
                ]

            mapped_weights[f"{nv}.mlp.fc1.weight"] = pretrained[
                f"{hf}.mlp.dense1.weight"
            ]
            mapped_weights[f"{nv}.mlp.fc1.bias"] = pretrained[
                f"{hf}.mlp.dense1.bias"
            ]

            mapped_weights[f"{nv}.mlp.dwconv.dwconv.weight"] = pretrained[
                f"{hf}.mlp.dwconv.dwconv.weight"
            ]
            mapped_weights[f"{nv}.mlp.dwconv.dwconv.bias"] = pretrained[
                f"{hf}.mlp.dwconv.dwconv.bias"
            ]

            mapped_weights[f"{nv}.mlp.fc2.weight"] = pretrained[
                f"{hf}.mlp.dense2.weight"
            ]
            mapped_weights[f"{nv}.mlp.fc2.bias"] = pretrained[
                f"{hf}.mlp.dense2.bias"
            ]

    # 3. Final stage normalization
    for stage in range(4):
        hf = f"segformer.encoder.layer_norm.{stage}"
        nv = f"norm{stage + 1}"

        mapped_weights[f"{nv}.weight"] = pretrained[f"{hf}.weight"]
        mapped_weights[f"{nv}.bias"] = pretrained[f"{hf}.bias"]

    # 4. Verify keys and tensor shapes
    missing = set(nvidia_state) - set(mapped_weights)
    unexpected = set(mapped_weights) - set(nvidia_state)

    shape_mismatches = [
        key for key in mapped_weights.keys() & nvidia_state.keys()
        if mapped_weights[key].shape != nvidia_state[key].shape
    ]

    if missing or unexpected or shape_mismatches:
        raise RuntimeError(
            f"MiT-B2 mapping failed: missing={len(missing)}, "
            f"unexpected={len(unexpected)}, "
            f"shape_mismatches={len(shape_mismatches)}"
        )

    return mapped_weights


def load_pretrained_encoder(model, checkpoint_path):
    """Load converted pretrained weights into the SegFormer-B2 encoder."""

    pretrained = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    if "state_dict" in pretrained:
        pretrained = pretrained["state_dict"]

    nvidia_state = model.backbone.state_dict()

    mapped = map_huggingface_mit_b2(pretrained, nvidia_state)

    model.backbone.load_state_dict(mapped, strict=True)

    return len(mapped)
