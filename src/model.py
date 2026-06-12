import segmentation_models_pytorch as smp


def build_model(encoder='efficientnet-b0',
                encoder_weights='imagenet',
                in_channels=3,
                classes=1):
    """
    Build EfficientNet-B0 + UNet segmentation model.
    Returns raw logits (no activation).
    """
    model = smp.Unet(
        encoder_name    = encoder,
        encoder_weights = encoder_weights,
        in_channels     = in_channels,
        classes         = classes,
        activation      = None,
    )
    return model