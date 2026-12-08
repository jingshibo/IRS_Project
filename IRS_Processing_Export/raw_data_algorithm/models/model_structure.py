import torch
import torch.nn as nn


KERNEL_SIZES = (5, 5, 5, 5)
FEATURE_CHANNELS = (32, 64, 128, 256)
INPUT_CHANNELS = 3
INPUT_LENGTH = 540
NUM_CLASSES = 3
DROPOUT = 0.1
LEAKY_RELU_SLOPE = 0.05
CLASSIFIER_HIDDEN = (512, 256)
STRIDES = (2, 2, 2, 2)
DILATIONS = (1, 1, 1, 1)
USE_POOL = (True, True, True, True)
POOL_TYPES = ("max", "max", "max", "max")
POOL_KERNEL_SIZES = (3, 3, 3, 3)
POOL_STRIDES = (2, 2, 2, 2)
POOL_PADDINGS = (0, 0, 0, 0)


def _validate_length(name: str, values, expected_length: int) -> None:
    if len(values) != expected_length:
        raise ValueError(f"{name} expects {expected_length} values, got {len(values)}")


def _same_padding(kernel_size: int, stride: int, dilation: int) -> int:
    return ((stride - 1) + dilation * (kernel_size - 1)) // 2


def _conv_block(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    stride: int,
    dilation: int,
    use_pool: bool,
    pool_type: str,
    pool_kernel_size: int,
    pool_stride: int,
    pool_padding: int,
    leaky_relu_slope: float,
) -> nn.Sequential:
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if dilation < 1:
        raise ValueError(f"dilation must be >= 1, got {dilation}")

    layers = [
        nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            dilation=dilation,
            padding=_same_padding(kernel_size, stride, dilation),
        ),
        nn.BatchNorm1d(out_channels),
        nn.LeakyReLU(negative_slope=leaky_relu_slope, inplace=True),
    ]
    if use_pool:
        if pool_type == "max":
            pool = nn.MaxPool1d(
                kernel_size=pool_kernel_size,
                stride=pool_stride,
                padding=pool_padding,
            )
        elif pool_type == "avg":
            pool = nn.AvgPool1d(
                kernel_size=pool_kernel_size,
                stride=pool_stride,
                padding=pool_padding,
            )
        else:
            raise ValueError(f"Unsupported pool_type={pool_type!r}. Use 'max' or 'avg'.")
        layers.append(pool)
    return nn.Sequential(*layers)


class CNNFeatureExtractor(nn.Module):
    """Four-block feature extractor used by the deployed classifier."""

    def __init__(
        self,
        in_channels: int,
        kernel_sizes=KERNEL_SIZES,
        strides=STRIDES,
        dilations=DILATIONS,
        use_pool=USE_POOL,
        pool_types=POOL_TYPES,
        pool_kernel_sizes=POOL_KERNEL_SIZES,
        pool_strides=POOL_STRIDES,
        pool_paddings=POOL_PADDINGS,
        leaky_relu_slope: float = LEAKY_RELU_SLOPE,
    ):
        super().__init__()
        for name, values in (
            ("kernel_sizes", kernel_sizes),
            ("strides", strides),
            ("dilations", dilations),
            ("use_pool", use_pool),
            ("pool_types", pool_types),
            ("pool_kernel_sizes", pool_kernel_sizes),
            ("pool_strides", pool_strides),
            ("pool_paddings", pool_paddings),
        ):
            _validate_length(name, values, expected_length=4)

        channel_pairs = zip(
            (in_channels, *FEATURE_CHANNELS[:-1]),
            FEATURE_CHANNELS,
        )
        self.features = nn.Sequential(
            *[
                _conv_block(
                    in_channels=block_in_channels,
                    out_channels=block_out_channels,
                    kernel_size=kernel_sizes[index],
                    stride=strides[index],
                    dilation=dilations[index],
                    use_pool=use_pool[index],
                    pool_type=pool_types[index],
                    pool_kernel_size=pool_kernel_sizes[index],
                    pool_stride=pool_strides[index],
                    pool_padding=pool_paddings[index],
                    leaky_relu_slope=leaky_relu_slope,
                )
                for index, (block_in_channels, block_out_channels) in enumerate(channel_pairs)
            ]
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.features(inputs)


class OneDCNNClassifier(nn.Module):
    """Fixed three-channel 1D CNN used by the raw-data algorithm."""

    def __init__(
        self,
        in_channels: int = INPUT_CHANNELS,
        num_classes: int = NUM_CLASSES,
        dropout: float = DROPOUT,
        kernel_sizes=KERNEL_SIZES,
        strides=STRIDES,
        dilations=DILATIONS,
        use_pool=USE_POOL,
        pool_types=POOL_TYPES,
        pool_kernel_sizes=POOL_KERNEL_SIZES,
        pool_strides=POOL_STRIDES,
        pool_paddings=POOL_PADDINGS,
        leaky_relu_slope: float = LEAKY_RELU_SLOPE,
    ):
        super().__init__()
        hidden_1, hidden_2 = CLASSIFIER_HIDDEN
        self.features = CNNFeatureExtractor(
            in_channels=in_channels,
            kernel_sizes=kernel_sizes,
            strides=strides,
            dilations=dilations,
            use_pool=use_pool,
            pool_types=pool_types,
            pool_kernel_sizes=pool_kernel_sizes,
            pool_strides=pool_strides,
            pool_paddings=pool_paddings,
            leaky_relu_slope=leaky_relu_slope,
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.LazyLinear(hidden_1),
            nn.BatchNorm1d(hidden_1),
            nn.LeakyReLU(negative_slope=leaky_relu_slope, inplace=True),
            nn.Dropout(p=dropout),
            nn.LazyLinear(hidden_2),
            nn.BatchNorm1d(hidden_2),
            nn.LeakyReLU(negative_slope=leaky_relu_slope, inplace=True),
            nn.Dropout(p=dropout),
            nn.LazyLinear(num_classes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(inputs))
