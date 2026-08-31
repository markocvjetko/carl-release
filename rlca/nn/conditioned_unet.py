import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt


class FiLMLayer(nn.Module):
    """Feature-wise Linear Modulation layer.
    
    Applies affine transformation: output = gamma * features + beta
    where gamma and beta are generated from conditioning parameters.

    If                                                      simple is True, the FiLM layer applies the same gamma and beta to all channels.
    
    """
    def __init__(
        self, 
        num_channels: int, 
        num_features: int, 
        conditioning_dim: int, 
        simple: bool = False, 
        weight_init: str = "identity"
    ):
        #weight_init: "identity", "normal", "uniform"
        super().__init__()

        self.conditioning_dim = conditioning_dim    
        self.num_features = num_features
        self.num_channels = num_channels if not simple else 1
        self.simple = simple
        
        # Linear layers to generate scaling (gamma) and shift (beta) parameters
        self.feature_generator = nn.Sequential(
            nn.Linear(conditioning_dim, num_features),
            nn.ReLU(inplace=True),
            nn.Linear(num_features, num_features*2),
            nn.ReLU(inplace=True),
        )
        self.gamma_generator = nn.Linear(num_features*2, self.num_channels)
        self.beta_generator = nn.Linear(num_features*2, self.num_channels)
        
        # Initialize gamma to 1 and beta to 0 for identity transformation initially
        if weight_init == "identity":
            # Initialize to near-identity but with small random variations to enable learning
            nn.init.normal_(self.gamma_generator.weight, mean=0.0, std=0.01)
            nn.init.constant_(self.gamma_generator.bias, 1.0)  # Start gamma near 1
            nn.init.normal_(self.beta_generator.weight, mean=0.0, std=0.01)
            nn.init.constant_(self.beta_generator.bias, 0.0)   # Start beta near 0
        elif weight_init == "normal":
            # Better initialization for FiLM parameters
            nn.init.xavier_normal_(self.gamma_generator.weight)
            nn.init.constant_(self.gamma_generator.bias, 1.0)  # Start gamma at 1
            nn.init.xavier_normal_(self.beta_generator.weight) 
            nn.init.constant_(self.beta_generator.bias, 0.0)   # Start beta at 0

    def forward(self, features: torch.Tensor, conditioning: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: Input features of shape (batch_size, num_channels, height, width)
            conditioning: Conditioning parameters of shape (batch_size, conditioning_dim)
        
        Returns:
            Modulated features of same shape as input features
        """
        batch_size = features.size(0)

        # Generate gamma and beta parameters from conditioning
        conditioning_features = self.feature_generator(conditioning)  # (batch_size, num_features*2)
        gamma = self.gamma_generator(conditioning_features)  # (batch_size, num_channels)
        beta = self.beta_generator(conditioning_features)    # (batch_size, num_channels)
        
        # Reshape for broadcasting: (batch_size, num_channels, 1, 1)
        gamma = gamma.view(batch_size, self.num_channels, 1, 1)
        beta = beta.view(batch_size, self.num_channels, 1, 1)
        
        # Apply feature-wise linear modulation
        out = gamma * features + beta

        return out



class ConvBlock(nn.Module):
    """Reusable convolutional block with FiLM conditioning: Double Conv2d like UNet but with FiLM"""
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int, 
        conditioning_dim: int = None, 
        film_simple: bool = False, 
        weight_init: str = "identity",
        film_dim: int = 64
    ):
        super().__init__()
        
        # First convolution
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, padding_mode="circular")
        self.use_film = conditioning_dim is not None
        if self.use_film:
            self.film1 = FiLMLayer(out_channels, film_dim, conditioning_dim, simple=film_simple, weight_init=weight_init)
        self.relu1 = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, padding_mode="circular")
        if self.use_film:
            self.film2 = FiLMLayer(out_channels, film_dim, conditioning_dim, simple=film_simple, weight_init=weight_init)
        self.relu2 = nn.ReLU(inplace=True)
    
    def forward(self, x, conditioning=None):
        x = self.conv1(x)
        if self.use_film:
            x = self.film1(x, conditioning)
        x = self.relu1(x)
        x = self.conv2(x)
        if self.use_film:
            x = self.film2(x, conditioning)
        x = self.relu2(x)
        return x

class EncoderBlock(nn.Module):
    """Encoder block with optional pooling and FiLM conditioning"""
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int, 
        pool: bool = True, 
        conditioning_dim: int = None, 
        film_simple: bool = False, 
        weight_init: str = "identity",
        film_dim: int = 64
    ):
        super().__init__()
        self.conv_block = ConvBlock(in_channels, out_channels, conditioning_dim, film_simple, weight_init, film_dim)
        self.pool = nn.MaxPool2d(2, 2) if pool else None
    
    def forward(self, x, conditioning=None):
        conv_out = self.conv_block(x, conditioning)
        pool_out = self.pool(conv_out) if self.pool else conv_out
        return conv_out, pool_out

class DecoderBlock(nn.Module):
    """Decoder block with skip connection (no FiLM conditioning)"""
    def __init__(
        self, 
        in_channels: int, 
        skip_channels: int, 
        out_channels: int, 
        conditioning_dim: int = None, 
        weight_init: str = "identity", 
        film_dim: int = 64
    ):
        super().__init__()
        self.conv_block = ConvBlock(in_channels + skip_channels, out_channels, conditioning_dim=conditioning_dim, weight_init=weight_init, film_dim=film_dim)
    
    def forward(self, x, skip_connection, target_size, conditioning=None):
        # Upsample to match skip connection size
        x_up = F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)
        # Concatenate with skip connection
        x_cat = torch.cat([x_up, skip_connection], dim=1)
        return self.conv_block(x_cat, conditioning)

# CONDITIONED U-NET: Fully convolutional network for spatial Q-values with FiLM conditioning
class ConditionedUnet(nn.Module):
    def __init__(
        self, 
        input_channels=1, 
        encoder_channels=[8, 16, 32], 
        bottleneck_channels=64, 
        output_channels=1,          
        conditioning_dim: int = None, 
        film_simple: bool = False, 
        weight_init: str = "identity", 
        film_dim: int = 64
        ):
        
        super().__init__()
        
        self.conditioning_dim = conditioning_dim
        self.use_conditioning = conditioning_dim is not None
        
        # Define architecture configuration
        self.encoder_channels = [input_channels, *encoder_channels]
        self.bottleneck_channels = bottleneck_channels
        
        # Build encoder blocks with optional conditioning
        self.encoders = nn.ModuleList([
            EncoderBlock(self.encoder_channels[i], self.encoder_channels[i+1], 
                        pool=True, conditioning_dim=conditioning_dim, film_simple=film_simple, weight_init=weight_init, film_dim=film_dim)
            for i in range(len(self.encoder_channels) - 1)
        ])
        
        # Bottleneck with optional conditioning
        self.bottleneck = ConvBlock(self.encoder_channels[-1], self.bottleneck_channels, conditioning_dim, film_simple, weight_init, film_dim)

        self.decoders = nn.ModuleList()
        self.decoders.append(DecoderBlock(self.bottleneck_channels, self.encoder_channels[-1], self.encoder_channels[-1], conditioning_dim=conditioning_dim, weight_init=weight_init, film_dim=film_dim))
        for i in range(len(self.encoder_channels) - 2, 0, -1):
            self.decoders.append(DecoderBlock(self.encoder_channels[i+1], self.encoder_channels[i], self.encoder_channels[i], conditioning_dim=conditioning_dim, weight_init=weight_init, film_dim=film_dim))
        #print first decoders film
        
        # Output layer - produces Q-values for each position
        self.output = nn.Conv2d(self.encoder_channels[1], output_channels, kernel_size=1)

    #@torch.compile
    def forward(self, x, **kwargs):
        """
        Args:
            x: Input tensor of shape (batch_size, input_channels, height, width)
            conditioning: Optional conditioning parameters of shape (batch_size, conditioning_dim)
        
        Returns:
            Q-values tensor of shape (batch_size, action_space_size)
        """
        state, conditioning = x["state"], x["context"]

        # Encoder path - store skip connections
        skip_connections = []
        current = state
        
        for encoder in self.encoders:
            skip_out, pool_out = encoder(current, conditioning)
            skip_connections.append(skip_out)
            current = pool_out
        
        # Bottleneck
        current = self.bottleneck(current, conditioning)
        
        # Decoder path with skip connections
        for i, decoder in enumerate(self.decoders):
            skip_idx = len(skip_connections) - 1 - i  # Reverse order
            skip_connection = skip_connections[skip_idx]
            target_size = skip_connection.shape[2:]
            current = decoder(current, skip_connection, target_size, conditioning)
        
        # Output Q-values for each position and flatten to (batch, -1)
        q_values = self.output(current)  # (batch, output_channels, height, width)
        return q_values



if __name__ == "__main__":
    model = ConditionedUnet(
        input_channels=1, 
        encoder_channels=[8, 16, 32], 
        bottleneck_channels=64, 
        output_channels=1,          
        conditioning_dim=None, 
        film_simple=False, 
        weight_init="identity", 
        film_dim=64
    )
    #print num params
    print(sum(p.numel() for p in model.parameters()))
    #print num trainable params
    print(sum(p.numel() for p in model.parameters() if p.requires_grad))
    #print num non-trainable params
    print(sum(p.numel() for p in model.parameters() if not p.requires_grad))
    
    #print num params of each film
    for name, param in model.named_parameters():
        if "film" in name:
            print(name, param.numel())

    #sum film params
    print(sum(p.numel() for n, p in model.named_parameters() if "film" in n))
    #sum total params
    print(sum(p.numel() for n, p in model.named_parameters()))

    #test film complex and simple
    film_complex = FiLMLayer(3, 10, 5, simple=False)
    film_simple = FiLMLayer(3, 10, 5, simple=True)
    x = torch.ones(1, 3, 10, 10)
    conditioning = torch.randn(1, 5)
    # print(film_complex(x, conditioning))
    # print(film_simple(x, conditioning))

    encoder_channels = [8, 16, 32, 64, 128]
    bottleneck_channels = 256

    #test whole network
    model = ConditionedUnet(
        input_channels=1, 
        encoder_channels=encoder_channels,
        bottleneck_channels=bottleneck_channels,
        output_channels=1,          
        conditioning_dim=None, 
        film_simple=False, 
        weight_init="identity", 
        film_dim=64
    )
    #create input of square in the middle
    x = torch.zeros(1, 1, 50, 50)
    #random noise in the middle
    x[:, :, 20:30, 20:30] = torch.randn(1, 1, 10, 10)
    plt.imshow(x.squeeze().detach().numpy(), vmin=0, vmax=1)
    plt.show()

    # plot in the same plot with multiple axis different conditioning values as heatmaps
    fig, axs = plt.subplots(3, 5)
    for i in range(3):  
        #noise types
        types = ["normal", "uniform", "log-normal"]
        for j in range(5):
            if types[i] == "normal":
                conditioning = torch.randn(1, 1)  # Fixed: proper shape (batch_size, conditioning_dim)
                print(conditioning)
            elif types[i] == "uniform":
                conditioning = torch.rand(1, 1)   # Fixed: proper shape
                print(conditioning)
            elif types[i] == "log-normal":
                conditioning = torch.exp(torch.randn(1, 1))  # Fixed: proper log-normal and shape
                print(conditioning)
            output = model({"state": x, "context": conditioning})
            #reshape
            output = output.view(50, 50)
            print(output.min(), output.max(), output.mean(), output.std())
            print(output.shape)
            im = axs[i, j].imshow(output.squeeze().detach().numpy())
    plt.tight_layout()
    plt.show()