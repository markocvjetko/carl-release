
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

class ConvBlock(nn.Module):
    """Reusable convolutional block"""
    def __init__(self, in_channels: int, out_channels: int, weight_init: str = "identity"):
        super().__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, padding_mode="circular")
        self.relu1 = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, padding_mode="circular")
        self.relu2 = nn.ReLU(inplace=True)

    def forward(self, x, conditioning=None):
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.conv2(x)
        x = self.relu2(x)
        return x

class EncoderBlock(nn.Module):
    """Encoder block with optional pooling"""
    def __init__(self, in_channels: int, out_channels: int, pool: bool = True, weight_init: str = "identity"):
        super().__init__()
        self.conv_block = ConvBlock(in_channels, out_channels, weight_init)
        self.pool = nn.MaxPool2d(2, 2) if pool else None
    
    def forward(self, x, conditioning=None):
        conv_out = self.conv_block(x, conditioning)
        pool_out = self.pool(conv_out) if self.pool else conv_out
        return conv_out, pool_out

class DecoderBlock(nn.Module):
    """Decoder block with skip connection"""
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int, weight_init: str = "identity"):
        super().__init__()
        self.conv_block = ConvBlock(in_channels + skip_channels, out_channels, weight_init=weight_init)
    
    def forward(self, x, skip_connection, target_size):
        x_up = F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)
        x_cat = torch.cat([x_up, skip_connection], dim=1)
        return self.conv_block(x_cat)

class Unet(nn.Module):
    def __init__(
        self, 
        input_channels=1, 
        output_channels=1,          
        encoder_channels=[8, 16, 32], 
        bottleneck_channels=64, 
        dtype=torch.float32,
    ):
        super().__init__()
        
        self.encoder_channels = [input_channels, *encoder_channels]
        self.bottleneck_channels = bottleneck_channels
        
        # Build encoder blocks
        self.encoders = nn.ModuleList([
            EncoderBlock(self.encoder_channels[i], self.encoder_channels[i+1], pool=True)
            for i in range(len(self.encoder_channels) - 1)
        ])
        
        # Bottleneck
        self.bottleneck = ConvBlock(self.encoder_channels[-1], self.bottleneck_channels)

        self.decoders = nn.ModuleList()
        self.decoders.append(DecoderBlock(self.bottleneck_channels, self.encoder_channels[-1], self.encoder_channels[-1]))
        for i in range(len(self.encoder_channels) - 2, 0, -1):
            self.decoders.append(DecoderBlock(self.encoder_channels[i+1], self.encoder_channels[i], self.encoder_channels[i]))

        # Output layer - produces Q-values for each position
        self.output = nn.Conv2d(self.encoder_channels[1], output_channels, kernel_size=1)
        

    #@torch.compile
    def forward_encoder(self, state):
        skip_connections = []
        current = state
        for encoder in self.encoders:
            skip_out, pool_out = encoder(current)
            skip_connections.append(skip_out)
            current = pool_out
        return skip_connections, current

    #@torch.compile
    def forward_bottleneck(self, current):
        current = self.bottleneck(current)
        return current

    #@torch.compile
    def forward_decoder(self, current, skip_connections):
        for i, decoder in enumerate(self.decoders):
            skip_idx = len(skip_connections) - 1 - i
            skip_connection = skip_connections[skip_idx]
            target_size = skip_connection.shape[2:]
            current = decoder(current, skip_connection, target_size)
        return current

    #@torch.compile
    def forward_output(self, current):
        output = self.output(current)
        return output

    #@torch.compile
    def forward(self, state):
        skip_connections, current = self.forward_encoder(state)
        current = self.forward_bottleneck(current)
        current = self.forward_decoder(current, skip_connections)
        output = self.forward_output(current)
        return output

if __name__ == "__main__":
    
    encoder_channels = [8, 16, 32]
    bottleneck_channels = 64

    #test whole network
    model = Unet(
        input_channels=1, 
        output_channels=1,
        encoder_channels=encoder_channels,
        bottleneck_channels=bottleneck_channels,
    )

    #initialize weights with xavier
    for param in model.parameters():
        if param.dim() > 1:
            nn.init.xavier_uniform_(param)
        

    #print num params
    print(sum(p.numel() for p in model.parameters()))
    #print num trainable params
    print(sum(p.numel() for p in model.parameters() if p.requires_grad))
    #print num non-trainable params
    print(sum(p.numel() for p in model.parameters() if not p.requires_grad))
    
    #create input of square in the middle
    x = torch.zeros(1, 1, 50, 50)
    #random noise in the middle
    x[:, :, 20:30, 20:30] = torch.randn(1, 1, 10, 10)
    plt.imshow(x.squeeze().detach().numpy())
    plt.show()

    output = model(x)
    #init params with kaiming normal

    print(output.sum())
    plt.imshow(output.squeeze().detach().numpy())
    plt.show()