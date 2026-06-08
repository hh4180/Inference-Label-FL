import torch
import torch.nn as nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from torch.nn.functional import softmax

class TransformerModel(nn.Module):
    def __init__(self, input_dim, d_model, nhead, dim_feedforward, 
                 num_layers, num_classes, max_seq_length, dropout=0.1):
        super().__init__()
        
        # 输入嵌入层（如果输入已经是嵌入表示可以不需要）
        self.embedding = nn.Linear(input_dim, d_model)
        
        # 位置编码
        self.positional_encoding = nn.Parameter(torch.zeros(1, max_seq_length, d_model))
        
        # Transformer编码器层
        encoder_layers = TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True  # 使用batch_first格式
        )
        self.transformer_encoder = TransformerEncoder(encoder_layers, num_layers=num_layers)
        
        # 分类层
        self.classifier = nn.Linear(d_model, num_classes)
        
        # 初始化参数
        self.init_weights()
        self.d_model = d_model

    def init_weights(self):
        initrange = 0.1
        self.embedding.weight.data.uniform_(-initrange, initrange)
        self.classifier.bias.data.zero_()
        self.classifier.weight.data.uniform_(-initrange, initrange)

    def forward(self, x):
        """
        输入形状: (batch_size, seq_len, input_dim)
        """
        # 嵌入层
        x = self.embedding(x)  # (batch_size, seq_len, d_model)
        
        # 添加位置编码
        x = x + self.positional_encoding[:, :x.size(1), :]
        
        # Transformer编码
        # 生成自注意力mask（假设没有padding）
        device = x.device
        mask = None  # 可以替换为实际padding mask
        src_key_padding_mask = None
        
        # 通过Transformer编码器
        transformer_out = self.transformer_encoder(
            x, 
            mask=mask,
            src_key_padding_mask=src_key_padding_mask
        )  # (batch_size, seq_len, d_model)
        
        # 取序列第一个位置的输出作为分类依据（类似[CLS]）
        # 也可以使用平均池化或其他聚合方式
        cls_output = transformer_out[:, 0, :]
        
        # 分类
        output = self.classifier(cls_output)
        return softmax(output, dim=1)

# 使用示例
if __name__ == "__main__":
    # 参数配置
    input_dim = 128      # 输入特征维度
    d_model = 256        # Transformer特征维度
    nhead = 8            # 注意力头数
    dim_feedforward = 512 # 前馈网络维度
    num_layers = 4       # Transformer层数
    num_classes = 10     # 分类类别数
    max_seq_length = 100 # 最大序列长度
    batch_size = 32
    
    # 初始化模型
    model = TransformerModel(
        input_dim=input_dim,
        d_model=d_model,
        nhead=nhead,
        dim_feedforward=dim_feedforward,
        num_layers=num_layers,
        num_classes=num_classes,
        max_seq_length=max_seq_length
    )
    
    # 测试输入
    test_input = torch.randn(batch_size, max_seq_length, input_dim)
    output = model(test_input)
    print(f"Output shape: {output.shape}")  # 应该为 (32, 10)