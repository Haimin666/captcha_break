import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms.functional import to_tensor, to_pil_image

from captcha.image import ImageCaptcha
from tqdm import tqdm
import random
import numpy as np
from collections import OrderedDict
import string


class ArithmeticCaptchaDataset(Dataset):
    def __init__(self, characters, length, width, height, input_length):
        super(ArithmeticCaptchaDataset, self).__init__()
        self.characters = characters
        self.length = length
        self.width = width
        self.height = height
        self.input_length = input_length
        self.n_class = len(characters)
        self.generator = ImageCaptcha(width=width, height=height,
                                     fonts=None,  # 使用默认字体
                                     font_size=(32, 40))  # 调整字体大小匹配参考图片
        # 支持四则运算符：+ - × ÷
        self.operations = [
            ('+', lambda a, b: a + b),
            ('-', lambda a, b: a - b),
            ('×', lambda a, b: a * b),
            ('÷', lambda a, b: a // b if b != 0 else 0),  # 整数除法，避免除以零
        ]

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        # 生成随机算术表达式
        op_idx = random.randint(0, len(self.operations)-1)
        op, func = self.operations[op_idx]

        # 生成操作数
        if op == '-':
            a = random.randint(0, 99)
            b = random.randint(0, 99)  # 允许减法结果为负数
        else:
            a = random.randint(0, 99)
            b = random.randint(1, 99)  # 除法避免除以零

        result = func(a, b)

        # 创建表达式字符串，例如："12+34="、"56-78="、"9×10="、"100÷25="
        expr = f"{a}{op}{b}="

        # 目标是计算结果转为字符串
        if isinstance(result, float):
            # 浮点数结果保留两位小数
            target_str = f"{result:.2f}"
        else:
            target_str = str(result)

        # 生成验证码图片
        image = to_tensor(self.generator.generate_image(expr))

        # 将目标字符串转换为字符索引
        target = torch.tensor([self.characters.find(x) for x in target_str], dtype=torch.long)

        # CTC需要的输入长度和目标长度
        input_length = torch.full(size=(1, ), fill_value=self.input_length, dtype=torch.long)
        target_length = torch.full(size=(1, ), fill_value=len(target_str), dtype=torch.long)

        return image, target, input_length, target_length


class Model(nn.Module):
    def __init__(self, n_classes, input_shape=(3, 64, 128)):
        super(Model, self).__init__()
        self.input_shape = input_shape
        channels = [32, 64, 128, 256, 256]
        layers = [2, 2, 2, 2, 2]
        kernels = [3, 3, 3, 3, 3]
        pools = [2, 2, 2, 2, (2, 1)]
        modules = OrderedDict()

        def cba(name, in_channels, out_channels, kernel_size):
            modules[f'conv{name}'] = nn.Conv2d(in_channels, out_channels, kernel_size,
                                            padding=(1, 1) if kernel_size == 3 else 0)
            modules[f'bn{name}'] = nn.BatchNorm2d(out_channels)
            modules[f'relu{name}'] = nn.ReLU(inplace=True)

        last_channel = 3
        for block, (n_channel, n_layer, n_kernel, k_pool) in enumerate(zip(channels, layers, kernels, pools)):
            for layer in range(1, n_layer + 1):
                cba(f'{block+1}{layer}', last_channel, n_channel, n_kernel)
                last_channel = n_channel
            modules[f'pool{block + 1}'] = nn.MaxPool2d(k_pool)
        modules[f'dropout'] = nn.Dropout(0.25, inplace=True)

        self.cnn = nn.Sequential(modules)
        self.lstm = nn.LSTM(input_size=self.infer_features(), hidden_size=128, num_layers=2, bidirectional=True)
        self.fc = nn.Linear(in_features=256, out_features=n_classes)

    def infer_features(self):
        x = torch.zeros((1,)+self.input_shape)
        x = self.cnn(x)
        x = x.reshape(x.shape[0], -1, x.shape[-1])
        return x.shape[1]

    def forward(self, x):
        x = self.cnn(x)
        x = x.reshape(x.shape[0], -1, x.shape[-1])
        x = x.permute(2, 0, 1)
        x, _ = self.lstm(x)
        x = self.fc(x)
        return x


def decode(sequence, characters):
    """解码CTC输出序列为字符串"""
    a = ''.join([characters[x] for x in sequence])
    s = ''.join([x for j, x in enumerate(a[:-1]) if x != characters[0] and x != a[j+1]])
    if len(s) == 0:
        return ''
    if a[-1] != characters[0] and s[-1] != a[-1]:
        s += a[-1]
    return s


def decode_target(sequence, characters):
    """解码目标序列为字符串"""
    return ''.join([characters[x] for x in sequence]).replace(' ', '')


def calc_acc(target, output, characters):
    """计算准确率"""
    output_argmax = output.detach().permute(1, 0, 2).argmax(dim=-1)
    target = target.cpu().numpy()
    output_argmax = output_argmax.cpu().numpy()
    a = np.array([decode_target(true, characters) == decode(pred, characters) for true, pred in zip(target, output_argmax)])
    return a.mean()


def train(model, optimizer, epoch, dataloader, characters, device):
    model.train()
    loss_mean = 0
    acc_mean = 0
    with tqdm(dataloader) as pbar:
        for batch_index, (data, target, input_lengths, target_lengths) in enumerate(pbar):
            data, target = data.to(device), target.to(device)

            optimizer.zero_grad()
            output = model(data)

            output_log_softmax = F.log_softmax(output, dim=-1)
            loss = F.ctc_loss(output_log_softmax, target, input_lengths, target_lengths)

            loss.backward()
            optimizer.step()

            loss = loss.item()
            acc = calc_acc(target, output, characters)

            if batch_index == 0:
                loss_mean = loss
                acc_mean = acc

            loss_mean = 0.1 * loss + 0.9 * loss_mean
            acc_mean = 0.1 * acc + 0.9 * acc_mean

            pbar.set_description(f'Epoch: {epoch} Loss: {loss_mean:.4f} Acc: {acc_mean:.4f} ')


def valid(model, optimizer, epoch, dataloader, characters, device):
    model.eval()
    with tqdm(dataloader) as pbar, torch.no_grad():
        loss_sum = 0
        acc_sum = 0
        for batch_index, (data, target, input_lengths, target_lengths) in enumerate(pbar):
            data, target = data.to(device), target.to(device)

            output = model(data)
            output_log_softmax = F.log_softmax(output, dim=-1)
            loss = F.ctc_loss(output_log_softmax, target, input_lengths, target_lengths)

            loss = loss.item()
            acc = calc_acc(target, output, characters)

            loss_sum += loss
            acc_sum += acc

            loss_mean = loss_sum / (batch_index + 1)
            acc_mean = acc_sum / (batch_index + 1)

            pbar.set_description(f'Test : {epoch} Loss: {loss_mean:.4f} Acc: {acc_mean:.4f} ')


def predict(model, image, characters, device, input_length=12):
    """从图片预测算术结果"""
    model.eval()
    with torch.no_grad():
        image = image.unsqueeze(0).to(device)
        output = model(image)
        output_argmax = output.detach().permute(1, 0, 2).argmax(dim=-1)

        # 解码输出
        decoded = []
        for seq in output_argmax:
            seq_str = decode(seq.cpu().numpy(), characters)
            decoded.append(seq_str)

        return decoded, output


def main():
    # -------------------------- 配置参数 --------------------------
    # 字符集定义：
    # 第一个字符'_'作为CTC的blank token（会被自动忽略）
    # 然后是数字0-9，接着是四则运算符+ - × ÷，最后是小数点.（支持浮点数结果）
    characters = '_' + string.digits + '+' + '-' + '×' + '÷' + '.'

    # 根据参考图片调整尺寸：参考captcha_zx.png，更宽的图片适合算术表达式
    width, height = 256, 64  # 验证码图片尺寸（更宽以容纳完整表达式）
    n_input_length = 16  # CTC输入序列长度，根据新图片尺寸调整
    n_classes = len(characters)  # 分类数

    # 训练参数 - 根据Tesla V100S 32GB GPU调整
    # 当前GPU已使用23GB/32GB和29GB/32GB，可安全使用大批次
    batch_size = 128  # 增大批次以充分利用GPU内存
    train_epochs = 20  # 增加训练轮数
    initial_lr = 1e-3
    fine_tune_lr = 1e-4
    # ------------------------------------------------------------

    # 创建数据集
    print("Creating datasets...")
    train_set = ArithmeticCaptchaDataset(characters, 2000 * batch_size, width, height, n_input_length)
    valid_set = ArithmeticCaptchaDataset(characters, 200 * batch_size, width, height, n_input_length)
    train_loader = DataLoader(train_set, batch_size=batch_size, num_workers=4, pin_memory=True)
    valid_loader = DataLoader(valid_set, batch_size=batch_size, num_workers=4, pin_memory=True)

    # 创建模型
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    model = Model(n_classes, input_shape=(3, height, width)).to(device)

    # 测试模型输出形状
    test_input = torch.zeros((1, 3, height, width)).to(device)
    test_output = model(test_input)
    print(f"Model output shape: {test_output.shape}")

    # 初始化优化器
    optimizer = torch.optim.Adam(model.parameters(), initial_lr, amsgrad=True)

    # 第一阶段训练
    print(f"\n=== First stage training with lr={initial_lr} ===")
    for epoch in range(1, train_epochs//2 + 1):
        train(model, optimizer, epoch, train_loader, characters, device)
        valid(model, optimizer, epoch, valid_loader, characters, device)

    # 降低学习率进行微调
    optimizer = torch.optim.Adam(model.parameters(), fine_tune_lr, amsgrad=True)
    print(f"\n=== Fine-tuning with lr={fine_tune_lr} ===")
    for epoch in range(train_epochs//2 + 1, train_epochs + 1):
        train(model, optimizer, epoch, train_loader, characters, device)
        valid(model, optimizer, epoch, valid_loader, characters, device)

    # 保存训练好的模型
    model_save_path = 'arithmetic_captcha_model.pth'
    torch.save(model, model_save_path)
    print(f"\n✅ Training completed! Model saved to {model_save_path}")

    # 测试样本预测
    print("\n=== Testing model with sample captchas ===")
    test_dataset = ArithmeticCaptchaDataset(characters, 10, width, height, n_input_length)
    for i in range(5):
        image, target, _, _ = test_dataset[i]
        true_val = decode_target(target.numpy(), characters)

        pred_vals, _ = predict(model, image, characters, device, n_input_length)
        pred_val = pred_vals[0]

        print(f"\nSample {i+1}:")
        print(f"  True result: {true_val}")
        print(f"  Predicted result: {pred_val}")
        print(f"  ✓ Correct!" if true_val == pred_val else f"✗ Wrong!")


if __name__ == '__main__':
    main()