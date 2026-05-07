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

class CaptchaDataset(Dataset):
    def __init__(self, characters, length, width, height, input_length):
        super(CaptchaDataset, self).__init__()
        self.characters = characters
        self.length = length
        self.width = width
        self.height = height
        self.input_length = input_length
        self.n_class = len(characters)
        self.generator = ImageCaptcha(width=width, height=height)
        # Define arithmetic operations
        self.operations = [
            ('+', lambda a,b: a+b),
            ('-', lambda a,b: a-b),
            ('*', lambda a,b: a*b)
        ]

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        # Generate arithmetic captcha
        a = random.randint(0, 9)
        b = random.randint(0, 9)
        op_idx = random.randint(0, len(self.operations)-1)
        op, func = self.operations[op_idx]
        result = func(a, b)

        # Create expression string like "1+2="
        expr = f"{a}{op}{b}="
        # The target is the result as string digits
        target_str = str(result)

        # Generate image
        image = to_tensor(self.generator.generate_image(expr))

        # Convert target to character indices
        target = torch.tensor([self.characters.find(x) for x in target_str], dtype=torch.long)

        # Calculate input length (fixed for our model)
        input_length = torch.full(size=(1, ), fill_value=self.input_length, dtype=torch.long)
        # Target length is number of digits in result
        target_length = torch.full(size=(1, ), fill_value=len(target_str), dtype=torch.long)

        return image, target, input_length, target_length