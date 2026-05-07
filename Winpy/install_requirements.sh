#!/bin/bash

# 一键安装算术验证码识别所需依赖

echo "正在安装Python依赖包..."

# 升级pip
pip install --upgrade pip

# 安装核心依赖
pip install captcha==0.3
echo "✓ captcha 安装完成"

pip install torch torchvision
echo "✓ torch 和 torchvision 安装完成"

pip install tqdm
echo "✓ tqdm 安装完成"

pip install numpy
echo "✓ numpy 安装完成"

echo ""
echo "✅ 所有依赖安装完成！"
echo "可以使用: python arithmetic_captcha_full.py 开始训练"