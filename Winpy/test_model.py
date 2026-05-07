#!/usr/bin/env python3
"""
算术验证码识别模型测试脚本
使用训练好的模型对随机生成的算术验证码进行预测测试
"""

import torch
import random
from arithmetic_captcha_full import (
    predict, ArithmeticCaptchaDataset, characters, width, height,
    string, decode_target
)


def test_single_image(model, device, dataset):
    """测试单张图片预测"""
    idx = random.randint(0, len(dataset)-1)
    image, target, _, _ = dataset[idx]
    true_result = decode_target(target.numpy(), characters)

    pred_results, output = predict(model, image, characters, device)
    pred_result = pred_results[0]

    # 显示结果
    print(f"\n=== 测试样本 #{idx+1} ===")
    print(f"字符集: {characters}")
    print(f"目标索引: {target.numpy()}")
    print(f"真实结果: {true_result}")
    print(f"预测结果: {pred_result}")
    print(f"匹配度: {'✅ 正确' if true_result == pred_result else '❌ 错误'}")

    return true_result == pred_result


def test_batch(model, device, dataset, batch_size=20):
    """批量测试并统计准确率"""
    total = 0
    correct = 0

    print(f"\n=== 批量测试 {batch_size} 个样本 ===")

    for i in range(batch_size):
        idx = random.randint(0, len(dataset)-1)
        image, target, _, _ = dataset[idx]
        true_result = decode_target(target.numpy(), characters)

        pred_results, _ = predict(model, image, characters, device)
        pred_result = pred_results[0]

        if true_result == pred_result:
            correct += 1
        total += 1

        # 实时显示进度
        print(f"\r进度: {i+1}/{batch_size} | 正确: {correct} | 准确率: {correct/total*100:.2f}%", end="")

    accuracy = correct / total * 100
    print(f"\n\n批量测试完成！")
    print(f"总样本数: {total}")
    print(f"正确数: {correct}")
    print(f"准确率: {accuracy:.2f}%")

    return accuracy


def test_specific_operation(model, device, dataset, operation_symbol, count=10):
    """测试特定运算符的准确率"""
    total = 0
    correct = 0

    print(f"\n=== 测试运算符 '{operation_symbol}' 准确率 ===")

    for i in range(count):
        # 生成特定运算符的样本
        while True:
            idx = random.randint(0, len(dataset)-1)
            image, target, _, _ = dataset[idx]
            true_result = decode_target(target.numpy(), characters)

            # 临时解决方案：通过字符集反推表达式
            # 实际项目中应该在数据集类中保存原始表达式
            test_img = dataset.generator.generate_image(f"1{operation_symbol}1=")
            test_str = ''.join([characters[x] for x in target.numpy()])

            # 简化判断：根据结果大小判断运算符类型
            if operation_symbol == '+' and int(true_result) > 10:
                break
            elif operation_symbol == '-' and int(true_result) < 5:
                break
            elif operation_symbol == '×' and int(true_result) > 50:
                break
            elif operation_symbol == '÷' and int(true_result) < 10:
                break

        pred_results, _ = predict(model, image, characters, device)
        pred_result = pred_results[0]

        if true_result == pred_result:
            correct += 1
        total += 1

        print(f"\r进度: {i+1}/{count} | 正确: {correct} | 准确率: {correct/total*100:.2f}%", end="")

    accuracy = correct / total * 100 if total > 0 else 0
    print(f"\n\n'{operation_symbol}' 测试完成！")
    print(f"总样本数: {total}")
    print(f"正确数: {correct}")
    print(f"准确率: {accuracy:.2f}%")

    return accuracy


def main():
    # 加载训练好的模型
    model_path = "arithmetic_captcha_model.pth"
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"加载模型: {model_path}")
    print(f"使用设备: {device}")

    try:
        model = torch.load(model_path, map_location=device)
        print("✅ 模型加载成功！")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        print("请先运行训练脚本生成模型: python arithmetic_captcha_full.py")
        return

    # 创建测试数据集
    test_dataset = ArithmeticCaptchaDataset(characters, 100, width, height, 12)

    # 开始测试
    print("\n" + "="*50)
    print("算术验证码识别模型测试")
    print("="*50)

    # 1. 单样本测试
    print("\n1. 单样本测试:")
    for _ in range(5):
        test_single_image(model, device, test_dataset)

    # 2. 批量测试
    print("\n" + "-"*50)
    test_batch(model, device, test_dataset, batch_size=50)

    # 3. 各运算符单独测试
    print("\n" + "-"*50)
    operations = ['+', '-', '×', '÷']
    for op in operations:
        test_specific_operation(model, device, test_dataset, op, count=10)

    print("\n" + "="*50)
    print("所有测试完成！")
    print("="*50)


if __name__ == "__main__":
    main()