import pandas as pd
import numpy as np
import torch
import os
import sys

# 将项目根目录添加到路径中
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import Kronos, KronosTokenizer, KronosPredictor

def run_kronos_skill_demo():
    """
    Kronos 核心技能演示：多步时间序列预测
    展示如何利用预训练的 Foundation Model 对金融 K 线进行预测。
    """
    print("--- Kronos 技能演示：金融序列预测 ---")

    # 1. 设置模型和分词器路径
    # 在实际使用中，这些权重会从 Hugging Face 自动下载
    tokenizer_id = "NeoQuasar/Kronos-Tokenizer-base"
    model_id = "NeoQuasar/Kronos-small"

    try:
        print(f"正在加载分词器: {tokenizer_id}")
        tokenizer = KronosTokenizer.from_pretrained(tokenizer_id)

        print(f"正在加载预测模型: {model_id}")
        model = Kronos.from_pretrained(model_id)

        # 2. 初始化预测器
        # max_context 对于 small/base 模型通常为 512
        predictor = KronosPredictor(model, tokenizer, max_context=512)

        # 3. 准备数据
        # 使用项目自带的样例 CSV 文件
        data_path = os.path.join(os.path.dirname(__file__), "data", "XSHG_5min_600977.csv")
        if not os.path.exists(data_path):
            # 尝试备用路径
            data_path = "./data/XSHG_5min_600977.csv"

        print(f"正在读取数据: {data_path}")
        df = pd.read_csv(data_path)
        df['timestamps'] = pd.to_datetime(df['timestamps'])

        # 定义回顾窗口（Lookback）和预测长度（Pred Len）
        lookback = 400
        pred_len = 120

        # 准备预测输入
        # 输入必须包含 ['open', 'high', 'low', 'close']，volume 和 amount 可选
        x_df = df.loc[:lookback-1, ['open', 'high', 'low', 'close', 'volume', 'amount']]
        x_timestamp = df.loc[:lookback-1, 'timestamps']

        # 预测的目标时间戳
        y_timestamp = df.loc[lookback:lookback+pred_len-1, 'timestamps']

        # 4. 执行预测技能 (Skill Execution)
        print(f"执行预测技能中 (输入长度: {lookback}, 预测长度: {pred_len})...")
        pred_df = predictor.predict(
            df=x_df,
            x_timestamp=x_timestamp,
            y_timestamp=y_timestamp,
            pred_len=pred_len,
            T=1.0,          # 温度系数
            top_p=0.9,      # 核采样
            sample_count=3, # 采样3次并取平均以获得更稳定的结果
            verbose=False
        )

        # 5. 输出结果
        print("\n预测技能执行成功！")
        print("--- 预测结果预览 (Future 5 intervals) ---")
        print(pred_df.head())

        # 计算简单的技能指标：预测的收益方向
        initial_price = x_df['close'].iloc[-1]
        final_pred_price = pred_df['close'].iloc[-1]
        predicted_return = (final_pred_price - initial_price) / initial_price

        direction = "看涨 (Bullish)" if predicted_return > 0 else "看跌 (Bearish)"
        print(f"\n技能分析：")
        print(f"- 初始价格: {initial_price:.2f}")
        print(f"- 预测终点价格: {final_pred_price:.2f}")
        print(f"- 预测涨跌幅: {predicted_return:.2%}")
        print(f"- 策略建议信号: {direction}")

    except Exception as e:
        print(f"\n[错误] 演示运行失败: {e}")
        print("提示：这通常是因为无法连接到 Hugging Face 或缺少必要的模型权重文件。")
        print("在没有网络的环境下，您可以通过 webui 目录下的离线演示来了解模型功能。")

if __name__ == "__main__":
    run_kronos_skill_demo()
