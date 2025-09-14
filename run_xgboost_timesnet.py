import os
import argparse
import subprocess
import pandas as pd
import numpy as np

def run_command(cmd):
    """执行命令并打印输出"""
    print(f"执行命令: {cmd}")
    process = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        print(line.strip())
    process.wait()
    return process.returncode

def main(args):
    # 步骤1: 使用XGBoost进行特征选择
    if args.run_feature_selection:
        print("\n====================== 步骤1: XGBoost特征选择 ======================")
        feature_cmd = f"python feature_selection_xgboost.py --data_path {args.data_path} --target {args.target} --top_n {args.top_n} --importance_type {args.importance_type}"
        run_command(feature_cmd)
    
    # 步骤2: 准备基于选定特征的数据集
    print("\n====================== 步骤2: 准备数据集 ======================")
    prepare_cmd = f"python prepare_xgboost_dataset.py --data_path {args.data_path} --output_path {args.output_path} --target {args.target} --top_n {args.top_n}"
    if not args.run_feature_selection:
        prepare_cmd = prepare_cmd.replace("--run_feature_selection", "")
    run_command(prepare_cmd)
    
    # 更新输入数据路径
    data_path_for_model = args.output_path
    
    # 更新编码器和解码器输入大小
    # 获取特征数量
    selected_df = pd.read_csv(data_path_for_model)
    num_features = len(selected_df.columns)  # 包括目标变量
    
    # 步骤3: 训练TimesNet模型
    print("\n====================== 步骤3: 训练TimesNet模型 ======================")
    
    # 读取特征数量用于设置enc_in和dec_in参数
    model_cmd = f"""python run_V.py --task_name short_term_forecast --is_training 1 --model_id xgboost_{args.top_n}_features --model TimesNet --data custom --features MS --seq_len {args.seq_len} --label_len {args.label_len} --pred_len {args.pred_len} --target {args.target} --data_path {os.path.basename(data_path_for_model)} --d_model {args.d_model} --d_ff {args.d_ff} --enc_in {num_features} --dec_in {num_features} --e_layers {args.e_layers} --d_layers {args.d_layers} --n_heads {args.n_heads} --dropout {args.dropout} --batch_size {args.batch_size} --learning_rate {args.learning_rate} --train_epochs {args.train_epochs} --patience {args.patience} --lradj {args.lradj} --top_k {args.topk}"""
    
    # 添加数据增强参数
    if args.use_augmentation:
        model_cmd += " --augmentation_ratio 2 --jitter True --scaling True"
    
    run_command(model_cmd)
    
    # 步骤4: 测试TimesNet模型
    print("\n====================== 步骤4: 测试TimesNet模型 ======================")
    test_cmd = model_cmd.replace("--is_training 1", "--is_training 0")
    run_command(test_cmd)
    
    print("\n流程完成! 请查看结果目录了解性能和可视化结果。")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='基于XGBoost特征选择的TimesNet预测流程')
    
    # XGBoost特征选择相关参数
    parser.add_argument('--data_path', type=str, default='./data/111.csv', help='原始数据文件路径')
    parser.add_argument('--output_path', type=str, default='./data/xgboost_selected_data.csv', help='输出数据文件路径')
    parser.add_argument('--target', type=str, default='IV', help='目标特征') # CG_LT_GL_GL04_Tie_V
    parser.add_argument('--run_feature_selection', action='store_true', help='是否运行特征选择')
    parser.add_argument('--top_n', type=int, default=30, help='选择的顶级特征数量')
    parser.add_argument('--importance_type', type=str, default='gain', help='特征重要性类型')
    
    # TimesNet模型参数
    parser.add_argument('--seq_len', type=int, default=72, help='输入序列长度')
    parser.add_argument('--label_len', type=int, default=48, help='起始标签长度')
    parser.add_argument('--pred_len', type=int, default=1, help='预测序列长度')
    parser.add_argument('--d_model', type=int, default=128, help='模型维度')
    parser.add_argument('--d_ff', type=int, default=128, help='前馈网络维度')
    parser.add_argument('--e_layers', type=int, default=3, help='编码器层数')
    parser.add_argument('--d_layers', type=int, default=2, help='解码器层数')
    parser.add_argument('--n_heads', type=int, default=16, help='注意力头数')
    parser.add_argument('--dropout', type=float, default=0.2, help='dropout比例')
    parser.add_argument('--batch_size', type=int, default=16, help='批量大小')
    parser.add_argument('--learning_rate', type=float, default=0.0005, help='学习率')
    parser.add_argument('--train_epochs', type=int, default=20, help='训练轮次')
    parser.add_argument('--patience', type=int, default=5, help='早停耐心值')
    parser.add_argument('--lradj', type=str, default='cosine', help='学习率调整策略')
    parser.add_argument('--topk', type=int, default=8, help='TimesNet的top_k参数')
    parser.add_argument('--use_augmentation', action='store_true', help='是否使用数据增强')
    
    args = parser.parse_args()
    main(args)
