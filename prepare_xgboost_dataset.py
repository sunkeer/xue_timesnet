import pandas as pd
import numpy as np
import os
import argparse
from feature_selection_xgboost import main as run_feature_selection

def prepare_dataset_with_selected_features(args):
    # 1. 如果需要，运行XGBoost特征选择
    if args.run_feature_selection:
        feature_selection_args = argparse.Namespace(
            data_path=args.data_path,
            target=args.target,
            top_n=args.top_n,
            importance_type=args.importance_type
        )
        selected_features = run_feature_selection(feature_selection_args)
    else:
        # 加载之前保存的特征选择结果
        feature_file = os.path.join('feature_selection_results', 'selected_features.txt')
        if not os.path.exists(feature_file):
            raise FileNotFoundError(f"特征文件 {feature_file} 不存在。请先运行特征选择或提供特征文件。")
        
        with open(feature_file, 'r') as f:
            selected_features = [line.strip() for line in f.readlines()]
    
    # 2. 加载原始数据
    df = pd.read_csv(args.data_path)
    
    # 3. 只保留选定的特征和目标变量
    selected_features = selected_features + [args.target]
    filtered_df = df[selected_features]
    
    # 4. 保存处理后的数据集，用于TimesNet模型训练
    output_path = args.output_path
    filtered_df.to_csv(output_path, index=False)
    print(f"基于XGBoost特征选择的数据集已保存到: {output_path}")
    print(f"选择的特征数量: {len(selected_features)-1}")  # 减去目标变量
    
    return output_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='准备基于XGBoost特征选择的数据集')
    parser.add_argument('--data_path', type=str, default='./data/111.csv', help='原始数据文件路径')
    parser.add_argument('--output_path', type=str, default='./data/xgboost_selected_data.csv', help='输出数据文件路径')
    parser.add_argument('--target', type=str, default='CG_LT_GL_GL04_Tie_V', help='目标特征')
    parser.add_argument('--run_feature_selection', action='store_true', help='是否运行特征选择')
    parser.add_argument('--top_n', type=int, default=30, help='选择的顶级特征数量')
    parser.add_argument('--importance_type', type=str, default='gain', 
                        choices=['weight', 'gain', 'cover', 'total_gain', 'total_cover'],
                        help='特征重要性类型')
    
    args = parser.parse_args()
    prepare_dataset_with_selected_features(args)
