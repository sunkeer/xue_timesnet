from sklearn.metrics import r2_score
import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
import os
import argparse


def main(args):
    # 加载数据
    print(f"正在从文件加载数据: {args.data_path}")
    df = pd.read_csv(args.data_path)

    # 打印数据基本信息
    print(f"数据集中共有 {df.shape[0]} 行，{df.shape[1]} 列")
    print(f"目标变量: {args.target}")

    # 分离特征和目标变量
    X = df.drop(columns=[args.target])
    y = df[args.target]

    # 保存原始特征名称
    feature_names = X.columns.tolist()

    # 对数据进行预处理
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=feature_names)

    # 分割数据
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, shuffle=False
    )

    # 创建DMatrix对象（注意，去掉了feature_names传递，直接使用X_train和X_test）
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dtest = xgb.DMatrix(X_test, label=y_test)

    # 设置XGBoost参数
    params = {
        'objective': 'reg:squarederror',
        'eval_metric': 'rmse',
        'eta': 0.1,
        'max_depth': 6,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'alpha': 1,
        'lambda': 1
    }

    # 训练XGBoost模型
    print("训练XGBoost模型...")
    evallist = [(dtrain, 'train'), (dtest, 'eval')]
    num_round = 200

    # 添加早停以防止过拟合
    model = xgb.train(
        params,
        dtrain,
        num_round,
        evallist,
        early_stopping_rounds=20,
        verbose_eval=20
    )

    # 获取特征重要性
    importance_type = args.importance_type  # weight, gain, cover, total_gain, total_cover
    feature_importance = model.get_score(importance_type=importance_type)

    # 将特征重要性转换为DataFrame
    importance_df = pd.DataFrame({
        'Feature': list(feature_importance.keys()),
        'Importance': list(feature_importance.values())
    })
    importance_df = importance_df.sort_values('Importance', ascending=False)

    # 打印特征重要性
    print("\n特征重要性排名 (前20个):")
    print(importance_df.head(20))

    # 绘制特征重要性图
    plt.figure(figsize=(12, 8))
    plt.barh(importance_df['Feature'].head(30), importance_df['Importance'].head(30))
    plt.title(f'特征重要性 ({importance_type})')
    plt.xlabel('重要性得分')
    plt.ylabel('特征')
    plt.gca().invert_yaxis()  # 最重要的特征显示在顶部

    # 保存特征重要性图
    result_dir = 'feature_selection_results'
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)
    plt.savefig(os.path.join(result_dir, f'feature_importance_{importance_type}.png'), bbox_inches='tight')

    # 保存特征重要性数据
    importance_df.to_csv(os.path.join(result_dir, f'feature_importance_{importance_type}.csv'), index=False)

    # 选择前N个重要特征
    top_features = importance_df.head(args.top_n)['Feature'].tolist()

    print(f"\n选择的前 {args.top_n} 个重要特征:")
    for i, feature in enumerate(top_features):
        print(f"{i + 1}. {feature}")

    # 创建包含选定特征和目标变量的新数据集
    selected_df = df[top_features + [args.target]]

    # 保存筛选后的数据集
    output_file = os.path.join(result_dir, 'selected_features_data.csv')
    selected_df.to_csv(output_file, index=False)
    print(f"\n筛选后的数据已保存到: {output_file}")

    # 保存特征名称文本文件
    with open(os.path.join(result_dir, 'selected_features.txt'), 'w') as f:
        for feature in top_features:
            f.write(f"{feature}\n")

    # 用于评估模型性能的列表
    r2_scores = []

    # 依次添加特征，训练模型并记录R²
    for i in range(1, len(top_features) + 1):
        selected_top_features = top_features[:i]
        X_train_selected = X_train[selected_top_features]
        X_test_selected = X_test[selected_top_features]

        # 创建DMatrix对象（确保特征名称一致）
        dtrain_selected = xgb.DMatrix(X_train_selected, label=y_train)
        dtest_selected = xgb.DMatrix(X_test_selected, label=y_test)

        # 训练模型
        model_selected = xgb.train(
            params,
            dtrain_selected,
            num_round,
            evallist,
            early_stopping_rounds=20,
            verbose_eval=20
        )

        # 预测测试集
        y_pred = model_selected.predict(dtest_selected)

        # 计算R²并记录
        r2 = r2_score(y_test, y_pred)
        r2_scores.append(r2)

    # 绘制R²随特征数变化的曲线
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(r2_scores) + 1), r2_scores, marker='o')
    plt.title('R² 随着特征数量增加的变化')
    plt.xlabel('特征数量')
    plt.ylabel('R²')
    plt.grid(True)

    # 保存R²变化曲线
    output_file_r2 = os.path.join(result_dir, 'r2_vs_features.png')
    plt.savefig(output_file_r2, bbox_inches='tight')  # bbox_inches='tight' 确保图表不会被裁剪
    print(f"\nR²变化曲线已保存到: {output_file_r2}")

    # 显示图表
    plt.show()

    return top_features


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='使用XGBoost进行特征选择')
    parser.add_argument('--data_path', type=str, default='./data/111.csv', help='数据文件路径')
    parser.add_argument('--target', type=str, default='IV', help='目标特征')
    parser.add_argument('--top_n', type=int, default=30, help='选择的顶级特征数量')
    parser.add_argument('--importance_type', type=str, default='gain',
                        choices=['weight', 'gain', 'cover', 'total_gain', 'total_cover'],
                        help='特征重要性类型')

    args = parser.parse_args()
    main(args)