import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import RFE
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt
import numpy as np
import pickle
plt.rcParams['font.family'] = 'SimHei'  # 使用黑体
# plt.rcParams['axes.unicode_minus'] = False
# plt.rcParams["font.family"]="sans-serif"


# 加载数据
data = pd.read_csv('./data/50.csv')  # 请确保使用正确的文件路径
X = data.drop(columns=['IV'])
y = data['IV']

# 划分训练集和测试集（80%训练，20%测试）
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. 基于XGBoost的特征重要性选择
model = XGBRegressor(n_estimators=50, random_state=42)
model.fit(X_train, y_train)

# 获取特征重要性并按降序排列
importance = model.feature_importances_
sorted_indices = np.argsort(importance)[::-1]  # 从大到小排序

# 获取特征名称与对应的特征重要性，并按降序排列
feature_importance = pd.DataFrame({
    'Feature': X_train.columns,
    'Importance': importance
})

# 按重要性降序排列
feature_importance_sorted = feature_importance.sort_values(by='Importance', ascending=False)
print(feature_importance_sorted.columns)
# 输出前10个最重要的特征及其重要性
print(feature_importance_sorted)


# 选择不同数量的最重要特征
importance_r2_scores = []
for i in range(1, X_train.shape[1] + 1):
    selected_features = sorted_indices[:i]
    X_train_selected = X_train.iloc[:, selected_features]
    X_test_selected = X_test.iloc[:, selected_features]

    model.fit(X_train_selected, y_train)
    y_pred = model.predict(X_test_selected)

    # 计算R²
    r2 = r2_score(y_test, y_pred)
    importance_r2_scores.append(r2)

# plt.rcParams['xtick.direction'] = 'in'
# plt.rcParams['ytick.direction'] = 'in'
#
# # 绘制基于重要性的特征数量与R²的关系
# plt.figure(figsize=(10, 6))
# plt.plot(range(1, X_train.shape[1] + 1), importance_r2_scores, marker='o')
# # plt.title('R² vs. Number of Features (Based on Importance)')
# # plt.xlabel('Number of Features')
# # plt.ylabel('R²')
# # plt.title('R² vs. Number of Features (Based on Importance)')
#
#
#
# plt.xlabel('特征的数量', fontsize=12)
# plt.ylabel('R$^2$', fontsize=12)
# # plt.xlim(right=0)  # x轴坐标从0开始
# # plt.ylim(top=1)  # y轴坐标从1开始，确保R²在第二象限
#
# plt.grid(True)
# plt.show()

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(range(1, X_train.shape[1] + 1), importance_r2_scores, marker='o', linewidth=2)

# 坐标轴标题加粗
ax.set_xlabel('特征的数量', fontsize=14, fontweight='bold')
ax.set_ylabel('R$^2$', fontsize=14, fontweight='bold')

# 横轴每 10 个显示一次刻度
max_x = X_train.shape[1]
ax.set_xticks(np.arange(0, max_x + 1, 10))  # 每隔 10 个显示
ax.set_xticklabels([str(int(x)) for x in np.arange(0, max_x + 1, 10)], fontweight='bold', fontsize=14)

# 纵轴刻度加粗
ax.tick_params(axis='y', labelsize=14, width=2, direction='in')
ax.set_yticklabels([f"{y:.2f}" for y in ax.get_yticks()], fontweight='bold')

# 坐标轴边框加粗
for spine in ax.spines.values():
    spine.set_linewidth(2)

# 网格
ax.grid(True)

plt.tight_layout()
plt.show()
