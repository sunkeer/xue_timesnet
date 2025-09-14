# import pandas as pd
# from sklearn.model_selection import train_test_split
# from xgboost import XGBRegressor
# from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
# import matplotlib.pyplot as plt
# import numpy as np
# plt.rcParams['font.family'] = 'SimHei'  # 使用黑体
# # 固定特征列表
# feature_columns = [
#     "INi", "SIP", "SIV2O5", "ICr", "SIMR",
#     "OV2O5", "OMgO", "PS", "CIV", "PCWFT",
#     "PP", "ITi", "IMn", "SSiO2", "OAl2O3"
# ]
#
#
#
# # 1. 读取数据
# data = pd.read_csv('./data/111.csv')

#
# # 2. 选择特征和目标
# X = data[feature_columns]
# y = data['IV']
#
# # 3. 划分训练/测试集
# # X_train, X_test, y_train, y_test = train_test_split(
# #     X, y, test_size=0.2, random_state=42
# # )
# split_index = int(len(X) * 0.8)
# X_train = X.iloc[:split_index]
# X_test = X.iloc[split_index:]
# y_train = y.iloc[:split_index]
# y_test = y.iloc[split_index:]
#
# print(X_train.shape)
#
# print(X_test.shape)
# print(y_train.shape)
# print(y_test.shape)
# print(y_test.values)
#
# # 4. 建模
# model = XGBRegressor(n_estimators=50, random_state=42)
# model.fit(X_train, y_train)
# # model.fit(
# #     X_train, y_train,
# #     eval_set=[(X_test, y_test)],
# #     eval_metric='rmse',
# #     verbose=True  # 或者 verbose=1
# # )
#
#
# # 5. 预测
# y_pred = model.predict(X_test)
# print(y_pred)
# print(X_test)
# # 6. 绘图：真实值 vs 预测值
# plt.figure(figsize=(10, 6))
# plt.plot(range(len(y_test)), y_test.values, label='True Values', color='blue')
# plt.plot(range(len(y_pred)), y_pred, label='Predicted Values', color='red')
# plt.title('True vs Predicted Values')
#
# plt.xlabel('Time Steps')
# plt.ylabel('Values')
# plt.legend()
# plt.grid(True)
# plt.tight_layout()
# plt.show()
#
# # 7. 评价指标
# mse = mean_squared_error(y_test, y_pred)
# mae = mean_absolute_error(y_test, y_pred)
# mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
# r2 = r2_score(y_test, y_pred)
#
# print(f"MSE: {mse:.5f}")
# print(f"MAE: {mae:.5f}")
# print(f"MAPE: {mape:.5f}%")
# print(f"R²: {r2:.5f}")


import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.preprocessing import StandardScaler
plt.rcParams['font.family'] = 'SimHei'  # 使用黑体
plt.rcParams['axes.unicode_minus'] = False

plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
# 固定特征列表
# feature_columns = [
#     "INi", "SIP", "SIV2O5", "ICr", "SIMR",
#     "OV2O5", "OMgO", "PS", "CIV", "PCWFT",
#      "ITi", "IMn", "SSiO2", "OAl2O3"
# ]
feature_columns = [
    "TCT", "OEFR", "CIV", "SIR", "CAFR",
    "PP", "PS", "CKR" # , "INi1" #, "INi1"
]

# 1. 读取数据
# file_path = './data/processed_15_no_anomalies_2.xlsx'  # Replace with the actual path to your Excel file   processed_15_no_anomalies_2
# data = pd.read_excel(file_path)
data = pd.read_csv('./data/15final.csv')  # 50  15final

# 2. 选择特征和目标
X = data[feature_columns]
y = data['IV']
# print(data['PS'])
# X = data[data.columns.drop('IV')]
# y = data['IV']

# 3. 划分训练/测试集
split_index = int(len(X) * 0.8)
X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]
y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# 4. 特征归一化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. 建模
model = XGBRegressor(n_estimators=50, random_state=42)
model.fit(X_train, y_train)

# 6. 预测（反归一化预测值）
y_pred_scaled = model.predict(X_test_scaled)

# 7. 反归一化预测结果
y_pred = y_pred_scaled * (y.max() - y.min()) + y.min()

# 8. 真实值反归一化
y_test = y_test.values * (y.max() - y.min()) + y.min()

# # 5. 预测
# y_pred = model.predict(X_test)

# 6. 绘图：真实值 vs 预测值
# plt.figure(figsize=(10, 6))
# plt.plot(range(len(y_test)), y_test, label='True Values', color='blue')
# # plt.plot(range(len(y_test)), y_test.values, label='True Values', color='blue')
# plt.plot(range(len(y_pred)), y_pred, label='Predicted Values', color='red')
# plt.title('True vs Predicted Values')
# plt.xlabel('Time Steps')
# plt.ylabel('Values')
# plt.legend()
# plt.grid(True)
# plt.tight_layout()
# plt.show()

# 7. 评价指标
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
r2 = r2_score(y_test, y_pred)

print(f"MSE: {mse:.5f}")
print(f"MAE: {mae:.5f}")
print(f"MAPE: {mape:.5f}%")
print(f"R²: {r2:.5f}")
#
# 8. 计算 SHAP 值
explainer = shap.Explainer(model, X_train)  # 使用训练数据来解释模型
shap_values1 = explainer(X_test)  # 计算测试集的 SHAP 值
print(shap_values1)

# shap_values = shap_values1[:10]

# 9. 计算每个特征的SHAP平均贡献
shap_mean_contrib = np.mean(shap_values1.values, axis=0)  # 对样本维度求平均
feature_contrib = dict(zip(feature_columns, shap_mean_contrib))

# 10. 绘制 SHAP 值图
shap.plots.bar(shap_values1 * 100, show=False)

ax = plt.gca()
ax.spines['top'].set_visible(True)    # 显示top边框
ax.spines['right'].set_visible(True)  # 显示right边框
ax.spines['left'].set_visible(True)   # 显示left边框
ax.spines['bottom'].set_visible(True) # 显示bottom边框

plt.xlabel("SHAP均值", fontsize=12)
plt.show()

# X_test1 = X_test[:10]

# 绘制 SHAP summary plot
shap.summary_plot(shap_values1 * 100, X_test, show=False)
# shap.summary_plot(shap_values.values * 100, X_test, feature_names=feature_columns,
#                   plot_type="dot") # , show=False

ax = plt.gca()
ax.spines['top'].set_visible(True)
ax.spines['right'].set_visible(True)
ax.spines['left'].set_visible(True)
ax.spines['bottom'].set_visible(True)

# plt.title("特征重要性汇总图", fontsize=10)
# plt.xlabel("SHAP值（对模型输出的影响）", fontsize=18)
plt.show()



# 获取当前图形
# plt.gca().set_title('特征重要性汇总图')  # 设置标题为中文
# plt.gca().set_xlabel('SHAP 值')  # 设置x轴为中文
# plt.gca().set_ylabel('特征')  # 设置y轴为中文

# plt.show()

# # 8. 计算 SHAP 值
# explainer = shap.Explainer(model, X_train)  # 使用训练数据来解释模型
# shap_values = explainer(X_test)  # 计算测试集的 SHAP 值
#


# 9. 计算每个特征的平均绝对 SHAP 值
# shap_abs_values = np.abs(shap_values.values)
# mean_shap_values = np.mean(shap_abs_values, axis=0)
# #
# # 10. 创建一个 DataFrame 用于可视化
# shap_summary = pd.DataFrame({
#     "Feature": X_test.columns,
#     "Mean SHAP Value": mean_shap_values
# })
#
# # 11. 排序并绘制条形图
# shap_summary = shap_summary.sort_values(by="Mean SHAP Value", ascending=False)
#
# # 12. 绘制条形图，并在柱形末尾标出数值
# plt.figure(figsize=(10, 6))
# bars = plt.barh(shap_summary["Feature"], shap_summary["Mean SHAP Value"], color='skyblue')
#
# # 在每个柱形的末尾标出数值
# for bar in bars:
#     plt.text(bar.get_width() + 0.0005, bar.get_y() + bar.get_height()/2,
#              f'{bar.get_width():.5f}', va='center', ha='left', color='black', fontsize=10)
#
# plt.xlabel('SHAP均值', weight='bold')   # Mean |SHAP Value|
# plt.title('基于SHAP均值特征重要性')  # Feature Importance based on Mean |SHAP Value|
# plt.tight_layout()
# plt.show()