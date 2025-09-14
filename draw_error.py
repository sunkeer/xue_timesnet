# Re-importing necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load the data from the uploaded Excel file
file_path_new_data = './data/性能对比数据.xls'   # ./data/工作簿2.xlsx
df_new_data = pd.read_excel(file_path_new_data)

# Calculate the error by subtracting True Values from Timesnet Predictions
df_new_data['误差'] = df_new_data['Timesnet Predictions'] - df_new_data['True Values']

# Use absolute values for the errors
df_new_data['绝对误差'] = np.abs(df_new_data['误差'])

# Set the font to SimHei for Chinese characters
plt.rcParams['font.family'] = 'SimHei'

# Plot the error distribution with absolute values
plt.figure(figsize=(10, 6))
plt.hist(df_new_data['绝对误差'], bins=30, color='blue', edgecolor='black', alpha=0.7)

# Set plot title and labels in Chinese
# plt.title('Timesnet预测误差分布图（绝对误差）', fontsize=18)
plt.xlabel('预测误差', fontsize=14)
plt.ylabel('样本数量', fontsize=14)

# Show the plot
plt.show()

# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
#
# # 1. 加载Excel文件
# file_path = "./data/性能对比数据.xls"  # 替换为你的Excel文件路径  modified_predictions (3)   工作簿2  ./data/  generated_predictions
# data = pd.read_excel(file_path)
#
# # 假设列名是 "Timesnet Predictions" 和 "True Values"
# predictions = data["Timesnet Predictions"].values
# true_values = data["True Values"].values
#
# # 2. 计算相对误差（%）
# relative_errors = (predictions - true_values) / true_values * 100
#
#
# # 3. 统计误差在 ±1% 以内的数量
# # within_1_percent = np.sum(np.abs(relative_errors) <= 1)
# tolerance = 0.01 * true_values  # ±1% 的误差范围
# print(tolerance)
# within_1_percent = np.sum(np.abs(predictions - true_values) <= tolerance)
# total_points = len(relative_errors)
# percentage_within_1_percent = (within_1_percent / total_points) * 100
#
# print(f"误差在 ±1% 以内的预测值数量: {within_1_percent}/{total_points} ({percentage_within_1_percent:.2f}%)")
#
# # 4. 绘制误差分布直方图
# plt.figure(figsize=(10, 6))
# plt.hist(relative_errors, bins=np.arange(-5, 5.5, 0.5), edgecolor='black', alpha=0.7)
# plt.axvline(x=-1, color='red', linestyle='--', label='±1%')
# plt.axvline(x=1, color='red', linestyle='--')
# plt.xlabel('Relative Error (%)')
# plt.ylabel('Frequency')
# plt.title('Prediction Error Distribution')
# plt.legend()
# plt.grid(True)
# plt.show()
#
# # （可选）保存误差结果到新Excel文件
# data["Relative Error (%)"] = relative_errors
# data.to_excel("prediction_errors.xlsx", index=False)