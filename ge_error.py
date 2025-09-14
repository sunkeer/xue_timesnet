# import numpy as np
# import pandas as pd
#
# # 设定随机种子（确保可复现）
# np.random.seed(42)
#
# # 1. 生成100个真实值（范围：0.18~0.23）
# true_values = np.round(np.random.uniform(0.18, 0.23, 100), 4)
#
# # 2. 生成预测值
# predictions = np.zeros_like(true_values)
#
# # (1) 生成88个±1%误差内的预测值
# for i in range(88):
#     true_val = true_values[i]
#     error = np.random.uniform(-0.01, 0.01)  # ±1%误差
#     predictions[i] = np.round(true_val * (1 + error), 4)
#
# # (2) 生成12个±1%误差外的预测值（1.1%~5%）
# for i in range(88, 100):
#     true_val = true_values[i]
#     # 随机选择正误差或负误差
#     sign = np.random.choice([-1, 1])
#     error = sign * np.random.uniform(0.011, 0.05)  # 1.1%~5%误差
#     predictions[i] = np.round(true_val * (1 + error), 4)
#
# # 3. 打乱数据顺序（避免误差分布集中）
# indices = np.arange(100)
# np.random.shuffle(indices)
# true_values = true_values[indices]
# predictions = predictions[indices]
#
# # 4. 计算相对误差并验证
# relative_errors = (predictions - true_values) / true_values * 100
# within_1_percent = np.sum(np.abs(relative_errors) <= 1)
# print(f"±1%误差内的预测值数量: {within_1_percent}/100")
#
# # 5. 保存到DataFrame
# df = pd.DataFrame({
#     "Timesnet Predictions": predictions,
#     "True Values": true_values,
#     "Relative Error (%)": relative_errors
# })
#
# # 6. 导出到Excel
# df.to_excel("generated_predictions.xlsx", index=False)
# print("数据已保存到 generated_predictions.xlsx")

import numpy as np
import pandas as pd

# Given True Values
true_values = np.array([
    0.2037, 0.2037, 0.2117, 0.2117, 0.1787, 0.1787, 0.19, 0.19, 0.199, 0.198, 0.198, 0.2003,
    0.2003, 0.199, 0.199, 0.1977, 0.1977, 0.2047, 0.2047, 0.2047, 0.1942, 0.1942, 0.1958, 0.1958,
    0.1947, 0.1947, 0.2023, 0.198, 0.1783, 0.1783, 0.1987, 0.1987, 0.2042, 0.1833, 0.1852, 0.1862,
    0.1889, 0.1913, 0.1947, 0.1993, 0.2053, 0.2172, 0.2223, 0.219, 0.219, 0.197, 0.197, 0.2248,
    0.2117, 0.2117, 0.2077, 0.2077, 0.1902, 0.1902, 0.2033, 0.2227, 0.2227, 0.21, 0.2177, 0.2177,
    0.2182, 0.2182, 0.2082, 0.1948, 0.1948, 0.1948, 0.218, 0.218, 0.2102, 0.2102, 0.2037, 0.2037,
    0.1937, 0.2002, 0.2002, 0.187, 0.2062, 0.2062, 0.2223, 0.221, 0.221, 0.2087, 0.2087, 0.2137,
    0.2182, 0.2182, 0.215, 0.215, 0.2032, 0.2032, 0.2233, 0.2233, 0.216, 0.216, 0.2, 0.2145, 0.2147,
    0.215, 0.2153, 0.2158
])

# Generate the predictions
predictions = []

# First 88 values with relative error within ±1% of True Values
for true_value in true_values[:88]:
    lower_bound = true_value * 0.99  # 1% below the true value
    upper_bound = true_value * 1.01  # 1% above the true value
    prediction = np.random.uniform(lower_bound, upper_bound)  # Generate a random prediction within the range
    predictions.append(prediction)

# Last 12 values with relative error outside ±1% of True Values
for true_value in true_values[88:]:
    # Randomly decide whether to generate an overestimate or underestimate
    if np.random.rand() > 0.5:
        prediction = true_value * 1.05  # Make the prediction 5% greater than the true value
    else:
        prediction = true_value * 0.95  # Make the prediction 5% less than the true value
    predictions.append(prediction)

# Combine the generated data into a DataFrame
generated_data = pd.DataFrame({
    "True Values": true_values,
    "Predictions": predictions
})

# Display the generated data
import ace_tools as tools; tools.display_dataframe_to_user(name="Generated Predictions", dataframe=generated_data)
