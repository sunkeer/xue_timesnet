# # import matplotlib.pyplot as plt
# # from matplotlib import rcParams
# #
# # # 解决中文乱码（Windows用 SimHei，Mac 可用 'Arial Unicode MS'）
# # rcParams['font.sans-serif'] = ['SimHei']
# # rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
# #
# # # 数据
# # features = ["PS", "OEFR", "SIR", "PP", "TCT", "CIV", "CKR", "CAFR"]
# # shap_values = [1.15, 0.6, 0.4, 0.32, 0.29, 0.24, 0.21, 0.21]
# #
# # # 创建图形
# # fig, ax = plt.subplots(figsize=(8, 5))
# #
# # # 绘制水平条形图（红色）
# # bars = ax.barh(features, shap_values, color="red", edgecolor="black", linewidth=2)
# #
# # # 设置坐标轴标签
# # ax.set_xlabel("SHAP值", fontsize=14, fontweight='bold')
# # ax.set_ylabel("特征", fontsize=14, fontweight='bold')
# #
# # # 坐标轴刻度线加粗
# # ax.tick_params(axis='x', labelsize=12, width=2)
# # ax.tick_params(axis='y', labelsize=12, width=2)
# #
# # # 刻度数字加粗
# # ax.set_xticklabels(ax.get_xticks(), fontweight='bold')
# # ax.set_yticklabels(features, fontweight='bold')
# #
# # # 坐标轴边框加粗
# # for spine in ax.spines.values():
# #     spine.set_linewidth(2)
# #
# # # 反转 y 轴顺序（让 PS 在最上面）
# # ax.invert_yaxis()
# #
# # # 显示数值标签（限制在图内）
# # for bar, value in zip(bars, shap_values):
# #     ax.text(value - 0.05,  # 向左移一点，避免超出边框
# #             bar.get_y() + bar.get_height()/2,
# #             f"{value:.2f}",
# #             va='center', ha='right', fontsize=12, fontweight='bold', color='black')
# #
# # plt.tight_layout()
# # plt.show()
# import matplotlib.pyplot as plt
# from matplotlib import rcParams
# import numpy as np
#
# # 解决中文乱码
# rcParams['font.sans-serif'] = ['SimHei']
# rcParams['axes.unicode_minus'] = False
#
# # 数据
# features = ["PS", "QEFR", "SIR", "PP", "TCT", "CIV", "CXR", "CAFR"]
# shap_values = [1.15, 0.6, 0.4, 0.32, 0.29, 0.24, 0.21, 0.21]
#
# # 创建图形
# fig, ax = plt.subplots(figsize=(8, 5))
#
# # 绘制水平条形图（粉红色）
# bars = ax.barh(features, shap_values, color="#FD0050", edgecolor="black", linewidth=2)
#
# # 设置坐标轴标签
# ax.set_xlabel("SHAP值", fontsize=14, fontweight='bold')
# ax.set_ylabel("特征", fontsize=14, fontweight='bold')
#
# # 坐标轴刻度线加粗
# ax.tick_params(axis='x', labelsize=12, width=2)
# ax.tick_params(axis='y', labelsize=12, width=2)
#
# # 刻度数字加粗并保留一位小数
# ax.set_xticks(np.round(ax.get_xticks(), 1))
# ax.set_xticklabels([f"{x:.1f}" for x in ax.get_xticks()], fontweight='bold')
# ax.set_yticklabels(features, fontweight='bold')
#
# # 坐标轴边框加粗
# for spine in ax.spines.values():
#     spine.set_linewidth(2)
#
# # 反转 y 轴顺序（让 PS 在最上面）
# ax.invert_yaxis()
#
# # 获取最大值，用于控制标签位置
# max_val = max(shap_values)
#
# # 显示数值标签（在条形图右侧，且在边框内）
# for bar, value in zip(bars, shap_values):
#     ax.text(value + (max_val * 0.02),  # 稍微右移，但不超出边框
#             bar.get_y() + bar.get_height()/2,
#             f"{value:.2f}",
#             va='center', ha='left', fontsize=12, fontweight='bold', color='black')
#
# # 调整x轴范围，留出标签空间
# ax.set_xlim(0, max_val * 1.15)
#
# plt.tight_layout()
# plt.show()
import matplotlib.pyplot as plt
from matplotlib import rcParams
import numpy as np

# 解决中文乱码
rcParams['font.sans-serif'] = ['SimHei']
rcParams['axes.unicode_minus'] = False

# 数据
features = ["PS", "QEFR", "SIR", "PP", "TCT", "CIV", "CXR", "CAFR"]
shap_values = [1.15, 0.6, 0.4, 0.32, 0.29, 0.24, 0.21, 0.21]

# 创建图形
fig, ax = plt.subplots(figsize=(8, 5))

# 绘制水平条形图（#FD0050）
bars = ax.barh(features, shap_values, color="#FD0050", edgecolor="black", linewidth=2)

# 设置坐标轴标签（加粗）
ax.set_xlabel("SHAP值", fontsize=14, fontweight='bold')
ax.set_ylabel("特征", fontsize=14, fontweight='bold')

# 坐标轴刻度线加粗 + 刻度朝内
ax.tick_params(axis='x', labelsize=12, width=2, direction='in')
ax.tick_params(axis='y', labelsize=12, width=2, direction='in')

# 刻度数字加粗并保留一位小数
ax.set_xticks(np.round(ax.get_xticks(), 1))
ax.set_xticklabels([f"{x:.1f}" for x in ax.get_xticks()], fontweight='bold')
ax.set_yticklabels(features, fontweight='bold')

# 坐标轴边框加粗
for spine in ax.spines.values():
    spine.set_linewidth(2)

# 反转 y 轴顺序（让 PS 在最上面）
ax.invert_yaxis()

# 获取最大值，用于控制标签位置
max_val = max(shap_values)

# 显示数值标签（在条形图右侧，且在边框内）
for bar, value in zip(bars, shap_values):
    ax.text(value + (max_val * 0.02),  # 稍微右移，但不超出边框
            bar.get_y() + bar.get_height()/2,
            f"{value:.2f}",
            va='center', ha='left', fontsize=12, fontweight='bold', color='black')

# 调整x轴范围，留出标签空间
ax.set_xlim(0, max_val * 1.15)

plt.tight_layout()
plt.show()
