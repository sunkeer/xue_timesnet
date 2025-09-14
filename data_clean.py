# import pandas as pd
#
# # 读取CSV文件时指定编码方式
# file_path = 'data1.csv'  # 请替换为你的CSV文件路径
# df = pd.read_csv(file_path, encoding='ISO-8859-1')  # 你可以根据需要修改编码方式
#
# # 根据'CG_LT_GL_GL04_Tie_V'列去重，删除重复的整行数据
# df_cleaned = df.drop_duplicates(subset=['CG_LT_GL_GL04_Tie_V'], keep='first')
#
# # 保存清洗后的数据到新的CSV文件
# output_file_path = 'cleaned_data.csv'  # 输出清洗后的CSV文件路径
# df_cleaned.to_csv(output_file_path, index=False, encoding='ISO-8859-1')
#
# print(f"数据清洗完成，结果已保存到 {output_file_path}")

import pandas as pd

# 读取CSV文件时指定编码方式
file_path = 'data1.csv'  # 请替换为你的CSV文件路径
df = pd.read_csv(file_path, encoding='ISO-8859-1')  # 你可以根据需要修改编码方式

# 去除连续出现的重复数据
df_cleaned = df[df['CG_LT_GL_GL04_Tie_V'] != df['CG_LT_GL_GL04_Tie_V'].shift()]

# 保存清洗后的数据到新的CSV文件
output_file_path = 'cleaned_data.csv'  # 输出清洗后的CSV文件路径
df_cleaned.to_csv(output_file_path, index=False, encoding='ISO-8859-1')

print(f"数据清洗完成，结果已保存到 {output_file_path}")
