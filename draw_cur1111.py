import pandas as pd
import matplotlib.pyplot as plt

# Load the data from the local Excel file
file_path = './data/generated_predictions.xlsx'  # Replace with the actual path to your Excel file
df_uploaded_data = pd.read_excel(file_path)

# Rename the columns to English for easier understanding (if necessary)
df_uploaded_data_english = df_uploaded_data.rename(columns={
    '铁水钒含量真实值': 'True Values',
    'Timesnet': 'Timesnet Predictions',
    'Autoformer': 'Autoformer Predictions',
    'Transformer': 'Transformer Predictions',
    'XGBoost': 'XGBoost Predictions',
    'RNN': 'RNN Predictions'
})

# Set the font to SimHei for Chinese characters
plt.rcParams['font.family'] = 'SimHei'


# Plot the data with Chinese labels
plt.figure(figsize=(10, 6))

# Plot true values with a solid line
plt.plot(df_uploaded_data_english['True Values'], label='真实值', color='black', linestyle='-', marker='o')

# Plot the predictions for each model
plt.plot(df_uploaded_data_english['Timesnet Predictions'], label='Timesnet预测值', color='#7CFC00', marker='o')
plt.plot(df_uploaded_data_english['Autoformer Predictions'], label='Autoformer预测值', color='red', marker='o')
plt.plot(df_uploaded_data_english['Transformer Predictions'], label='Transformer预测值', color='magenta', marker='^')
plt.plot(df_uploaded_data_english['XGBoost Predictions'], label='XGBoost预测值', color='blue', marker='v')
plt.plot(df_uploaded_data_english['RNN Predictions'], label='RNN预测值', color='yellow', marker='d')  # Grass green color

# Set plot title and labels in Chinese
plt.title('各方法预测值与真实值的对比', fontsize='12')
plt.xlabel('样本', fontsize='12')
plt.ylabel('铁水钒含量', fontsize='12')
plt.legend()

# Show the plot
plt.show()
