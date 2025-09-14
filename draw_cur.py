# Re-importing necessary libraries and loading the uploaded files
import numpy as np
import matplotlib.pyplot as plt

# timesnet
# predictions = np.load('./results/4轮inverse  _short_term_forecast_test_TimesNet_custom_ftMS_sl10_ll10_pl1_dm64_nh8_el2_dl1_df64_topk5_0/pred.npy')
# true_values = np.load('./results/4轮inverse  _short_term_forecast_test_TimesNet_custom_ftMS_sl10_ll10_pl1_dm64_nh8_el2_dl1_df64_topk5_0/true.npy')

predictions = np.load('./results/8轮inverse short_term_forecast_test_TimesNet_custom_ftMS_sl10_ll10_pl1_dm64_nh8_el2_dl1_df64_topk5_0/pred.npy')
true_values = np.load('./results/8轮inverse short_term_forecast_test_TimesNet_custom_ftMS_sl10_ll10_pl1_dm64_nh8_el2_dl1_df64_topk5_0/true.npy')

# Load the uploaded files: predictions and true values
# transformer
# predictions = np.load('./results/short_term_forecast_test_Transformer_custom_ftMS_sl10_ll10_pl1_dm64_nh8_el2_dl1_df64_topk5_0/pred.npy')
# true_values = np.load('./results/short_term_forecast_test_Transformer_custom_ftMS_sl10_ll10_pl1_dm64_nh8_el2_dl1_df64_topk5_0/true.npy')

#autoformer
# predictions = np.load('./results/short_term_forecast_test_Autoformer_custom_ftMS_sl10_ll10_pl1_dm64_nh8_el2_dl1_df64_topk5_0/pred.npy')
# true_values = np.load('./results/short_term_forecast_test_Autoformer_custom_ftMS_sl10_ll10_pl1_dm64_nh8_el2_dl1_df64_topk5_0/true.npy')

# predictions = np.load('./results/10轮huber mse=0.132 short_term_forecast_test_TimesNet_custom_ftMS_sl10_ll10_pl1_dm64_nh8_el2_dl1_df64_topk5_0/pred.npy')
# true_values = np.load('./results/10轮huber mse=0.132 short_term_forecast_test_TimesNet_custom_ftMS_sl10_ll10_pl1_dm64_nh8_el2_dl1_df64_topk5_0/true.npy')


# Plotting the true values and predicted values
plt.figure(figsize=(12, 6))

# Plot the true vs predicted values
plt.plot(true_values.flatten(), label='True Values', color='blue', alpha=0.7)
plt.plot(predictions.flatten(), label='Predicted Values', color='red', alpha=0.7)

plt.legend()
plt.title("True vs Predicted Values")
plt.xlabel("Time Steps")
plt.ylabel("Values")
plt.grid(True)
plt.show()
