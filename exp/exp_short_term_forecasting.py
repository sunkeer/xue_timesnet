from data_provider.data_factory import data_provider
from data_provider.m4 import M4Meta
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, visual
from utils.losses import mape_loss, mase_loss, smape_loss
from utils.m4_summary import M4Summary
import torch

import torch.nn as nn
from torch import optim
import os
import matplotlib.pyplot as plt
# import seaborn as sns
import time
import warnings
import numpy as np
import pandas
from utils.metrics import metric
from utils.dtw_metric import dtw, accelerated_dtw
plt.rcParams['font.family'] = 'SimHei'  # 使用黑体
warnings.filterwarnings('ignore')
class HuberLoss(nn.Module):
    def __init__(self, delta=1.0):
        super(HuberLoss, self).__init__()
        self.delta = delta

    def forward(self, y_pred, y_true):
        error = y_pred - y_true
        abs_error = torch.abs(error)
        quadratic_part = torch.minimum(abs_error, torch.tensor(self.delta).to(y_pred.device))
        linear_part = abs_error - quadratic_part
        loss = 0.5 * quadratic_part ** 2 + self.delta * linear_part
        return loss.mean()

class Exp_Short_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        super(Exp_Short_Term_Forecast, self).__init__(args)

    def _build_model(self):

        model = self.model_dict[self.args.model].Model(self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self, loss_name='MSE'):
        if loss_name == 'MSE':
            return nn.MSELoss()
        elif loss_name == 'MAPE':
            return mape_loss()
        elif loss_name == 'MASE':
            return mase_loss()
        elif loss_name == 'SMAPE':
            return smape_loss()
        elif loss_name == 'huber':
            # from keras.losses import Huber
            return HuberLoss()

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion(self.args.loss)
        mse = nn.MSELoss()
        
        # 记录训练和验证损失
        train_losses = []
        val_losses = []
        test_losses = []

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)

                batch_y = batch_y.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # print("dec_inp!!!!!!!!!!!!!!!!!")
                # print(dec_inp)
                outputs = self.model(batch_x, None, dec_inp, None).to(self.device)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                batch_y_mark = batch_y_mark[:, -self.args.pred_len:, f_dim:].to(self.device)
                # loss_value = criterion(batch_x, self.args.frequency_map, outputs, batch_y, batch_y_mark)
                # 如果是 m4 数据，使用 frequency_map
                if self.args.data == 'm4':
                    loss_value = criterion(batch_x, self.args.frequency_map, outputs, batch_y, batch_y_mark)
                else:
                    # loss_value = criterion(batch_x, outputs, batch_y, batch_y_mark)

                    loss_value = criterion(outputs, batch_y)
                # loss_sharpness = mse((outputs[:, 1:, :] - outputs[:, :-1, :]), (batch_y[:, 1:, :] - batch_y[:, :-1, :]))
                loss = loss_value  # + loss_sharpness * 1e-5
                train_loss.append(loss.item())
                # train_loss.append(loss.numpy())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                loss.backward()
                model_optim.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            vali_loss = self.vali(train_loader, vali_loader, criterion)
            test_loss = vali_loss
            
            # 记录每个epoch的损失值
            train_losses.append(train_loss)
            val_losses.append(vali_loss)
            test_losses.append(test_loss)
            
            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            adjust_learning_rate(model_optim, epoch + 1, self.args)
        
        # 保存损失曲线
        plt.figure(figsize=(12, 8))
        plt.plot(train_losses, label='Train Loss')
        plt.plot(val_losses, label='Validation Loss')
        plt.title('训练和验证损失曲线')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(path, 'loss_curve.png'))
        plt.close()
        
        # 保存损失数据
        np.save(os.path.join(path, 'train_losses.npy'), np.array(train_losses))
        np.save(os.path.join(path, 'val_losses.npy'), np.array(val_losses))
        np.save(os.path.join(path, 'test_losses.npy'), np.array(test_losses))

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        return self.model

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                pred = outputs.detach().cpu()
                true = batch_y.detach().cpu()

                loss = criterion(pred, true)

                total_loss.append(loss)
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/common' + setting, 'checkpoint.pth')))

        preds = []
        trues = []
        inputs = []  # 记录输入数据，用于绘制完整序列
        
        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, :]
                batch_y = batch_y[:, -self.args.pred_len:, :].to(self.device)
                
                # 保存输入数据
                input_data = batch_x.detach().cpu().numpy()
                inputs.append(input_data)
                
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()
                if test_data.scale and self.args.inverse:
                    shape = batch_y.shape
                    if outputs.shape[-1] != batch_y.shape[-1]:
                        outputs = np.tile(outputs, [1, 1, int(batch_y.shape[-1] / outputs.shape[-1])])
                    outputs = test_data.inverse_transform(outputs.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    batch_y = test_data.inverse_transform(batch_y.reshape(shape[0] * shape[1], -1)).reshape(shape)

                outputs = outputs[:, :, f_dim:]
                batch_y = batch_y[:, :, f_dim:]

                pred = outputs
                true = batch_y

                preds.append(pred)
                trues.append(true)
                
                # 每个batch都生成一些样本的预测可视化
                if i % 20 == 0:
                    input = batch_x.detach().cpu().numpy()
                    if test_data.scale and self.args.inverse:
                        shape = input.shape
                        input = test_data.inverse_transform(input.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    
                    # 对每个批次的前几个样本进行可视化
                    for sample_idx in range(min(3, input.shape[0])):  # 每个批次最多展示3个样本
                        gt = np.concatenate((input[sample_idx, :, -1], true[sample_idx, :, -1]), axis=0)
                        pd = np.concatenate((input[sample_idx, :, -1], pred[sample_idx, :, -1]), axis=0)
                        
                        # 绘制输入序列+真实值与输入序列+预测值的对比图
                        plt.figure(figsize=(15, 8))
                        
                        # 标记输入和预测部分的分界线
                        input_len = input.shape[1]
                        
                        plt.plot(gt, label="True Values", color='blue', linewidth=2)
                        plt.plot(pd, label="Predicted", color='red', linestyle='--', linewidth=2)
                        
                        # 添加分隔线和阴影区域
                        plt.axvline(x=input_len-1, color='green', linestyle='--', label='Input End')
                        plt.axvspan(input_len-1, len(gt)-1, alpha=0.2, color='gray', label='Prediction Zone')
                        
                        plt.title(f"预测结果对比 (Batch {i}, Sample {sample_idx})")
                        plt.xlabel('时间步')
                        plt.ylabel('值')
                        plt.legend(loc='best')
                        plt.grid(True)
                        plt.tight_layout()
                        plt.savefig(os.path.join(folder_path, f'batch{i}_sample{sample_idx}_prediction.png'))
                        plt.close()

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        inputs = np.concatenate(inputs, axis=0)
        
        print('test shape:', preds.shape, trues.shape)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        inputs = inputs.reshape(-1, inputs.shape[-2], inputs.shape[-1])
        
        print('test shape:', preds.shape, trues.shape)

        # result save
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        # dtw calculation
        if self.args.use_dtw:
            dtw_list = []
            manhattan_distance = lambda x, y: np.abs(x - y)
            for i in range(preds.shape[0]):
                x = preds[i].reshape(-1, 1)
                y = trues[i].reshape(-1, 1)
                if i % 100 == 0:
                    print("calculating dtw iter:", i)
                d, _, _, _ = accelerated_dtw(x, y, dist=manhattan_distance)
                dtw_list.append(d)
            dtw = np.array(dtw_list).mean()
        else:
            dtw = 'Not calculated'

        mae, mse, rmse, mape, mspe, r= metric(preds, trues)
        print('mse:{}, mae:{}, r:{}, mape:{}'.format(mse, mae, r, mape))
        
        # 将结果保存到指定文件
        result_file = "result_short_term_forecast.txt"
        f = open(result_file, 'a')
        f.write(setting + "  \n")
        f.write('mse:{}, mae:{}, dtw:{}, rmse:{}, mape:{}, mspe:{}, R^2:{}\n'.format(mse, mae, dtw, rmse, mape, mspe, r))
        f.write('\n')
        f.close()
        
        # # 创建汇总结果可视化
        # # 1. 预测误差分布图
        # plt.figure(figsize=(12, 10))
        #
        # # 计算误差
        # errors = np.mean(np.abs(preds - trues), axis=(1, 2))
        #
        # plt.subplot(2, 2, 1)
        # plt.hist(errors, bins=50, color='blue', alpha=0.7)
        # plt.title('预测误差分布')
        # plt.xlabel('平均绝对误差')
        # plt.ylabel('频率')
        # plt.grid(True)
        #
        # # 2. 最佳和最差预测样本
        # best_idx = np.argmin(errors)
        # worst_idx = np.argmax(errors)
        #
        # # 最佳样本可视化
        # plt.subplot(2, 2, 2)
        # best_input = inputs[best_idx, :, -1]
        # best_true = trues[best_idx, :, -1]
        # best_pred = preds[best_idx, :, -1]
        #
        # best_combined_true = np.concatenate([best_input, best_true])
        # best_combined_pred = np.concatenate([best_input, best_pred])
        #
        # plt.plot(best_combined_true, label='真实值', color='blue', linewidth=2)
        # plt.plot(best_combined_pred, label='预测值', color='red', linestyle='--', linewidth=2)
        # plt.axvline(x=len(best_input), color='green', linestyle='--')
        # plt.axvspan(len(best_input), len(best_combined_true), alpha=0.2, color='gray')
        # plt.title('最佳预测样本 (MAE={:.4f})'.format(errors[best_idx]))
        # plt.legend()
        # plt.grid(True)
        #
        # # 最差样本可视化
        # plt.subplot(2, 2, 3)
        # worst_input = inputs[worst_idx, :, -1]
        # worst_true = trues[worst_idx, :, -1]
        # worst_pred = preds[worst_idx, :, -1]
        #
        # worst_combined_true = np.concatenate([worst_input, worst_true])
        # worst_combined_pred = np.concatenate([worst_input, worst_pred])
        #
        # plt.plot(worst_combined_true, label='真实值', color='blue', linewidth=2)
        # plt.plot(worst_combined_pred, label='预测值', color='red', linestyle='--', linewidth=2)
        # plt.axvline(x=len(worst_input), color='green', linestyle='--')
        # plt.axvspan(len(worst_input), len(worst_combined_true), alpha=0.2, color='gray')
        # plt.title('最差预测样本 (MAE={:.4f})'.format(errors[worst_idx]))
        # plt.legend()
        # plt.grid(True)
        #
        # # 整体预测性能指标
        # plt.subplot(2, 2, 4)
        # metrics = [mae, rmse, mape]
        # metric_names = ['MAE', 'RMSE', 'MAPE']
        # colors = ['blue', 'orange', 'green']
        #
        # plt.bar(metric_names, metrics, color=colors)
        # plt.title('预测性能指标')
        # plt.grid(axis='y')
        #
        # plt.tight_layout()
        # plt.savefig(os.path.join(folder_path, 'prediction_summary.png'))
        # plt.close()

        # 1. 预测误差分布图
        plt.figure(figsize=(12, 10))
        errors = np.mean(np.abs(preds - trues), axis=(1, 2))
        plt.hist(errors, bins=50, color='blue', alpha=0.7)
        plt.title('预测误差分布')
        plt.xlabel('平均绝对误差')
        plt.ylabel('频率')
        plt.grid(True)
        plt.savefig(os.path.join(folder_path, 'error_distribution.png'))
        plt.close()

        # 2. 最佳预测样本
        best_idx = np.argmin(errors)
        plt.figure(figsize=(12, 10))
        best_input = inputs[best_idx, :, -1]
        best_true = trues[best_idx, :, -1]
        best_pred = preds[best_idx, :, -1]
        best_combined_true = np.concatenate([best_input, best_true])
        best_combined_pred = np.concatenate([best_input, best_pred])

        plt.plot(best_combined_true, label='真实值', color='blue', linewidth=2)
        plt.plot(best_combined_pred, label='预测值', color='red', linestyle='--', linewidth=2)
        plt.axvline(x=len(best_input)-1, color='green', linestyle='--', label='Input End')
        plt.axvspan(len(best_input)-1, len(best_combined_true)-1, alpha=0.2, color='gray', label='Prediction Zone')
        plt.title('最佳预测样本 (MAE={:.4f})'.format(errors[best_idx]))
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(folder_path, 'best_prediction_sample.png'))
        plt.close()


        bad_idx = np.argsort(errors)[-12:]

        # 输出这些索引
        print("坏坏坏！！！！！！！！！！！！！！！")
        print(bad_idx)

        # 3. 最差预测样本
        worst_idx = np.argmax(errors)

        plt.figure(figsize=(12, 10))
        worst_input = inputs[worst_idx, :, -1]
        worst_true = trues[worst_idx, :, -1]
        worst_pred = preds[worst_idx, :, -1]
        worst_combined_true = np.concatenate([worst_input, worst_true])
        worst_combined_pred = np.concatenate([worst_input, worst_pred])

        plt.plot(worst_combined_true, label='真实值', color='blue', linewidth=2)
        plt.plot(worst_combined_pred, label='预测值', color='red', linestyle='--', linewidth=2)
        plt.axvline(x=len(worst_input)-1, color='green', linestyle='--', label='Input End')
        plt.axvspan(len(worst_input)-1, len(worst_combined_true)-1, alpha=0.2, color='gray', label='Prediction Zone')

        plt.title('最差预测样本 (MAE={:.4f})'.format(errors[worst_idx]))
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(folder_path, 'worst_prediction_sample.png'))
        plt.close()

        # 4. 整体预测性能指标
        plt.figure(figsize=(12, 10))
        metrics = [mae, rmse, mape, r]
        metric_names = ['MAE', 'RMSE', 'MAPE', 'R^2']
        colors = ['blue', 'orange', 'green', 'pink']

        plt.bar(metric_names, metrics, color=colors)
        plt.title('预测性能指标')
        plt.grid(axis='y')
        plt.savefig(os.path.join(folder_path, 'performance_metrics.png'))
        plt.close()


        # 保存原始数据
        np.save(folder_path + 'metrics.npy', np.array([mae, mse, rmse, mape, mspe]))
        np.save(folder_path + 'pred.npy', preds)
        np.save(folder_path + 'true.npy', trues)
        np.save(folder_path + 'input.npy', inputs)

        return



    # def vali(self, train_loader, vali_loader, criterion):
    #     x, _ = train_loader.dataset.last_insample_window()
    #     y = vali_loader.dataset.timeseries
    #     x = torch.tensor(x, dtype=torch.float32).to(self.device)
    #     x = x.unsqueeze(-1)
    #
    #     self.model.eval()
    #     with torch.no_grad():
    #         # decoder input
    #         B, _, C = x.shape
    #         dec_inp = torch.zeros((B, self.args.pred_len, C)).float().to(self.device)
    #         dec_inp = torch.cat([x[:, -self.args.label_len:, :], dec_inp], dim=1).float()
    #         # encoder - decoder
    #         outputs = torch.zeros((B, self.args.pred_len, C)).float()  # .to(self.device)
    #         id_list = np.arange(0, B, 500)  # validation set size
    #         id_list = np.append(id_list, B)
    #         for i in range(len(id_list) - 1):
    #             outputs[id_list[i]:id_list[i + 1], :, :] = self.model(x[id_list[i]:id_list[i + 1]], None,
    #                                                                   dec_inp[id_list[i]:id_list[i + 1]],
    #                                                                   None).detach().cpu()
    #         f_dim = -1 if self.args.features == 'MS' else 0
    #         outputs = outputs[:, -self.args.pred_len:, f_dim:]
    #         pred = outputs
    #         true = torch.from_numpy(np.array(y))
    #         batch_y_mark = torch.ones(true.shape)
    #
    #         loss = criterion(x.detach().cpu()[:, :, 0], self.args.frequency_map, pred[:, :, 0], true, batch_y_mark)
    #
    #     self.model.train()
    #     return loss
    #
    # def test(self, setting, test=0):
    #     _, train_loader = self._get_data(flag='train')
    #     _, test_loader = self._get_data(flag='test')
    #     x, _ = train_loader.dataset.last_insample_window()
    #     y = test_loader.dataset.timeseries
    #     x = torch.tensor(x, dtype=torch.float32).to(self.device)
    #     x = x.unsqueeze(-1)
    #
    #     if test:
    #         print('loading model')
    #         self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth')))
    #
    #     folder_path = './test_results/' + setting + '/'
    #     if not os.path.exists(folder_path):
    #         os.makedirs(folder_path)
    #
    #     self.model.eval()
    #     with torch.no_grad():
    #         B, _, C = x.shape
    #         dec_inp = torch.zeros((B, self.args.pred_len, C)).float().to(self.device)
    #         dec_inp = torch.cat([x[:, -self.args.label_len:, :], dec_inp], dim=1).float()
    #         # encoder - decoder
    #         outputs = torch.zeros((B, self.args.pred_len, C)).float().to(self.device)
    #         id_list = np.arange(0, B, 1)
    #         id_list = np.append(id_list, B)
    #         for i in range(len(id_list) - 1):
    #             outputs[id_list[i]:id_list[i + 1], :, :] = self.model(x[id_list[i]:id_list[i + 1]], None,
    #                                                                   dec_inp[id_list[i]:id_list[i + 1]], None)
    #
    #             if id_list[i] % 1000 == 0:
    #                 print(id_list[i])
    #
    #         f_dim = -1 if self.args.features == 'MS' else 0
    #         outputs = outputs[:, -self.args.pred_len:, f_dim:]
    #         outputs = outputs.detach().cpu().numpy()
    #
    #         preds = outputs
    #         trues = y
    #         x = x.detach().cpu().numpy()
    #
    #         for i in range(0, preds.shape[0], preds.shape[0] // 10):
    #             gt = np.concatenate((x[i, :, 0], trues[i]), axis=0)
    #             pd = np.concatenate((x[i, :, 0], preds[i, :, 0]), axis=0)
    #             visual(gt, pd, os.path.join(folder_path, str(i) + '.pdf'))
    #
    #     print('test shape:', preds.shape)
    #
    #     # result save
    #     folder_path = './m4_results/' + self.args.model + '/'
    #     if not os.path.exists(folder_path):
    #         os.makedirs(folder_path)
    #
    #     forecasts_df = pandas.DataFrame(preds[:, :, 0], columns=[f'V{i + 1}' for i in range(self.args.pred_len)])
    #     forecasts_df.index = test_loader.dataset.ids[:preds.shape[0]]
    #     forecasts_df.index.name = 'id'
    #     forecasts_df.set_index(forecasts_df.columns[0], inplace=True)
    #     forecasts_df.to_csv(folder_path + self.args.seasonal_patterns + '_forecast.csv')
    #
    #     print(self.args.model)
    #     file_path = './m4_results/' + self.args.model + '/'
    #     if 'Weekly_forecast.csv' in os.listdir(file_path) \
    #             and 'Monthly_forecast.csv' in os.listdir(file_path) \
    #             and 'Yearly_forecast.csv' in os.listdir(file_path) \
    #             and 'Daily_forecast.csv' in os.listdir(file_path) \
    #             and 'Hourly_forecast.csv' in os.listdir(file_path) \
    #             and 'Quarterly_forecast.csv' in os.listdir(file_path):
    #         m4_summary = M4Summary(file_path, self.args.root_path)
    #         # m4_forecast.set_index(m4_winner_forecast.columns[0], inplace=True)
    #         smape_results, owa_results, mape, mase = m4_summary.evaluate()
    #         print('smape:', smape_results)
    #         print('mape:', mape)
    #         print('mase:', mase)
    #         print('owa:', owa_results)
    #     else:
    #         print('After all 6 tasks are finished, you can calculate the averaged index')
    #     return
