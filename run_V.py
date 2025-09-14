import argparse
import os
import torch
import torch.backends
from exp.exp_short_term_forecasting import Exp_Short_Term_Forecast  # 使用短期预测任务
from utils.print_args import print_args
import random
import numpy as np

if __name__ == '__main__':
    # 设置随机种子，保证实验可复现
    fix_seed = 2021
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)

    # 配置解析器
    parser = argparse.ArgumentParser(description='TimesNet')

    # 基本配置
    parser.add_argument('--task_name', type=str, required=True, default='short_term_forecast',
                        help='任务名称，选项：[long_term_forecast, short_term_forecast, imputation, classification, anomaly_detection]')
    parser.add_argument('--is_training', type=int, required=True, default=1, help='是否训练')
    parser.add_argument('--model_id', type=str, required=True, default='test', help='模型ID')
    parser.add_argument('--model', type=str, required=True, default='Transformer',
                        help='模型名称，选项: [Autoformer, Transformer, TimesNet]')
    parser.add_argument('--seasonal_patterns', type=str, default='daily', help='subset for M4')
    parser.add_argument('--inverse', action='store_true', help='inverse output data', default=True)
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--activation', type=str, default='gelu', help='activation')

    # 数据加载配置
    parser.add_argument('--data', type=str, required=True, default='custom', help='自定义数据集')
    parser.add_argument('--root_path', type=str, default='./data/', help='数据文件的根路径')
    parser.add_argument('--data_path', type=str, default='cleaned_data.csv', help='数据文件路径')
    parser.add_argument('--features', type=str, default='MS',
                        help='预测任务，选项：[M, S, MS]; M:多变量预测多变量，S:单变 量预测单变量，MS:多变量预测单变量')
    parser.add_argument('--target', type=str, default='IV', help='目标特征')
    parser.add_argument('--freq', type=str, default='h', help='时间特征编码，选项：[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly]')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/common/', help='保存模型的路径')
    # ./checkpoints/Pearson/   ./checkpoints/mutual/   ./checkpoints/common/
    # 预测任务配置
    parser.add_argument('--seq_len', type=int, default=48, help='输入序列长度')
    parser.add_argument('--label_len', type=int, default=48, help='起始标签长度')
    parser.add_argument('--pred_len', type=int, default=1, help='预测序列长度')

    # 模型定义
    parser.add_argument('--top_k', type=int, default=5, help='TimesBlock中的top_k')
    parser.add_argument('--num_kernels', type=int, default=6, help='Inception模块中的卷积核数量')
    parser.add_argument('--enc_in', type=int, default=15, help='编码器输入大小')  # change
    parser.add_argument('--dec_in', type=int, default=15, help='解码器输入大小')  # change
    parser.add_argument('--c_out', type=int, default=1, help='输出特征大小')
    parser.add_argument('--d_model', type=int, default=16, help='模型的维度')
    parser.add_argument('--n_heads', type=int, default=8, help='注意力头数')
    parser.add_argument('--e_layers', type=int, default=2, help='编码器层数')
    parser.add_argument('--d_layers', type=int, default=1, help='解码器层数')
    parser.add_argument('--d_ff', type=int, default=32, help='前馈神经网络的维度')
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout比例')
    parser.add_argument('--embed', type=str, default='timeF', help='时间特征编码方式')

    # 优化配置
    parser.add_argument('--num_workers', type=int, default=10, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=1, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=10, help='train epochs')  # 10
    parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')
    parser.add_argument('--patience', type=int, default=3, help='early stopping patience') # 3  8
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
    parser.add_argument('--des', type=str, default='test', help='exp description')
    parser.add_argument('--loss', type=str, default='huber', help='loss function')  # MSE  huber
    parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)

    # GPU 配置
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--gpu_type', type=str, default='cuda', help='gpu type')  # cuda or mps
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='0', help='device ids of multile gpus')
    # de-stationary projector params
    parser.add_argument('--p_hidden_dims', type=int, nargs='+', default=[128, 128],
                        help='hidden layer dimensions of projector (List)')
    parser.add_argument('--p_hidden_layers', type=int, default=2, help='number of hidden layers in projector')

    # metrics (dtw)
    parser.add_argument('--use_dtw', type=bool, default=False,
                        help='the controller of using dtw metric (dtw is time consuming, not suggested unless necessary)')

    # Augmentation
    parser.add_argument('--augmentation_ratio', type=int, default=0, help="How many times to augment")
    parser.add_argument('--seed', type=int, default=2, help="Randomization seed")
    parser.add_argument('--jitter', default=False, action="store_true", help="Jitter preset augmentation")
    parser.add_argument('--scaling', default=False, action="store_true", help="Scaling preset augmentation")
    parser.add_argument('--permutation', default=False, action="store_true",
                        help="Equal Length Permutation preset augmentation")
    parser.add_argument('--randompermutation', default=False, action="store_true",
                        help="Random Length Permutation preset augmentation")
    parser.add_argument('--magwarp', default=False, action="store_true", help="Magnitude warp preset augmentation")
    parser.add_argument('--timewarp', default=False, action="store_true", help="Time warp preset augmentation")
    parser.add_argument('--windowslice', default=False, action="store_true", help="Window slice preset augmentation")
    parser.add_argument('--windowwarp', default=False, action="store_true", help="Window warp preset augmentation")
    parser.add_argument('--rotation', default=False, action="store_true", help="Rotation preset augmentation")
    parser.add_argument('--spawner', default=False, action="store_true", help="SPAWNER preset augmentation")
    parser.add_argument('--dtwwarp', default=False, action="store_true", help="DTW warp preset augmentation")
    parser.add_argument('--shapedtwwarp', default=False, action="store_true", help="Shape DTW warp preset augmentation")
    parser.add_argument('--wdba', default=False, action="store_true", help="Weighted DBA preset augmentation")
    parser.add_argument('--discdtw', default=False, action="store_true",
                        help="Discrimitive DTW warp preset augmentation")
    parser.add_argument('--discsdtw', default=False, action="store_true",
                        help="Discrimitive shapeDTW warp preset augmentation")
    parser.add_argument('--extra_tag', type=str, default="", help="Anything extra")

    # TimeXer
    parser.add_argument('--patch_len', type=int, default=16, help='patch length')

    args = parser.parse_args()

    # 判断是否使用GPU
    if torch.cuda.is_available() and args.use_gpu:
        args.device = torch.device('cuda:{}'.format(args.gpu))
        print('Using GPU')
    else:
        args.device = torch.device("cpu")
        print('Using CPU')

    # 打印配置
    print('Args in experiment:')
    print_args(args)

    # 设置实验类型
    if args.task_name == 'short_term_forecast':
        Exp = Exp_Short_Term_Forecast  # 使用短期预测任务
    else:
        Exp = Exp_Short_Term_Forecast  # 默认使用短期预测任务

    # 开始训练和测试
    if args.is_training:
        for ii in range(args.itr):
            exp = Exp(args)  # 设置实验
            setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_topk{}_{}'.format(
                args.task_name,
                args.model_id,
                args.model,
                args.data,
                args.features,
                args.seq_len,
                args.label_len,
                args.pred_len,
                args.d_model,
                args.n_heads,
                args.e_layers,
                args.d_layers,
                args.d_ff,
                args.top_k,
                ii)

            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
            exp.train(setting)

            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            exp.test(setting)
    else:
        exp = Exp(args)  # 设置实验
        setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_topk{}_{}'.format(
            args.task_name,
            args.model_id,
            args.model,
            args.data,
            args.features,
            args.seq_len,
            args.label_len,
            args.pred_len,
            args.d_model,
            args.n_heads,
            args.e_layers,
            args.d_layers,
            args.d_ff,
            args.top_k,
            ii)

        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test(setting)
