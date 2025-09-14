import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
from torch.utils.data import Dataset

class Dataset_Custom(Dataset):
    def __init__(self, root_path, flag='train', size=None, features='S', data_path='data/111.csv',
                 target='V', scale=True, timeenc=0, freq='h', seasonal_patterns=None, train_ratio=0.7, val_ratio=0.2,
                 fold_idx=0, num_folds=5, use_rolling_cv=False, rolling_window_size=None):
        """
        初始化数据集类，进行数据加载和处理
        :param root_path: 数据根路径
        :param flag: 'train', 'val' 或 'test'
        :param size: 包括 seq_len, label_len, pred_len
        :param features: 使用的特征（'S' 为单一目标，'M' 为多特征）
        :param data_path: 数据文件路径
        :param target: 目标变量
        :param scale: 是否标准化
        :param timeenc: 时间特征的编码方法
        :param freq: 时间步长的频率
        :param seasonal_patterns: 是否有季节性模式
        :param train_ratio: 训练集比例
        :param val_ratio: 验证集比例
        :param fold_idx: k-fold交叉验证的当前折索引
        :param num_folds: k-fold交叉验证的总折数
        :param use_rolling_cv: 是否使用滚动窗口交叉验证
        :param rolling_window_size: 滚动窗口大小(时间步数)
        """
        self.data_path = data_path
        self.target = target
        self.features = features
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.flag = flag
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.size = size
        self.fold_idx = fold_idx
        self.num_folds = num_folds
        self.use_rolling_cv = use_rolling_cv
        self.rolling_window_size = rolling_window_size
        
        if size:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        
        self.__read_data__()
        if self.use_rolling_cv:
            self.__split_rolling_cv__()
        else:
            self.__split_kfold_cv__()

    def __read_data__(self):
        """
        读取数据，清理和标准化，添加时间特征
        """
        df = pd.read_csv(self.data_path)
        
        # 基础时间特征
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24.0)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24.0)
        
        # 添加滞后特征
        for i in range(1, 6):  # 增加到5个滞后期
            df[f'target_lag{i}'] = df[self.target].shift(i)
            
        # 添加移动平均特征
        df['target_ma3'] = df[self.target].rolling(window=3).mean()
        df['target_ma6'] = df[self.target].rolling(window=6).mean()
        df['target_ma12'] = df[self.target].rolling(window=12).mean()
        
        # 添加标准差特征
        df['target_std3'] = df[self.target].rolling(window=3).std()
        df['target_std6'] = df[self.target].rolling(window=6).std()
        
        # 添加差分特征
        df['target_diff1'] = df[self.target].diff(1)
        df['target_diff2'] = df[self.target].diff(2)
        
        # 添加工作日特征
        df['is_worktime'] = ((df['hour'] >= 9) & (df['hour'] <= 17)).astype(int)
        
        # 添加峰值特征
        df['is_peak_hour'] = ((df['hour'] >= 10) & (df['hour'] <= 14)).astype(int)
        
        # 填充NaN值 - 使用向前填充和向后填充的组合
        df = df.fillna(method='ffill').fillna(method='bfill')
        
        # 异常值处理 - 使用IQR方法
        Q1 = df[self.target].quantile(0.25)
        Q3 = df[self.target].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        df[self.target] = df[self.target].clip(lower_bound, upper_bound)
        
        # 保留所有特征，包括新添加的特征
        df_data = df.drop(columns=["hour"])

        if self.features == 'S':
            self.data_x = df_data.drop(columns=[self.target]).values
            self.data_y = df_data[self.target].values

        # 使用RobustScaler进行数据标准化
        if self.scale:
            self.scaler = RobustScaler()
            self.data_x = self.scaler.fit_transform(self.data_x)
            # 对目标变量也进行标准化
            self.target_scaler = RobustScaler()
            self.data_y = self.target_scaler.fit_transform(self.data_y.reshape(-1, 1)).squeeze()

        # 生成增强的时间特征
        self.data_stamp = self.generate_time_features(df["hour"])

    def generate_time_features(self, hour):
        """
        生成增强的时间特征
        :param hour: 时间列
        """
        df_stamp = pd.DataFrame({'hour': hour})
        df_stamp['hour_sin'] = np.sin(2 * np.pi * hour / 24.0)
        df_stamp['hour_cos'] = np.cos(2 * np.pi * hour / 24.0)
        df_stamp['is_worktime'] = ((hour >= 9) & (hour <= 17)).astype(int)
        return df_stamp

    def __getitem__(self, index):
        """
        根据索引返回输入数据和目标数据
        """
        seq_x = self.data_x[index:index + self.seq_len]
        seq_y = self.data_y[index:index + self.label_len]
        seq_x_mark = self.data_stamp[index:index + self.seq_len]
        seq_y_mark = self.data_stamp[index:index + self.label_len]
        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __split_kfold_cv__(self):
        """
        使用k-fold交叉验证方法分割数据
        """
        total_size = len(self.data_x)
        fold_size = total_size // self.num_folds
        
        # 计算当前fold的起始和结束索引
        start_idx = self.fold_idx * fold_size
        end_idx = start_idx + fold_size if self.fold_idx < self.num_folds - 1 else total_size
        
        if self.flag == 'train':
            # 训练集是除了当前fold之外的所有数据
            self.data_x = np.concatenate([
                self.data_x[:start_idx],
                self.data_x[end_idx:]
            ])
            self.data_y = np.concatenate([
                self.data_y[:start_idx],
                self.data_y[end_idx:]
            ])
            self.data_stamp = pd.concat([
                self.data_stamp[:start_idx],
                self.data_stamp[end_idx:]
            ]).reset_index(drop=True)
        elif self.flag == 'val':
            # 验证集是当前fold的前半部分
            val_split = start_idx + (fold_size // 2)
            self.data_x = self.data_x[start_idx:val_split]
            self.data_y = self.data_y[start_idx:val_split]
            self.data_stamp = self.data_stamp[start_idx:val_split].reset_index(drop=True)
        else:  # test
            # 测试集是当前fold的后半部分
            test_start = start_idx + (fold_size // 2)
            self.data_x = self.data_x[test_start:end_idx]
            self.data_y = self.data_y[test_start:end_idx]
            self.data_stamp = self.data_stamp[test_start:end_idx].reset_index(drop=True)
    
    def __split_rolling_cv__(self):
        """
        使用滚动窗口交叉验证方法分割数据
        这种方法更适合时间序列数据，因为它保持了数据的时间顺序
        """
        if not self.rolling_window_size:
            self.rolling_window_size = len(self.data_x) // self.num_folds
            
        # 计算当前窗口的起始和结束位置
        start_idx = self.fold_idx * self.rolling_window_size
        end_idx = start_idx + self.rolling_window_size
        
        if self.flag == 'train':
            # 训练集是当前窗口之前的所有数据
            self.data_x = self.data_x[max(0, start_idx - self.rolling_window_size*2):start_idx]
            self.data_y = self.data_y[max(0, start_idx - self.rolling_window_size*2):start_idx]
            self.data_stamp = self.data_stamp[max(0, start_idx - self.rolling_window_size*2):start_idx].reset_index(drop=True)
        elif self.flag == 'val':
            # 验证集是当前窗口
            self.data_x = self.data_x[start_idx:end_idx]
            self.data_y = self.data_y[start_idx:end_idx]
            self.data_stamp = self.data_stamp[start_idx:end_idx].reset_index(drop=True)
        else:  # test
            # 测试集是下一个窗口
            next_window_start = end_idx
            next_window_end = min(len(self.data_x), next_window_start + self.rolling_window_size)
            self.data_x = self.data_x[next_window_start:next_window_end]
            self.data_y = self.data_y[next_window_start:next_window_end]
            self.data_stamp = self.data_stamp[next_window_start:next_window_end].reset_index(drop=True)

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1
