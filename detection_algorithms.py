import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

class AnomalyDetector:
    """
    综合异常检测器，结合统计方法和机器学习方法
    """
    
    def __init__(self, window_size=100, contamination=0.1, z_threshold=3.0):
        """
        初始化异常检测器
        
        Args:
            window_size: 滑动窗口大小
            contamination: 孤立森林的异常比例（0.01-0.5）
            z_threshold: 标准差法的阈值（通常为2-4）
        """
        self.window_size = window_size
        self.contamination = contamination
        self.z_threshold = z_threshold
        self.scaler = StandardScaler()
        
    def detect_statistical_anomalies(self, data, method='zscore'):
        """
        统计方法异常检测
        
        Args:
            data: 数据序列
            method: 检测方法 ('zscore', 'iqr', 'modified_zscore')
        
        Returns:
            异常点索引列表
        """
        if len(data) < 3:
            return []
        
        data = np.array(data)
        anomalies = []
        
        if method == 'zscore':
            # Z-Score方法
            mean = np.mean(data)
            std = np.std(data)
            if std > 0:
                z_scores = np.abs((data - mean) / std)
                anomalies = np.where(z_scores > self.z_threshold)[0].tolist()
        
        elif method == 'modified_zscore':
            # 修正Z-Score方法（基于中位数）
            median = np.median(data)
            mad = np.median(np.abs(data - median))
            if mad > 0:
                modified_z_scores = 0.6745 * (data - median) / mad
                anomalies = np.where(np.abs(modified_z_scores) > self.z_threshold)[0].tolist()
        
        elif method == 'iqr':
            # 四分位数方法
            Q1 = np.percentile(data, 25)
            Q3 = np.percentile(data, 75)
            IQR = Q3 - Q1
            if IQR > 0:
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                anomalies = np.where((data < lower_bound) | (data > upper_bound))[0].tolist()
        
        return anomalies
    
    def detect_ml_anomalies(self, data):
        """
        机器学习方法异常检测（孤立森林）
        
        Args:
            data: 数据序列
        
        Returns:
            异常点索引列表
        """
        if len(data) < 10:
            return []
        
        try:
            # 准备特征：原始值、移动平均、差分等
            data = np.array(data)
            features = []
            
            # 特征1: 原始值
            features.append(data)
            
            # 特征2: 移动平均（窗口大小为5）
            if len(data) >= 5:
                moving_avg = pd.Series(data).rolling(window=5, center=True).mean().fillna(method='bfill').fillna(method='ffill')
                features.append(moving_avg.values)
            
            # 特征3: 一阶差分
            if len(data) > 1:
                diff1 = np.diff(data, prepend=data[0])
                features.append(diff1)
            
            # 特征4: 与移动平均的偏差
            if len(data) >= 5:
                window = min(10, len(data) // 2)
                if window >= 2:
                    rolling_mean = pd.Series(data).rolling(window=window, center=True).mean().fillna(method='bfill').fillna(method='ffill')
                    deviation = data - rolling_mean.values
                    features.append(deviation)
            
            # 组合特征矩阵
            X = np.column_stack(features)
            
            # 标准化特征
            X_scaled = self.scaler.fit_transform(X)
            
            # 孤立森林检测
            clf = IsolationForest(
                contamination=self.contamination,
                random_state=42,
                n_estimators=100
            )
            
            predictions = clf.fit_predict(X_scaled)
            anomalies = np.where(predictions == -1)[0].tolist()
            
            return anomalies
            
        except Exception as e:
            print(f"机器学习异常检测失败: {e}")
            return []
    
    def sliding_window_detection(self, timestamps, values, overlap_ratio=0.5):
        """
        滑动窗口异常检测
        
        Args:
            timestamps: 时间戳列表
            values: 数值列表
            overlap_ratio: 窗口重叠比例（0-0.9）
        
        Returns:
            检测结果字典
        """
        if len(values) < self.window_size:
            # 如果数据量小于窗口大小，直接在整个序列上检测
            return self._detect_on_sequence(timestamps, values, 0)
        
        # 计算步长
        step = max(1, int(self.window_size * (1 - overlap_ratio)))
        
        # 存储所有异常点
        all_statistical_anomalies = set()
        all_ml_anomalies = set()
        window_results = []
        
        # 滑动窗口检测
        for start_idx in range(0, len(values) - self.window_size + 1, step):
            end_idx = start_idx + self.window_size
            
            window_timestamps = timestamps[start_idx:end_idx]
            window_values = values[start_idx:end_idx]
            
            # 在当前窗口检测异常
            window_result = self._detect_on_sequence(window_timestamps, window_values, start_idx)
            window_results.append(window_result)
            
            # 收集异常点（转换为全局索引）
            for idx in window_result['statistical_anomalies']:
                all_statistical_anomalies.add(start_idx + idx)
            
            for idx in window_result['ml_anomalies']:
                all_ml_anomalies.add(start_idx + idx)
        
        # 处理尾部数据（如果有剩余）
        if len(values) % step != 0:
            tail_start = len(values) - self.window_size
            if tail_start >= 0 and tail_start not in range(0, len(values) - self.window_size + 1, step):
                tail_timestamps = timestamps[tail_start:]
                tail_values = values[tail_start:]
                
                tail_result = self._detect_on_sequence(tail_timestamps, tail_values, tail_start)
                window_results.append(tail_result)
                
                for idx in tail_result['statistical_anomalies']:
                    all_statistical_anomalies.add(tail_start + idx)
                
                for idx in tail_result['ml_anomalies']:
                    all_ml_anomalies.add(tail_start + idx)
        
        # 构建最终结果
        result = {
            'timestamps': timestamps,
            'values': values,
            'statistical_anomalies': sorted(list(all_statistical_anomalies)),
            'ml_anomalies': sorted(list(all_ml_anomalies)),
            'combined_anomalies': sorted(list(all_statistical_anomalies.union(all_ml_anomalies))),
            'window_results': window_results,
            'window_size': self.window_size,
            'total_windows': len(window_results),
            'detection_summary': {
                'total_points': len(values),
                'statistical_anomaly_count': len(all_statistical_anomalies),
                'ml_anomaly_count': len(all_ml_anomalies),
                'combined_anomaly_count': len(all_statistical_anomalies.union(all_ml_anomalies)),
                'only_statistical': len(all_statistical_anomalies - all_ml_anomalies),
                'only_ml': len(all_ml_anomalies - all_statistical_anomalies),
                'both_methods': len(all_statistical_anomalies.intersection(all_ml_anomalies))
            }
        }
        
        return result
    
    def _detect_on_sequence(self, timestamps, values, global_offset=0):
        """
        在单个序列上进行异常检测
        
        Args:
            timestamps: 时间戳列表
            values: 数值列表
            global_offset: 全局偏移量
        
        Returns:
            检测结果字典
        """
        # 统计方法检测
        statistical_anomalies = self.detect_statistical_anomalies(values, method='modified_zscore')
        
        # 机器学习方法检测
        ml_anomalies = self.detect_ml_anomalies(values)
        
        # 组合结果
        combined_anomalies = sorted(list(set(statistical_anomalies + ml_anomalies)))
        
        # 计算统计信息
        if len(values) > 0:
            stats = {
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'median': float(np.median(values)),
                'min': float(np.min(values)),
                'max': float(np.max(values)),
                'q25': float(np.percentile(values, 25)),
                'q75': float(np.percentile(values, 75))
            }
        else:
            stats = {}
        
        return {
            'timestamps': timestamps,
            'values': values,
            'statistical_anomalies': statistical_anomalies,
            'ml_anomalies': ml_anomalies,
            'combined_anomalies': combined_anomalies,
            'global_offset': global_offset,
            'statistics': stats,
            'anomaly_details': self._get_anomaly_details(timestamps, values, statistical_anomalies, ml_anomalies)
        }
    
    def _get_anomaly_details(self, timestamps, values, statistical_anomalies, ml_anomalies):
        """
        获取异常点的详细信息
        """
        details = []
        
        # 统计方法检测出的异常
        for idx in statistical_anomalies:
            if idx < len(timestamps) and idx < len(values):
                details.append({
                    'index': idx,
                    'timestamp': timestamps[idx],
                    'value': float(values[idx]),
                    'detection_method': 'statistical',
                    'is_both_methods': idx in ml_anomalies
                })
        
        # 仅机器学习方法检测出的异常
        for idx in ml_anomalies:
            if idx not in statistical_anomalies and idx < len(timestamps) and idx < len(values):
                details.append({
                    'index': idx,
                    'timestamp': timestamps[idx],
                    'value': float(values[idx]),
                    'detection_method': 'ml',
                    'is_both_methods': False
                })
        
        return sorted(details, key=lambda x: x['index'])

def analyze_data_characteristics(values):
    """
    分析数据特征，为异常检测提供参数建议
    
    Args:
        values: 数值序列
    
    Returns:
        数据特征分析结果和参数建议
    """
    if len(values) < 10:
        return {
            'data_type': 'insufficient',
            'suggested_window_size': 50,
            'suggested_contamination': 0.1,
            'suggested_z_threshold': 3.0
        }
    
    values = np.array(values)
    
    # 基本统计
    mean_val = np.mean(values)
    std_val = np.std(values)
    cv = std_val / mean_val if mean_val != 0 else 0  # 变异系数
    
    # 趋势分析
    x = np.arange(len(values))
    trend = np.polyfit(x, values, 1)[0]  # 线性趋势斜率
    
    # 周期性检测（简单的自相关）
    if len(values) > 20:
        autocorr = np.correlate(values - np.mean(values), values - np.mean(values), mode='full')
        autocorr = autocorr[autocorr.size // 2:]
        autocorr = autocorr / autocorr[0]
        
        # 寻找周期
        peaks = []
        for i in range(2, min(len(autocorr), len(values) // 4)):
            if autocorr[i] > 0.3 and autocorr[i] > autocorr[i-1] and autocorr[i] > autocorr[i+1]:
                peaks.append(i)
        
        has_periodicity = len(peaks) > 0
        main_period = peaks[0] if peaks else None
    else:
        has_periodicity = False
        main_period = None
    
    # 数据类型判断
    if cv < 0.1:
        data_type = 'stable'  # 稳定型
    elif cv > 0.5:
        data_type = 'volatile'  # 波动型
    elif abs(trend) > std_val * 0.1:
        data_type = 'trending'  # 趋势型
    elif has_periodicity:
        data_type = 'periodic'  # 周期型
    else:
        data_type = 'normal'  # 正常型
    
    # 参数建议
    if data_type == 'stable':
        suggested_window_size = min(200, len(values) // 4)
        suggested_contamination = 0.05
        suggested_z_threshold = 2.5
    elif data_type == 'volatile':
        suggested_window_size = min(50, len(values) // 8)
        suggested_contamination = 0.15
        suggested_z_threshold = 3.5
    elif data_type == 'trending':
        suggested_window_size = min(100, len(values) // 6)
        suggested_contamination = 0.08
        suggested_z_threshold = 3.0
    elif data_type == 'periodic' and main_period:
        suggested_window_size = min(main_period * 3, len(values) // 4)
        suggested_contamination = 0.1
        suggested_z_threshold = 3.0
    else:
        suggested_window_size = min(100, len(values) // 5)
        suggested_contamination = 0.1
        suggested_z_threshold = 3.0
    
    # 确保窗口大小合理
    suggested_window_size = max(20, min(suggested_window_size, len(values) // 2))
    
    return {
        'data_type': data_type,
        'total_points': len(values),
        'mean': float(mean_val),
        'std': float(std_val),
        'coefficient_of_variation': float(cv),
        'trend_slope': float(trend),
        'has_periodicity': has_periodicity,
        'main_period': main_period,
        'suggested_window_size': int(suggested_window_size),
        'suggested_contamination': float(suggested_contamination),
        'suggested_z_threshold': float(suggested_z_threshold)
    }
