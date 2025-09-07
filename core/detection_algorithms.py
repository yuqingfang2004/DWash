import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from scipy import stats
from typing import List, Dict, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

class StatisticalDetector:
    """统计方法异常检测器"""
    
    def __init__(self, z_threshold: float = 3.0):
        self.z_threshold = z_threshold
    
    def detect_zscore(self, data: np.ndarray) -> List[int]:
        """Z-Score方法检测异常"""
        if len(data) < 3:
            return []
        
        mean = np.mean(data)
        std = np.std(data)
        if std == 0:
            return []
        
        z_scores = np.abs((data - mean) / std)
        anomalies = np.where(z_scores > self.z_threshold)[0].tolist()
        return anomalies
    
    def detect_modified_zscore(self, data: np.ndarray) -> List[int]:
        """修正Z-Score方法检测异常（基于中位数）"""
        if len(data) < 3:
            return []
        
        median = np.median(data)
        mad = np.median(np.abs(data - median))
        if mad == 0:
            return []
        
        modified_z_scores = 0.6745 * (data - median) / mad
        anomalies = np.where(np.abs(modified_z_scores) > self.z_threshold)[0].tolist()
        return anomalies
    
    def detect_iqr(self, data: np.ndarray, factor: float = 1.5) -> List[int]:
        """四分位数方法检测异常"""
        if len(data) < 4:
            return []
        
        Q1 = np.percentile(data, 25)
        Q3 = np.percentile(data, 75)
        IQR = Q3 - Q1
        if IQR == 0:
            return []
        
        lower_bound = Q1 - factor * IQR
        upper_bound = Q3 + factor * IQR
        anomalies = np.where((data < lower_bound) | (data > upper_bound))[0].tolist()
        return anomalies
    
    def detect_grubbs(self, data: np.ndarray, alpha: float = 0.05) -> List[int]:
        """Grubbs测试检测异常"""
        if len(data) < 3:
            return []
        
        data = np.array(data)
        anomalies = []
        
        while True:
            mean = np.mean(data)
            std = np.std(data)
            if std == 0:
                break
            
            # 计算Grubbs统计量
            z_scores = np.abs(data - mean) / std
            max_z_idx = np.argmax(z_scores)
            max_z = z_scores[max_z_idx]
            
            n = len(data)
            t_critical = stats.t.ppf(1 - alpha / (2 * n), n - 2)
            grubbs_critical = ((n - 1) / np.sqrt(n)) * np.sqrt(t_critical**2 / (n - 2 + t_critical**2))
            
            if max_z > grubbs_critical:
                anomalies.append(max_z_idx)
                data = np.delete(data, max_z_idx)
            else:
                break
        
        return anomalies

class MachineLearningDetector:
    """机器学习异常检测器"""
    
    def __init__(self, contamination: float = 0.1):
        self.contamination = contamination
        self.scaler = StandardScaler()
    
    def detect_isolation_forest(self, data: np.ndarray) -> List[int]:
        """孤立森林检测异常"""
        if len(data) < 10:
            return []
        
        try:
            # 准备特征
            features = self._prepare_features(data)
            if features.shape[1] == 0:
                return []
            
            # 标准化特征
            X_scaled = self.scaler.fit_transform(features)
            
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
            print(f"孤立森林检测失败: {e}")
            return []
    
    def detect_dbscan(self, data: np.ndarray, eps: float = 0.5, min_samples: int = 5) -> List[int]:
        """DBSCAN聚类检测异常"""
        if len(data) < min_samples * 2:
            return []
        
        try:
            # 准备特征
            features = self._prepare_features(data)
            if features.shape[1] == 0:
                return []
            
            # 标准化特征
            X_scaled = self.scaler.fit_transform(features)
            
            # DBSCAN聚类
            clustering = DBSCAN(eps=eps, min_samples=min_samples)
            labels = clustering.fit_predict(X_scaled)
            
            # 标签为-1的点被认为是异常
            anomalies = np.where(labels == -1)[0].tolist()
            return anomalies
            
        except Exception as e:
            print(f"DBSCAN检测失败: {e}")
            return []
    
    def _prepare_features(self, data: np.ndarray) -> np.ndarray:
        """准备机器学习特征"""
        features = []
        
        # 特征1: 原始值
        features.append(data)
        
        # 特征2: 移动平均（窗口大小为5）
        if len(data) >= 5:
            moving_avg = pd.Series(data).rolling(window=5, center=True).mean()
            moving_avg = moving_avg.fillna(method='bfill').fillna(method='ffill')
            features.append(moving_avg.values)
        
        # 特征3: 一阶差分
        if len(data) > 1:
            diff1 = np.diff(data, prepend=data[0])
            features.append(diff1)
        
        # 特征4: 与移动平均的偏差
        if len(data) >= 10:
            window = min(10, len(data) // 2)
            if window >= 2:
                rolling_mean = pd.Series(data).rolling(window=window, center=True).mean()
                rolling_mean = rolling_mean.fillna(method='bfill').fillna(method='ffill')
                deviation = data - rolling_mean.values
                features.append(deviation)
        
        # 特征5: 标准化值
        if len(data) >= 3:
            std_values = (data - np.mean(data)) / (np.std(data) + 1e-8)
            features.append(std_values)
        
        # 组合特征矩阵
        if features:
            return np.column_stack(features)
        else:
            return np.array([]).reshape(len(data), 0)

class HybridAnomalyDetector:
    """混合异常检测器 - 结合统计方法和机器学习方法"""
    
    def __init__(self, window_size: int = 100, contamination: float = 0.1, z_threshold: float = 3.0):
        self.window_size = window_size
        self.contamination = contamination
        self.z_threshold = z_threshold
        
        self.stat_detector = StatisticalDetector(z_threshold)
        self.ml_detector = MachineLearningDetector(contamination)
    
    def detect_anomalies(self, data: np.ndarray, method: str = 'hybrid') -> Dict:
        """综合异常检测"""
        if len(data) < 3:
            return self._empty_result()
        
        data = np.array(data)
        
        if method == 'statistical':
            return self._statistical_detection_only(data)
        elif method == 'ml':
            return self._ml_detection_only(data)
        else:
            return self._hybrid_detection(data)
    
    def sliding_window_detection(self, timestamps: List, values: List, overlap_ratio: float = 0.5) -> Dict:
        """滑动窗口异常检测"""
        if len(values) < self.window_size:
            return self._detect_on_sequence(timestamps, values, 0)
        
        step = max(1, int(self.window_size * (1 - overlap_ratio)))
        
        all_statistical_anomalies = set()
        all_ml_anomalies = set()
        window_results = []
        
        # 滑动窗口检测
        for start_idx in range(0, len(values) - self.window_size + 1, step):
            end_idx = start_idx + self.window_size
            
            window_timestamps = timestamps[start_idx:end_idx]
            window_values = values[start_idx:end_idx]
            
            window_result = self._detect_on_sequence(window_timestamps, window_values, start_idx)
            window_results.append(window_result)
            
            # 收集异常点（转换为全局索引）
            for idx in window_result['statistical_anomalies']:
                all_statistical_anomalies.add(start_idx + idx)
            
            for idx in window_result['ml_anomalies']:
                all_ml_anomalies.add(start_idx + idx)
        
        # 处理尾部数据
        if len(values) % step != 0:
            tail_start = len(values) - self.window_size
            if tail_start >= 0:
                tail_result = self._detect_on_sequence(
                    timestamps[tail_start:], values[tail_start:], tail_start
                )
                window_results.append(tail_result)
                
                for idx in tail_result['statistical_anomalies']:
                    all_statistical_anomalies.add(tail_start + idx)
                
                for idx in tail_result['ml_anomalies']:
                    all_ml_anomalies.add(tail_start + idx)
        
        return self._build_final_result(
            timestamps, values, all_statistical_anomalies, 
            all_ml_anomalies, window_results
        )
    
    def _statistical_detection_only(self, data: np.ndarray) -> Dict:
        """仅统计方法检测"""
        anomalies = self.stat_detector.detect_modified_zscore(data)
        
        return {
            'statistical_anomalies': anomalies,
            'ml_anomalies': [],
            'combined_anomalies': anomalies,
            'detection_method': 'statistical_only'
        }
    
    def _ml_detection_only(self, data: np.ndarray) -> Dict:
        """仅机器学习方法检测"""
        anomalies = self.ml_detector.detect_isolation_forest(data)
        
        return {
            'statistical_anomalies': [],
            'ml_anomalies': anomalies,
            'combined_anomalies': anomalies,
            'detection_method': 'ml_only'
        }
    
    def _hybrid_detection(self, data: np.ndarray) -> Dict:
        """混合检测方法"""
        # 统计方法检测
        stat_anomalies = self.stat_detector.detect_modified_zscore(data)
        
        # 机器学习方法检测
        ml_anomalies = self.ml_detector.detect_isolation_forest(data)
        
        # 组合结果
        combined_anomalies = sorted(list(set(stat_anomalies + ml_anomalies)))
        
        return {
            'statistical_anomalies': stat_anomalies,
            'ml_anomalies': ml_anomalies,
            'combined_anomalies': combined_anomalies,
            'detection_method': 'hybrid'
        }
    
    def _detect_on_sequence(self, timestamps: List, values: List, global_offset: int = 0) -> Dict:
        """在单个序列上进行异常检测"""
        detection_result = self.detect_anomalies(np.array(values), method='hybrid')
        
        # 计算统计信息
        stats = self._calculate_statistics(values) if len(values) > 0 else {}
        
        return {
            'timestamps': timestamps,
            'values': values,
            'statistical_anomalies': detection_result['statistical_anomalies'],
            'ml_anomalies': detection_result['ml_anomalies'],
            'combined_anomalies': detection_result['combined_anomalies'],
            'global_offset': global_offset,
            'statistics': stats,
            'anomaly_details': self._get_anomaly_details(
                timestamps, values, 
                detection_result['statistical_anomalies'], 
                detection_result['ml_anomalies']
            )
        }
    
    def _build_final_result(self, timestamps: List, values: List, 
                           stat_anomalies: set, ml_anomalies: set, window_results: List) -> Dict:
        """构建最终检测结果"""
        return {
            'timestamps': timestamps,
            'values': values,
            'statistical_anomalies': sorted(list(stat_anomalies)),
            'ml_anomalies': sorted(list(ml_anomalies)),
            'combined_anomalies': sorted(list(stat_anomalies.union(ml_anomalies))),
            'window_results': window_results,
            'window_size': self.window_size,
            'total_windows': len(window_results),
            'detection_summary': {
                'total_points': len(values),
                'statistical_anomaly_count': len(stat_anomalies),
                'ml_anomaly_count': len(ml_anomalies),
                'combined_anomaly_count': len(stat_anomalies.union(ml_anomalies)),
                'only_statistical': len(stat_anomalies - ml_anomalies),
                'only_ml': len(ml_anomalies - stat_anomalies),
                'both_methods': len(stat_anomalies.intersection(ml_anomalies))
            }
        }
    
    def _calculate_statistics(self, values: List) -> Dict:
        """计算数据统计信息"""
        values = np.array(values)
        return {
            'mean': float(np.mean(values)),
            'std': float(np.std(values)),
            'median': float(np.median(values)),
            'min': float(np.min(values)),
            'max': float(np.max(values)),
            'q25': float(np.percentile(values, 25)),
            'q75': float(np.percentile(values, 75))
        }
    
    def _get_anomaly_details(self, timestamps: List, values: List, 
                           stat_anomalies: List, ml_anomalies: List) -> List[Dict]:
        """获取异常点详细信息"""
        details = []
        
        # 统计方法检测出的异常
        for idx in stat_anomalies:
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
            if idx not in stat_anomalies and idx < len(timestamps) and idx < len(values):
                details.append({
                    'index': idx,
                    'timestamp': timestamps[idx],
                    'value': float(values[idx]),
                    'detection_method': 'ml',
                    'is_both_methods': False
                })
        
        return sorted(details, key=lambda x: x['index'])
    
    def _empty_result(self) -> Dict:
        """返回空结果"""
        return {
            'statistical_anomalies': [],
            'ml_anomalies': [],
            'combined_anomalies': [],
            'detection_method': 'none'
        }

class DataCharacteristicsAnalyzer:
    """数据特征分析器"""
    
    @staticmethod
    def analyze_characteristics(values: List) -> Dict:
        """分析数据特征，为异常检测提供参数建议"""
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
        trend = np.polyfit(x, values, 1)[0] if len(values) > 1 else 0
        
        # 周期性检测
        has_periodicity, main_period = DataCharacteristicsAnalyzer._detect_periodicity(values)
        
        # 数据类型判断
        data_type = DataCharacteristicsAnalyzer._classify_data_type(cv, trend, std_val, has_periodicity)
        
        # 参数建议
        suggestions = DataCharacteristicsAnalyzer._get_parameter_suggestions(
            data_type, len(values), main_period
        )
        
        return {
            'data_type': data_type,
            'total_points': len(values),
            'mean': float(mean_val),
            'std': float(std_val),
            'coefficient_of_variation': float(cv),
            'trend_slope': float(trend),
            'has_periodicity': has_periodicity,
            'main_period': main_period,
            **suggestions
        }
    
    @staticmethod
    def _detect_periodicity(values: np.ndarray) -> Tuple[bool, Optional[int]]:
        """检测周期性"""
        if len(values) <= 20:
            return False, None
        
        try:
            autocorr = np.correlate(values - np.mean(values), values - np.mean(values), mode='full')
            autocorr = autocorr[autocorr.size // 2:]
            autocorr = autocorr / autocorr[0]
            
            # 寻找周期
            peaks = []
            for i in range(2, min(len(autocorr), len(values) // 4)):
                if (autocorr[i] > 0.3 and 
                    autocorr[i] > autocorr[i-1] and 
                    autocorr[i] > autocorr[i+1]):
                    peaks.append(i)
            
            has_periodicity = len(peaks) > 0
            main_period = peaks[0] if peaks else None
            
            return has_periodicity, main_period
            
        except Exception:
            return False, None
    
    @staticmethod
    def _classify_data_type(cv: float, trend: float, std_val: float, has_periodicity: bool) -> str:
        """分类数据类型"""
        if cv < 0.1:
            return 'stable'  # 稳定型
        elif cv > 0.5:
            return 'volatile'  # 波动型
        elif abs(trend) > std_val * 0.1:
            return 'trending'  # 趋势型
        elif has_periodicity:
            return 'periodic'  # 周期型
        else:
            return 'normal'  # 正常型
    
    @staticmethod
    def _get_parameter_suggestions(data_type: str, data_length: int, main_period: Optional[int]) -> Dict:
        """获取参数建议"""
        if data_type == 'stable':
            suggested_window_size = min(200, data_length // 4)
            suggested_contamination = 0.05
            suggested_z_threshold = 2.5
        elif data_type == 'volatile':
            suggested_window_size = min(50, data_length // 8)
            suggested_contamination = 0.15
            suggested_z_threshold = 3.5
        elif data_type == 'trending':
            suggested_window_size = min(100, data_length // 6)
            suggested_contamination = 0.08
            suggested_z_threshold = 3.0
        elif data_type == 'periodic' and main_period:
            suggested_window_size = min(main_period * 3, data_length // 4)
            suggested_contamination = 0.1
            suggested_z_threshold = 3.0
        else:
            suggested_window_size = min(100, data_length // 5)
            suggested_contamination = 0.1
            suggested_z_threshold = 3.0
        
        # 确保窗口大小合理
        suggested_window_size = max(20, min(suggested_window_size, data_length // 2))
        
        return {
            'suggested_window_size': int(suggested_window_size),
            'suggested_contamination': float(suggested_contamination),
            'suggested_z_threshold': float(suggested_z_threshold)
        }

# 兼容性函数 - 保持向后兼容
def AnomalyDetector(window_size=100, contamination=0.1, z_threshold=3.0):
    """创建混合异常检测器实例"""
    return HybridAnomalyDetector(window_size, contamination, z_threshold)

def analyze_data_characteristics(values):
    """分析数据特征"""
    return DataCharacteristicsAnalyzer.analyze_characteristics(values)
