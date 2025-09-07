import threading
import numpy as np
from datetime import datetime
from config.settings import Config
from database.operations import IoTDBOperations
from utils.data_utils import parse_device_value

class DataCleaningService:
    """数据清洗服务类"""
    
    def __init__(self):
        self.progress_lock = threading.Lock()
        self.cleaning_progress = {
            'is_running': False,
            'overall_progress': 0,
            'overall_status': '未开始',
            'overall_completed': False,
            'current_device': None,
            'total_chunks': 0,
            'processed_chunks': 0,
            'point_anomalies_fixed': 0,
            'segment_anomalies_fixed': 0,
            'start_time': None
        }
    
    def update_progress(self, **kwargs):
        """更新清洗进度"""
        with self.progress_lock:
            for key, value in kwargs.items():
                # 修复：统一参数名映射
                param_mapping = {
                    'overall': 'overall_progress',
                    'overall_progress': 'overall_progress',
                    'overall_status': 'overall_status',
                    'completed': 'overall_completed',
                    'overall_completed': 'overall_completed',
                    'point_fixed': 'point_anomalies_fixed',
                    'segment_fixed': 'segment_anomalies_fixed',
                    'processed_chunks': 'processed_chunks'
                }
                
                # 映射参数名
                actual_key = param_mapping.get(key, key)
                
                if actual_key in self.cleaning_progress and value is not None:
                    if actual_key in ['point_anomalies_fixed', 'segment_anomalies_fixed']:
                        # 累加异常修复数量
                        self.cleaning_progress[actual_key] += value
                    else:
                        self.cleaning_progress[actual_key] = value
    
    def get_progress(self):
        """获取当前进度"""
        with self.progress_lock:
            return self.cleaning_progress.copy()
    
    def start_cleaning(self, device, chunk_size=None, window_size=None, polynomial_degree=None):
        """启动数据清洗"""
        # 使用默认配置
        chunk_size = chunk_size or Config.DEFAULT_CHUNK_SIZE
        window_size = window_size or Config.DEFAULT_CLEANING_WINDOW
        polynomial_degree = polynomial_degree or Config.DEFAULT_POLYNOMIAL_DEGREE
        
        # 检查是否正在运行
        with self.progress_lock:
            if self.cleaning_progress['is_running']:
                return False, "清洗正在进行中"
            
            # 重置进度
            self.cleaning_progress = {
                'is_running': True,
                'overall_progress': 0,
                'overall_status': '正在准备...',
                'overall_completed': False,
                'current_device': device,
                'total_chunks': 0,
                'processed_chunks': 0,
                'point_anomalies_fixed': 0,
                'segment_anomalies_fixed': 0,
                'start_time': datetime.now()
            }
        
        # 启动后台任务
        def cleaning_task():
            try:
                from api.cleaning_engine import perform_data_cleaning
                perform_data_cleaning(device, chunk_size, window_size, polynomial_degree)
            except Exception as e:
                self.update_progress(overall_status=f'清洗失败: {str(e)}', overall_completed=True)
            finally:
                with self.progress_lock:
                    self.cleaning_progress['is_running'] = False
        
        thread = threading.Thread(target=cleaning_task)
        thread.daemon = True
        thread.start()
        
        return True, "清洗已启动"
    
    def get_cleaning_comparison(self, device, window_start=0, window_size=1000):
        """获取清洗前后对比数据"""
        device_path = f"{Config.IOTDB_STORAGE_GROUP}.{device}"
        
        # 查询原始数据
        original_sql = f"SELECT value FROM {device_path} ORDER BY time LIMIT {window_size} OFFSET {window_start}"
        db_ops = IoTDBOperations()
        original_data = db_ops.query_data(original_sql, parse_values=False)
        
        timestamps = []
        original_values = []
        
        for row in original_data:
            timestamps.append(row['timestamp'])
            try:
                value = parse_device_value(row['fields'][0])
                original_values.append(float(value))
            except:
                continue
        
        # 查询清洗后数据和异常标志
        cleaned_values = []
        statistical_flags = []
        ml_flags = []
        
        if timestamps:
            start_time = timestamps[0]
            end_time = timestamps[-1]
            
            # 查询清洗后数据
            cleaned_sql = f"SELECT cleaned_value FROM {device_path} WHERE time >= {start_time} AND time <= {end_time}"
            cleaned_data = db_ops.query_data(cleaned_sql, parse_values=False)
            
            cleaned_dict = {}
            for row in cleaned_data:
                try:
                    value = parse_device_value(row['fields'][0])
                    cleaned_dict[row['timestamp']] = float(value)
                except:
                    continue
            
            # 查询异常标志
            stat_sql = f"SELECT Statistical_ZScore FROM {device_path} WHERE time >= {start_time} AND time <= {end_time}"
            stat_data = db_ops.query_data(stat_sql, parse_values=False)
            
            stat_dict = {}
            for row in stat_data:
                try:
                    flag = int(parse_device_value(row['fields'][0]))
                    stat_dict[row['timestamp']] = flag
                except:
                    stat_dict[row['timestamp']] = 0
            
            ml_sql = f"SELECT ML_IsolationForest FROM {device_path} WHERE time >= {start_time} AND time <= {end_time}"
            ml_data = db_ops.query_data(ml_sql, parse_values=False)
            
            ml_dict = {}
            for row in ml_data:
                try:
                    flag = int(parse_device_value(row['fields'][0]))
                    ml_dict[row['timestamp']] = flag
                except:
                    ml_dict[row['timestamp']] = 0
            
            # 匹配时间戳
            for ts in timestamps:
                cleaned_values.append(cleaned_dict.get(ts, None))
                statistical_flags.append(stat_dict.get(ts, 0))
                ml_flags.append(ml_dict.get(ts, 0))
        
        return {
            'timestamps': timestamps,
            'original_values': original_values,
            'cleaned_values': cleaned_values,
            'statistical_flags': statistical_flags,
            'ml_flags': ml_flags
        }

# 全局数据清洗服务实例
data_cleaning_service = DataCleaningService()
