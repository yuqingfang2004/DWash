from core.detection_algorithms import HybridAnomalyDetector, analyze_data_characteristics
from database.operations import IoTDBOperations
from utils.data_utils import parse_device_value
from config.settings import Config
import threading
from datetime import datetime

class AnomalyDetectionService:
    """异常检测服务类"""
    
    def __init__(self):
        self.progress_lock = threading.Lock()
        self.detection_progress = {
            'is_running': False,
            'overall_progress': 0,
            'overall_status': '未开始',
            'overall_completed': False,
            'statistical_progress': 0,
            'statistical_status': '等待开始',
            'ml_progress': 0,
            'ml_status': '等待开始',
            'current_device': None,
            'total_chunks': 0,
            'processed_chunks': 0,
            'start_time': None
        }
    
    def update_progress(self, **kwargs):
        """更新检测进度"""
        with self.progress_lock:
            for key, value in kwargs.items():
                if key in self.detection_progress and value is not None:
                    self.detection_progress[key] = value
    
    def get_progress(self):
        """获取当前进度"""
        with self.progress_lock:
            return self.detection_progress.copy()
    
    def analyze_device_characteristics(self, device, limit=2000):
        """分析设备数据特征"""
        device_path = f"{Config.IOTDB_STORAGE_GROUP}.{device}"
        
        # 获取样本数据
        sql = f"SELECT value FROM {device_path} ORDER BY time LIMIT {limit}"
        db_ops = IoTDBOperations()
        data = db_ops.query_data(sql)
        
        if not data:
            return None
        
        # 提取数值
        values = []
        for row in data:
            if 'field_0' in row and row['field_0'] is not None:
                try:
                    values.append(float(row['field_0']))
                except:
                    continue
        
        if not values:
            return None
        
        # 分析特征
        characteristics = analyze_data_characteristics(values)
        return characteristics
    
    def start_detection(self, device, chunk_size=None, window_size=None, 
                       contamination=None, z_threshold=None, overlap_ratio=None):
        """启动异常检测"""
        # 使用默认配置
        chunk_size = chunk_size or Config.DEFAULT_CHUNK_SIZE
        window_size = window_size or Config.DEFAULT_WINDOW_SIZE
        contamination = contamination or Config.DEFAULT_CONTAMINATION
        z_threshold = z_threshold or Config.DEFAULT_Z_THRESHOLD
        overlap_ratio = overlap_ratio or Config.DEFAULT_OVERLAP_RATIO
        
        # 检查是否正在运行
        with self.progress_lock:
            if self.detection_progress['is_running']:
                return False, "检测正在进行中"
            
            # 重置进度
            self.detection_progress = {
                'is_running': True,
                'overall_progress': 0,
                'overall_status': '正在准备...',
                'overall_completed': False,
                'statistical_progress': 0,
                'statistical_status': '等待开始',
                'ml_progress': 0,
                'ml_status': '等待开始',
                'current_device': device,
                'total_chunks': 0,
                'processed_chunks': 0,
                'start_time': datetime.now()
            }
        
        # 启动后台任务
        def detection_task():
            try:
                from api.detection_engine import perform_full_sequence_detection
                perform_full_sequence_detection(
                    device, chunk_size, window_size, 
                    contamination, z_threshold, overlap_ratio
                )
            except Exception as e:
                self.update_progress(overall_status=f'检测失败: {str(e)}', overall_completed=True)
            finally:
                with self.progress_lock:
                    self.detection_progress['is_running'] = False
        
        thread = threading.Thread(target=detection_task)
        thread.daemon = True
        thread.start()
        
        return True, "检测已启动"

# 全局异常检测服务实例
anomaly_detection_service = AnomalyDetectionService()
