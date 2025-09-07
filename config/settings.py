import os
from pathlib import Path

# 项目根目录
BASE_DIR = Path(__file__).resolve().parent.parent

class Config:
    """基础配置类"""
    
    # Flask应用配置
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'dev-secret-key-change-in-production'
    UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
    MAX_CONTENT_LENGTH = 100 * 1024 * 1024  # 100MB
    SEND_FILE_MAX_AGE_DEFAULT = 0  # 禁用缓存
    
    # IoTDB连接配置
    IOTDB_HOST = os.environ.get('IOTDB_HOST') or '127.0.0.1'
    IOTDB_PORT = int(os.environ.get('IOTDB_PORT') or 6667)
    IOTDB_USERNAME = os.environ.get('IOTDB_USERNAME') or 'root'
    IOTDB_PASSWORD = os.environ.get('IOTDB_PASSWORD') or 'root'
    IOTDB_STORAGE_GROUP = 'root.noise_data'
    
    # 数据处理配置
    DEFAULT_BATCH_SIZE = 2000
    DEFAULT_MAX_WORKERS = 4
    DEFAULT_CHUNK_SIZE = 5000
    MAX_CHUNK_SIZE = 20000
    MIN_CHUNK_SIZE = 1000
    
    # 异常检测配置
    DEFAULT_WINDOW_SIZE = 100
    DEFAULT_CONTAMINATION = 0.1
    DEFAULT_Z_THRESHOLD = 3.0
    DEFAULT_OVERLAP_RATIO = 0.5
    
    # 数据清洗配置
    DEFAULT_CLEANING_WINDOW = 10
    DEFAULT_POLYNOMIAL_DEGREE = 2
    
    @staticmethod
    def init_app(app):
        """初始化应用配置"""
        # 确保上传目录存在
        os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)

class DevelopmentConfig(Config):
    """开发环境配置"""
    DEBUG = True
    
class ProductionConfig(Config):
    """生产环境配置"""
    DEBUG = False
    
class TestingConfig(Config):
    """测试环境配置"""
    TESTING = True
    DEBUG = True

# 配置字典
config = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'testing': TestingConfig,
    'default': DevelopmentConfig
}
