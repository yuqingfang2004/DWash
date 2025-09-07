from iotdb.Session import Session
from config.settings import Config
import time

class IoTDBConnectionManager:
    """IoTDB连接管理器"""
    
    def __init__(self):
        self.host = Config.IOTDB_HOST
        self.port = Config.IOTDB_PORT
        self.username = Config.IOTDB_USERNAME
        self.password = Config.IOTDB_PASSWORD
    
    def create_session(self, max_retries=3):
        """创建IoTDB会话"""
        for attempt in range(max_retries):
            try:
                session = Session(self.host, self.port, self.username, self.password)
                session.open()
                return session
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"创建会话失败，重试中... ({attempt + 1}/{max_retries}): {e}")
                    time.sleep(1)
                else:
                    print(f"创建会话最终失败: {e}")
                    return None
    
    def test_connection(self):
        """测试连接"""
        session = self.create_session()
        if session:
            try:
                # 执行简单查询测试连接
                session.execute_query_statement("SHOW STORAGE GROUP")
                return session
            except Exception as e:
                print(f"连接测试失败: {e}")
                session.close()
                return None
        return None
    
    def check_connection(self, session):
        """检查连接状态"""
        try:
            session.execute_query_statement("SHOW STORAGE GROUP")
            return True
        except Exception:
            return False

# 全局连接管理器实例
connection_manager = IoTDBConnectionManager()

def get_session():
    """获取数据库会话"""
    return connection_manager.create_session()

def test_connection():
    """测试数据库连接"""
    return connection_manager.test_connection()
