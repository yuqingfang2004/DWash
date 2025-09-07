from iotdb.utils.IoTDBConstants import TSDataType, TSEncoding, Compressor
from database.connection import get_session
from utils.data_utils import parse_device_value
import pandas as pd

class IoTDBOperations:
    """IoTDB数据库操作类"""
    
    @staticmethod
    def create_storage_group(storage_group_name):
        """创建存储组"""
        session = get_session()
        if not session:
            return False
        
        try:
            session.set_storage_group(storage_group_name)
            return True
        except Exception as e:
            if "already been created" in str(e):
                return True
            print(f"创建存储组失败: {e}")
            return False
        finally:
            session.close()
    
    @staticmethod
    def create_timeseries(path, data_type=TSDataType.FLOAT, encoding=TSEncoding.RLE, compressor=Compressor.SNAPPY):
        """创建时间序列"""
        session = get_session()
        if not session:
            return False
        
        try:
            session.create_time_series(path, data_type, encoding, compressor)
            return True
        except Exception as e:
            if "already exists" in str(e) or "already exist" in str(e):
                return True
            print(f"创建时间序列失败 {path}: {e}")
            return False
        finally:
            session.close()
    
    @staticmethod
    def insert_record(device_id, timestamp, measurements, data_types, values):
        """插入单条记录"""
        session = get_session()
        if not session:
            return False
        
        try:
            session.insert_record(device_id, timestamp, measurements, data_types, values)
            return True
        except Exception as e:
            print(f"插入记录失败: {e}")
            return False
        finally:
            session.close()
    
    @staticmethod
    def query_data(sql, parse_values=True):
        """查询数据"""
        session = get_session()
        if not session:
            return []
        
        try:
            result = session.execute_query_statement(sql)
            data = []
            
            while result.has_next():
                record = result.next()
                row = {
                    'timestamp': record.get_timestamp()
                }
                
                if parse_values:
                    fields = record.get_fields()
                    for i, field in enumerate(fields):
                        try:
                            value = parse_device_value(field)
                            row[f'field_{i}'] = value
                        except Exception as e:
                            row[f'field_{i}'] = None
                else:
                    row['fields'] = record.get_fields()
                
                data.append(row)
            
            return data
        except Exception as e:
            print(f"查询数据失败: {e}")
            return []
        finally:
            session.close()
    
    @staticmethod
    def count_records(device_path, measurement='value'):
        """统计记录数"""
        session = get_session()
        if not session:
            return 0
        
        try:
            sql = f"SELECT count({measurement}) FROM {device_path}"
            result = session.execute_query_statement(sql)
            
            if result.has_next():
                record = result.next()
                count_field = record.get_fields()[0]
                if hasattr(count_field, 'get_long_value'):
                    return int(count_field.get_long_value())
                elif hasattr(count_field, 'get_int_value'):
                    return int(count_field.get_int_value())
            
            return 0
        except Exception as e:
            print(f"统计记录失败: {e}")
            return 0
        finally:
            session.close()
    
    @staticmethod
    def delete_timeseries(path):
        """删除时间序列"""
        session = get_session()
        if not session:
            return False
        
        try:
            session.delete_timeseries(path)
            return True
        except Exception as e:
            print(f"删除时间序列失败: {e}")
            return False
        finally:
            session.close()
    
    @staticmethod
    def delete_storage_group(storage_group):
        """删除存储组"""
        session = get_session()
        if not session:
            return False
        
        try:
            session.delete_storage_group(storage_group)
            return True
        except Exception as e:
            print(f"删除存储组失败: {e}")
            return False
        finally:
            session.close()
